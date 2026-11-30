"""compare.py — 算子比对核心：多维误差指标 + 分级判定（qa 线全线共用，不依赖 GPU）。

被测输出（MLX 数组 / torch 张量 / numpy）与参考实现（CPU fp64）逐元素比对。

判据与 torch.testing.assert_close 同式：|got − ref| ≤ atol + rtol · |ref|，超出的元素算「超差」。
分级：
  EXACT  逐位相同（NaN 位置也一致）
  PASS   超差元素占比 ≤ allowed_ratio，且 NaN 位置一致
  FAIL   超差占比超限，或 NaN 位置不一致
  CRASH  参考有限的位置上被测输出了 NaN / Inf（数值崩了，比「不准」严重）

指标对齐昇腾 msprobe 的精度比对口径（MaxAbsErr、MaxRelativeErr、EucDist、Cosine、
千分位 / 五千分位超差占比），外加 ULP 误差与最坏元素定位。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

VERDICTS = ("EXACT", "PASS", "FAIL", "CRASH")
DTYPES = ("fp32", "fp16", "bf16")
_ULP_PER_FP32 = {"fp32": 1, "fp16": 2**13, "bf16": 2**16}   # 一个被测 dtype ULP 等于多少个 fp32 ULP


@dataclass(frozen=True)
class Tolerance:
    atol: float
    rtol: float
    allowed_ratio: float = 0.0
    note: str = ""


@dataclass
class Result:
    verdict: str
    exact: bool
    n: int
    max_abs: float
    max_rel: float          # 显著元素（|ref| ≥ 1e-6·max|ref|）上的最大相对误差
    mean_abs: float
    rel_l2: float
    euc_dist: float
    cosine: float
    max_ulp: float          # 大量级元素（|ref| ≥ 1e-3·max|ref|）上最大的 ULP 偏差，以被测 dtype 的最小间隔计
    ulp_gt1_ratio: float    # 大量级元素中 ULP 偏差 > 1（连舍入都对不上）的占比
    ratio_1e3: float        # 相对误差 > 1e-3 的元素占比（msprobe「千分位」）
    ratio_5e3: float        # 相对误差 > 5e-3 的元素占比（msprobe「五千分位」）
    mismatch_ratio: float   # 超出 atol + rtol·|ref| 的元素占比
    worst_index: tuple
    worst_ref: float
    worst_got: float
    nan_ref: int
    nan_got: int
    special_bad: int        # 参考有限、被测为 NaN/Inf 的元素数（>0 即 CRASH）
    atol: float
    rtol: float

    def summary(self) -> str:
        return (f"{self.verdict} max_abs={self.max_abs:.2e} rel_l2={self.rel_l2:.2e} ulp={self.max_ulp:.3g} "
                f"mismatch={self.mismatch_ratio:.2%} worst@{self.worst_index} ref={self.worst_ref:.4g} got={self.worst_got:.4g}"
                + (f" 非有限值 {self.special_bad} 处" if self.special_bad else ""))

    def as_dict(self) -> dict:
        return asdict(self)


def to_np64(x) -> np.ndarray:
    """MLX 数组（含 bf16）/ torch 张量（任意设备）/ numpy → float64 numpy。MLX 与 torch 按需导入。"""
    if hasattr(x, "detach") and hasattr(x, "cpu"):          # torch 张量
        import torch
        return x.detach().cpu().to(torch.float64).numpy()
    if type(x).__module__.startswith("mlx"):                # MLX 数组：bf16 先无损升到 fp32 再转
        import mlx.core as mx
        return np.asarray(x.astype(mx.float32)).astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def _bf16_round(f32: np.ndarray) -> np.ndarray:
    """fp32 位模式就近偶数舍入到 bf16 精度，再还原成 fp32（算 bf16 的 ULP 用）。"""
    u = f32.view(np.uint32).astype(np.uint64)
    u = (u + np.uint64(0x7FFF) + ((u >> np.uint64(16)) & np.uint64(1))) & np.uint64(0xFFFF0000)
    return u.astype(np.uint32).view(np.float32)


def _keys(f32: np.ndarray) -> np.int64:
    """fp32 位模式 → 单调有序的整数键（负数区反向），键之差即 fp32 ULP 距离。"""
    b = f32.view(np.int32).astype(np.int64)
    return np.where(b < 0, np.int64(-(2**31)) - b, b)


def ulp_distance(got64: np.ndarray, ref64: np.ndarray, dtype: str) -> np.ndarray:
    """元素级 ULP 距离，按被测 dtype 的最小间隔计（两边先舍入到该 dtype）。"""
    g, r = got64.astype(np.float32), ref64.astype(np.float32)
    if dtype == "fp16":
        g, r = g.astype(np.float16).astype(np.float32), r.astype(np.float16).astype(np.float32)
    elif dtype == "bf16":
        g, r = _bf16_round(g), _bf16_round(r)
    return np.abs(_keys(g) - _keys(r)) / _ULP_PER_FP32[dtype]


def compare(got, ref, tol: Tolerance, dtype: str = "fp32") -> Result:
    g, r = to_np64(got), to_np64(ref)
    if g.shape != r.shape:
        raise ValueError(f"形状不一致：got {g.shape} vs ref {r.shape}")
    finite = np.isfinite(g) & np.isfinite(r)
    d = np.where(finite, np.abs(g - r), 0.0)
    exact = bool(np.array_equal(g, r, equal_nan=True))
    special_bad = (~np.isfinite(g)) & np.isfinite(r)        # 参考有限、被测却是 NaN/Inf
    nan_mask_ok = bool(np.array_equal(np.isnan(g), np.isnan(r)))
    bad = finite & (d > tol.atol + tol.rtol * np.abs(r))

    gf, rf, df = g.ravel()[finite.ravel()], r.ravel()[finite.ravel()], d.ravel()[finite.ravel()]
    if special_bad.any():                                   # CRASH：定位第一处「参考有限、被测非有限」
        w = int(np.flatnonzero(special_bad.ravel())[0])
    elif gf.size:                                           # 否则：绝对误差最大的有限元素
        w = int(np.flatnonzero(finite.ravel())[np.argmax(df)])
    else:
        w = -1                                              # 整张量都是 NaN（NaN 传播用例）
    worst = tuple(int(i) for i in np.unravel_index(w, g.shape)) if w >= 0 else (-1,)
    worst_vals = (float(r.ravel()[w]), float(g.ravel()[w])) if w >= 0 else (0.0, 0.0)
    if gf.size:
        rmax = float(np.abs(rf).max())
        sig = np.abs(rf) >= 1e-6 * rmax                     # 显著元素：相对误差只在这里有意义
        uband = np.abs(rf) >= 1e-3 * rmax                   # ULP 只在大量级元素上有意义：量级每降一档，同样的相对误差对应的 ULP 数翻倍
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_all = np.where(np.abs(rf) > 0, df / np.abs(rf), 0.0)
        max_rel = float(rel_all[sig].max()) if sig.any() else 0.0
        ulp = ulp_distance(gf[uband], rf[uband], dtype)
        max_ulp, ulp_gt1 = (float(ulp.max()), float((ulp > 1).mean())) if ulp.size else (0.0, 0.0)
        mean_abs = float(df.mean())
        ratio_1e3, ratio_5e3 = float((rel_all > 1e-3).mean()), float((rel_all > 5e-3).mean())
    else:
        max_rel, max_ulp, ulp_gt1, mean_abs, ratio_1e3, ratio_5e3 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ref_norm = float(np.linalg.norm(r))
    diff_norm = float(np.linalg.norm(d))
    got_norm = float(np.linalg.norm(gf)) if gf.size else 0.0
    cosine = float(np.dot(gf, rf) / (got_norm * ref_norm)) if gf.size and got_norm and ref_norm else 1.0
    if special_bad.any():
        verdict = "CRASH"
    elif exact:
        verdict = "EXACT"
    elif not nan_mask_ok or bad.mean() > tol.allowed_ratio:
        verdict = "FAIL"
    else:
        verdict = "PASS"
    return Result(verdict=verdict, exact=exact, n=g.size, max_abs=float(d.max()) if g.size else 0.0,
                  max_rel=max_rel, mean_abs=mean_abs, rel_l2=diff_norm / ref_norm if ref_norm else 0.0,
                  euc_dist=diff_norm, cosine=cosine, max_ulp=max_ulp, ulp_gt1_ratio=ulp_gt1,
                  ratio_1e3=ratio_1e3, ratio_5e3=ratio_5e3, mismatch_ratio=float(bad.mean()),
                  worst_index=worst, worst_ref=worst_vals[0], worst_got=worst_vals[1],
                  nan_ref=int(np.isnan(r).sum()), nan_got=int(np.isnan(g).sum()),
                  special_bad=int(special_bad.sum()), atol=tol.atol, rtol=tol.rtol)


def load_tolerance(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def tol_for(table: dict, op: str, impl: str, dtype: str) -> Tolerance:
    """按 op/impl/dtype 取容差：同名 dtype 不等于同精度，细分条目优先于按 dtype 的兜底值。

    条目里除 atol / rtol 外还可以带依据字段（basis、n、z、实测最大值……），一律收进 note，判定只用前两个。
    """
    spec = dict(table.get("overrides", {}).get(f"{op}/{impl}/{dtype}") or table["default"][dtype])
    basis = {k: v for k, v in spec.items() if k not in ("atol", "rtol", "allowed_ratio", "note")}
    return Tolerance(atol=float(spec["atol"]), rtol=float(spec["rtol"]), allowed_ratio=float(spec.get("allowed_ratio", 0.0)),
                     note=spec.get("note") or ", ".join(f"{k}={v}" for k, v in basis.items()))
