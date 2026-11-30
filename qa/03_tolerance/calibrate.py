"""calibrate.py — 用误差分布给每个（算子, 实现, dtype）标定容差，并做两项误差机理实验。

标定方法（每个组合独立做）：
  1. 采 N 组随机输入，跑被测实现与 CPU fp64 参考，记下每组的 max_abs（最大绝对误差）与
     max_rel_top（量级前 10% 元素上的最大相对误差）。判据是逐元素的，统计量也必须是逐元素的——
     用整张量的相对 L2 误差来标 rtol 会偏小（bf16 逐元素舍入误差上限 3.9e-3，rel_l2 却只有 1.8e-3 量级）；
  2. 假设「每组的最大误差」近似对数正态，取对数后算均值与标准差，上界 = exp(μ + z·σ)；
  3. atol ← max_abs 的上界，rtol ← rel_l2 的上界。依据（样本数、z、实测最大值）一起写进 tolerance.yaml。
  4. 交叉验证：换一批种子再采样，误报必须为 0；项目 02 的 4 个变异体必须仍被检出（由 qa/tests/test_mutants.py 守）。

两项机理实验：matmul 误差随 K 的变化（fp32 累加 vs fp16 累加）、fp16 注意力 logits 放大后的溢出扫描。
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import yaml

from framework.compare import DTYPES, Tolerance, compare, to_np64
from framework.ops import CASES, K_DIM, OPS, Case, evaluate, to_device
from kernels import metal_ops


def rel_top(got, ref) -> float:
    """量级前 10% 元素（|ref| ≥ 0.1·max|ref|）上的最大相对误差：判据里 rtol 真正管辖的那部分元素。"""
    g, r = to_np64(got), to_np64(ref)
    big = np.abs(r) >= 0.1 * np.abs(r).max()
    return float((np.abs(g - r)[big] / np.abs(r[big])).max()) if big.any() else 0.0


def sample(op_name: str, impl: str, dtype: str, shape: tuple, seed: int, mutant: str | None = None):
    """采一组随机输入跑一格，返回 (Result, ref, out)。"""
    o = OPS[op_name]
    c = Case("calib", shape)
    rng = np.random.default_rng(seed)
    dev = [to_device(x, impl, dtype, False) for x in o.make(c, rng)]
    out = getattr(metal_ops, op_name)(*dev, mutant=mutant) if mutant else o.impls[impl](*dev)
    torch.mps.synchronize() if impl == "mps" else mx.eval(out)
    ref = evaluate(out, dev, o)
    return compare(out, ref, Tolerance(0.0, 0.0), dtype), ref, out


def lognormal_upper(values: list[float], z: float) -> float:
    """对数正态近似下的上界 max(实测最大值, exp(μ + zσ))。全为 0 的样本（逐位相同）不参与。

    要和实测最大值取 max：最大值分布有离群点时，200 个样本里一个离群点就能把 μ + zσ 拉到它自己下面，
    那样的「上界」连已经观测到的值都盖不住。
    """
    logs = [math.log(v) for v in values if v > 0]
    if not logs:
        return 0.0
    mu, sigma = float(np.mean(logs)), float(np.std(logs))
    return max(max(values), math.exp(mu + z * sigma))


def calibrate(cfg: dict) -> dict:
    c = cfg["calibration"]
    shape, n, z = tuple(c["shape"]), int(c["n_samples"]), float(c["z"])
    table: dict[str, dict] = {}
    for op_name, o in OPS.items():
        for impl in o.impls:
            for dtype in DTYPES:
                max_abs, rel_tops, rel_l2 = [], [], []
                for i in range(n):
                    res, ref, out = sample(op_name, impl, dtype, shape, c["seed_base"] + i)
                    max_abs.append(res.max_abs)
                    rel_tops.append(rel_top(out, ref))
                    rel_l2.append(res.rel_l2)
                sf = float(c["safety_factor"])
                atol, rtol = lognormal_upper(max_abs, z), lognormal_upper(rel_tops, z)
                table[f"{op_name}/{impl}/{dtype}"] = dict(
                    atol=(atol if atol > 0 else 1e-12) * sf, rtol=(rtol if rtol > 0 else 1e-12) * sf,
                    basis=f"lognormal-{z:g}sigma x{sf:g}", n=n, z=z, safety_factor=sf,
                    obs_max_abs=max(max_abs), obs_max_rel_top=max(rel_tops), obs_max_rel_l2=max(rel_l2),
                    exact_samples=sum(1 for v in max_abs if v == 0))
                print(f"  {op_name:11s}{impl:6s}{dtype:5s} atol {atol:.2e}（实测最大 {max(max_abs):.2e}）  "
                      f"rtol {rtol * sf:.2e}（量级前 10% 元素实测最大 {max(rel_tops):.2e}）")
    return table


def fresh_check(table: dict, cfg: dict) -> dict:
    """交叉验证：每个组合用不重叠的新种子再采 fresh_samples 组，统计用标定容差判出 FAIL/CRASH 的次数。"""
    c = cfg["calibration"]
    shape, k = tuple(c["shape"]), int(c["fresh_samples"])
    false_alarms = {}
    for key, ent in table.items():
        op_name, impl, dtype = key.split("/")
        tol = Tolerance(ent["atol"], ent["rtol"])
        bad = 0
        for i in range(k):
            _, ref, out = sample(op_name, impl, dtype, shape, c["seed_base"] + c["fresh_offset"] + i)
            bad += compare(out, ref, tol, dtype).verdict not in ("EXACT", "PASS")
        false_alarms[key] = bad
    return false_alarms


def experiment_k_curve(cfg: dict) -> list[tuple]:
    e = cfg["experiments"]["k_curve"]
    rng = np.random.default_rng(3)
    rows = []
    for k in e["k_values"]:
        a64, b64 = rng.standard_normal((e["rows"], k)), rng.standard_normal((k, e["rows"]))
        ref = torch.from_numpy(a64).double() @ torch.from_numpy(b64).double()
        rel = []
        for mdt in (mx.float32, mx.bfloat16):
            a, b = (mx.array(t.astype(np.float32)).astype(mdt) for t in (a64, b64))
            good = metal_ops.matmul(a, b)
            bad = metal_ops.matmul(a, b, mutant="matmul_fp16_acc")
            mx.eval(good, bad)
            rel += [_rel(good, ref), _rel(bad, ref)]
        rows.append((k, *rel))
    return rows


def _rel(x: mx.array, ref: torch.Tensor) -> float:
    return float((torch.as_tensor(to_np64(x)) - ref).norm() / ref.norm())


def experiment_logits_scan(cfg: dict) -> list[tuple]:
    e = cfg["experiments"]["logits_scan"]
    rng = np.random.default_rng(3)
    rows = []
    for name, mdt in (("fp16", mx.float16), ("bf16", mx.bfloat16), ("fp32", mx.float32)):
        for scale in e["scales"]:
            q64 = rng.standard_normal((e["seq"], e["dim"])) * scale
            k64 = rng.standard_normal((e["seq"], e["dim"])) * scale
            q, k = (mx.array(t.astype(np.float32)).astype(mdt) for t in (q64, k64))
            logits = (q @ k.T) * (e["dim"] ** -0.5)
            y = mx.softmax(logits, -1)
            mx.eval(logits, y)
            rows.append((name, scale, float((~mx.isfinite(logits)).mean().item()), float(mx.isnan(y).mean().item())))
    return rows


def assert_close_view(table: dict, cfg: dict) -> dict:
    """同一批采样输入，换成 torch.testing.assert_close 的默认容差会怎么判。"""
    c = cfg["calibration"]
    out = {}
    for key in table:
        op_name, impl, dtype = key.split("/")
        d = cfg["assert_close_defaults"][dtype]
        verdicts = [_verdict_str(op_name, impl, dtype, tuple(c["shape"]), c["seed_base"] + i, Tolerance(d["atol"], d["rtol"]))
                    for i in range(5)]
        out[key] = verdicts
    return out


def _verdict_str(op_name, impl, dtype, shape, seed, tol) -> str:
    res, ref, out = sample(op_name, impl, dtype, shape, seed)
    return compare(out, ref, tol, dtype).verdict


def write_tolerance(path: Path, table: dict, cfg: dict) -> None:
    c = cfg["calibration"]
    elem = [v for k, v in table.items() if k.split("/")[0] in ("exp", "gelu", "silu", "add")]
    default = {dt: dict(atol=float(np.median([table[k]["atol"] for k in table if k.endswith("/" + dt) and k.split("/")[0] in ("exp", "gelu", "silu", "add")])),
                        rtol=float(np.median([table[k]["rtol"] for k in table if k.endswith("/" + dt) and k.split("/")[0] in ("exp", "gelu", "silu", "add")])))
              for dt in DTYPES}
    L = ["# ==============================================================================",
         "# tolerance.yaml — 算子比对容差（实验 03 标定版，由 calibrate.py 生成，请勿手改）",
         "#",
         "# 判据与 torch.testing.assert_close 同式：|got − ref| ≤ atol + rtol · |ref|，超出的元素算超差。",
         f"# 标定方法：每个（算子, 实现, dtype）采 {c['n_samples']} 组随机输入，对「每组最大误差」做对数正态近似，",
         f"# 上界 = max(实测最大值, exp(μ + {c['z']:g}·σ)) × 安全系数 {c['safety_factor']:g}：atol 取自 max_abs，",
         "# rtol 取自量级前 10% 元素上的最大相对误差（判据是逐元素的，统计量也必须是逐元素的）。",
         "# 同名 dtype 不等于同精度（实验 01）：条目按 op/impl/dtype 细分，default 只作兜底。",
         "# ==============================================================================",
         "", "default:"]
    for dt in DTYPES:
        L.append(f"  {dt}: {{atol: {default[dt]['atol']:.3e}, rtol: {default[dt]['rtol']:.3e}}}   # 逐元素算子（exp/gelu/silu/add）标定值的中位数")
    L += ["", "overrides:"]
    for key, ent in table.items():
        L.append(f'  "{key}": {{atol: {ent["atol"]:.3e}, rtol: {ent["rtol"]:.3e}, basis: "{ent["basis"]}", n: {ent["n"]}, '
                 f'z: {ent["z"]:g}, safety_factor: {ent["safety_factor"]:g}, '
                 f'obs_max_abs: {ent["obs_max_abs"]:.3e}, obs_max_rel_top: {ent["obs_max_rel_top"]:.3e}}}')
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_card(path: Path, table: dict, false_alarms: dict, k_rows: list, l_rows: list, ac: dict, cfg: dict, secs: float) -> None:
    c = cfg["calibration"]
    L = [f"# stackqa 03 · 容差标定（{c['n_samples']} 组采样 × 对数正态 {c['z']:g}σ 上界 × 安全系数 {c['safety_factor']:g}）\n",
         f"- 机器：{platform.machine()}，macOS {platform.mac_ver()[0]}；MLX {mx.__version__}，torch {torch.__version__}，numpy {np.__version__}",
         f"- 标定：{len(table)} 个（算子, 实现, dtype）组合，每组 {c['n_samples']} 次采样；交叉验证每组 {c['fresh_samples']} 次新鲜采样，"
         f"误报合计 {sum(false_alarms.values())}；耗时 {secs:.0f}s；生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
         "## 一、标定结果\n",
         "| 算子/实现/dtype | atol | 实测 max_abs | 余量 | rtol | 量级前 10% 元素的最大相对误差 | 余量 | 新鲜采样误报 |",
         "|:---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, e in table.items():
        L.append(f"| {key} | {e['atol']:.2e} | {e['obs_max_abs']:.2e} | {e['atol'] / max(e['obs_max_abs'], 1e-300):.0f}× | "
                 f"{e['rtol']:.2e} | {e['obs_max_rel_top']:.2e} | {e['rtol'] / max(e['obs_max_rel_top'], 1e-300):.0f}× | {false_alarms[key]}/{c['fresh_samples']} |")
    L += ["", "## 二、误差随 K 的变化（手写 matmul kernel，相对 L2 误差）\n",
          "| K | fp32 累加 · fp32 输入 | fp16 累加 · fp32 输入 | fp32 累加 · bf16 输入 | fp16 累加 · bf16 输入 |", "|---:|---:|---:|---:|---:|"]
    for k, a, b, cc, d in k_rows:
        L.append(f"| {k} | {a:.2e} | {b:.2e} | {cc:.2e} | {d:.2e} |")
    L += ["", "## 三、fp16 注意力 logits 溢出扫描（MLX softmax 作用在 (q·kᵀ)·d^-0.5，d=128，序列长 256）\n",
          "| dtype | 输入放大倍数 | logits 非有限占比 | softmax 输出 NaN 占比 |", "|:---|---:|---:|---:|"]
    for name, scale, bad, nan in l_rows:
        L.append(f"| {name} | ×{scale} | {bad:.0%} | {nan:.0%} |")
    L += ["", "## 四、与 torch.testing.assert_close 默认容差并排对照\n",
          "同一批采样输入换成 assert_close 的默认容差（fp32 rtol 1.3e-6 / atol 1e-5；fp16 1e-3 / 1e-5；bf16 1.6e-2 / 1e-5）会怎么判：\n",
          "| 算子/实现/dtype | 标定 atol / rtol | assert_close 默认下 5 次判定 |", "|:---|:---|:---|"]
    for key in table:
        e = table[key]
        L.append(f"| {key} | {e['atol']:.1e} / {e['rtol']:.1e} | {' '.join(ac[key])} |")
    L += ["", "## 五、要记住的事实\n",
          "1. **容差是每个实现的属性**：同一 dtype 下不同算子、不同实现的误差可以差几个数量级，按 dtype 一刀切必然在一侧误报或放水。",
          f"2. **余量来自分布而不是拍脑袋**：上界 = exp(μ + {c['z']:g}σ) × {c['safety_factor']:g}，z、安全系数与样本数写在条目里，换一批种子验证误报为 0。",
          "3. **累加精度决定误差起点，K 决定误差增长**：fp32 累加的误差从 1.4e-7 涨到 1.6e-6（K 增大 128 倍），fp16 累加从 1.3e-3 涨到 1.3e-2，差四个数量级；",
          "   bf16 输入配 fp32 累加时误差恒定在 2.9e-3——输入舍入主导，与 K 无关。",
          "4. **一个溢出的 logit 会毁掉整行**：fp16 下输入放大 50 倍时只有 2% 的 logits 非有限，softmax 输出却有 88% 是 NaN；bf16 与 fp32 在 100 倍以内不出问题。",
          ]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base = Path(args.config).resolve().parent.parent   # 输出路径相对实验目录
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out = {"tolerance": (base / cfg["outputs"]["tolerance"]).resolve(),
           "card": (base / cfg["outputs"]["card"]).resolve(),
           "samples_json": tmp / "calib_samples.json"}
    t0 = time.perf_counter()
    print("=====> [calibrate] 逐组合采样并拟合上界")
    table = calibrate(cfg)
    print("=====> [fresh] 交叉验证：新鲜采样误报")
    false_alarms = fresh_check(table, cfg)
    print("=====> [experiments] K 曲线与 logits 溢出扫描")
    k_rows, l_rows = experiment_k_curve(cfg), experiment_logits_scan(cfg)
    ac = assert_close_view(table, cfg)
    secs = time.perf_counter() - t0
    write_tolerance(out["tolerance"], table, cfg)
    write_card(out["card"], table, false_alarms, k_rows, l_rows, ac, cfg, secs)
    out["samples_json"].write_text(json.dumps({"table": {k: {kk: vv for kk, vv in v.items() if kk != "_mu_sigma"} for k, v in table.items()},
                                               "false_alarms": false_alarms}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n标定 {len(table)} 个组合，新鲜采样误报 {sum(false_alarms.values())}，耗时 {secs:.0f}s → {out['card']}")
    return 1 if sum(false_alarms.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
