"""ops.py — 算子登记表与用例维度：每个算子声明「参考实现（CPU fp64）+ 被测实现（mlx / mps / metal）」。

用例维度 = 算子 × 实现 × dtype × 输入用例。输入用例覆盖六类：常规随机、全 0、极大值、极小值、
非对齐形状、非连续内存布局。参考实现一律吃「已舍入到被测 dtype 的输入」——输入量化不算实现的错。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from kernels import metal_ops

MLX_DTYPE = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}
TORCH_DTYPE = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
K_DIM = 256                      # matmul 的归约维；sdpa 的头维固定 32
SDPA = dict(heads=2, dim=32)


@dataclass(frozen=True)
class Case:
    name: str
    shape: tuple
    scale: float = 1.0
    fill: str = "random"         # random | zeros
    layout: str = "contig"       # contig | noncontig（底层矩阵放大 2 倍后隔行隔列切片）


def load_cases(path: str | Path) -> dict[str, Case]:
    """输入用例表从 framework/cases.yaml 读：加一类输入只改 YAML。"""
    table = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {name: Case(name, tuple(spec["shape"]), spec.get("scale", 1.0), spec.get("fill", "random"),
                       spec.get("layout", "contig")) for name, spec in table.items()}


CASES: dict[str, Case] = load_cases(Path(__file__).with_name("cases.yaml"))

FP16_RANGE = ("large",)          # 极大输入会让 fp16 的正确实现也溢出：按 dtype 范围排除，不算缺陷


@dataclass(frozen=True)
class Op:
    name: str
    make: Callable               # (Case, Generator) -> list[np.ndarray float64]
    ref: Callable                # (*np.ndarray float64) -> np.ndarray float64（CPU）
    impls: dict[str, Callable]   # 接收已转成设备 dtype 的数组，返回设备数组
    skips: tuple[str, ...] = ()  # 不适用的输入用例


def _draw(case: Case, rng, shape=None) -> np.ndarray:
    if case.fill == "zeros":
        return np.zeros(shape or case.shape)
    return rng.standard_normal(shape or case.shape) * case.scale


def _sdpa_shapes(case: Case) -> tuple[int, int]:
    s = min(case.shape[0], 128)
    return s, SDPA["heads"]


def _make_norm(case: Case, rng, bias: bool) -> list[np.ndarray]:
    M, N = case.shape
    out = [_draw(case, rng), rng.standard_normal(N)]
    return out + [rng.standard_normal(N)] if bias else out


def _sdpa_ref(q, k, v) -> np.ndarray:   # (B,H,S,D)，causal 掩码，fp64 手算
    scale = 1.0 / np.sqrt(q.shape[-1])
    scores = np.einsum("bhsd,bhtd->bhst", q, k) * scale
    s = q.shape[2]
    scores = np.where(np.triu(np.ones((s, s), bool), 1), -np.inf, scores)
    scores -= scores.max(-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(-1, keepdims=True)
    return np.einsum("bhst,bhtd->bhsd", p, v)


def _sdpa_make(case: Case, rng) -> list[np.ndarray]:
    s, h = _sdpa_shapes(case)
    shape = (2, h, s, SDPA["dim"])
    out = []
    for i in range(3):                       # scale 只作用在 q 上：k、v 不放大，fp16 才不溢出
        x = np.zeros(shape) if case.fill == "zeros" else rng.standard_normal(shape)
        out.append(x * case.scale if i == 0 else x)
    return out


def _silu_ref(x: np.ndarray) -> np.ndarray:   # tanh 写法的 sigmoid：正负半轴都不溢出
    return x * 0.5 * (1.0 + np.tanh(0.5 * x))


def _erf(x: np.ndarray) -> np.ndarray:
    return torch.special.erf(torch.from_numpy(x)).numpy()


OPS: dict[str, Op] = {
    "softmax": Op("softmax",
                  lambda c, rng: [_draw(c, rng)],                              # logits：scale 作用在输入上
                  lambda x: torch.softmax(torch.from_numpy(x), -1).numpy(),
                  {"mlx": lambda x: mx.softmax(x, axis=-1), "mps": lambda x: torch.softmax(x, -1),
                   "metal": lambda x: metal_ops.softmax(x)}),
    "rms_norm": Op("rms_norm", lambda c, rng: _make_norm(c, rng, bias=False),
                   lambda x, w: F.rms_norm(torch.from_numpy(x), (x.shape[-1],), torch.from_numpy(w), eps=1e-6).numpy(),
                   {"mlx": lambda x, w: mx.fast.rms_norm(x, w, eps=1e-6),
                    "mps": lambda x, w: F.rms_norm(x, (x.shape[-1],), w, eps=1e-6),
                    "metal": lambda x, w: metal_ops.rms_norm(x, w, 1e-6)}),
    "layer_norm": Op("layer_norm", lambda c, rng: _make_norm(c, rng, bias=True),
                     lambda x, w, b: F.layer_norm(torch.from_numpy(x), (x.shape[-1],), torch.from_numpy(w),
                                                  torch.from_numpy(b), eps=1e-5).numpy(),
                     {"mlx": lambda x, w, b: mx.fast.layer_norm(x, w, b, eps=1e-5),
                      "mps": lambda x, w, b: F.layer_norm(x, (x.shape[-1],), w, b, eps=1e-5)}),
    "matmul": Op("matmul", lambda c, rng: [_draw(c, rng, (c.shape[0], K_DIM)), rng.standard_normal((K_DIM, c.shape[1]))],
                 lambda a, b: a @ b,                     # numpy 的 fp64 matmul 走 BLAS 双精度
                 {"mlx": lambda a, b: a @ b, "mps": lambda a, b: a @ b, "metal": lambda a, b: metal_ops.matmul(a, b)},
                 skips=FP16_RANGE),
    "sdpa": Op("sdpa", _sdpa_make, _sdpa_ref,
               {"mlx": lambda q, k, v: mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=1.0 / np.sqrt(SDPA["dim"]), mask="causal"),
                "mps": lambda q, k, v: F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, scale=1.0 / np.sqrt(SDPA["dim"]))},
               skips=FP16_RANGE),
    "gelu": Op("gelu", lambda c, rng: [_draw(c, rng)],
               lambda x: x * 0.5 * (1.0 + _erf(x / np.sqrt(2.0))),
               {"mlx": lambda x: nn.gelu(x), "mps": lambda x: F.gelu(x)}),
    "silu": Op("silu", lambda c, rng: [_draw(c, rng)],
               _silu_ref,
               {"mlx": lambda x: nn.silu(x), "mps": lambda x: F.silu(x)}),
    "exp": Op("exp", lambda c, rng: [_draw(c, rng)], lambda x: np.exp(x),
              {"mlx": lambda x: mx.exp(x), "mps": lambda x: torch.exp(x)},
              skips=FP16_RANGE),
    "add": Op("add", lambda c, rng: [_draw(c, rng), rng.standard_normal(c.shape[1]) * c.scale],
              lambda a, b: a + b,
              {"mlx": lambda a, b: a + b, "mps": lambda a, b: a + b}),
}


def to_device(x64: np.ndarray, impl: str, dtype: str, noncontig: bool):
    """fp64 numpy → 被测实现的设备数组。noncontig 时底层放大 2 倍再隔行隔列切片，得到带 stride 的视图。"""
    if noncontig:
        x64 = np.repeat(np.repeat(x64, 2, axis=0), 2, axis=1)
    if impl == "mps":
        t = torch.from_numpy(np.ascontiguousarray(x64, dtype=np.float32)).to(TORCH_DTYPE[dtype]).to("mps")
        return t[::2, ::2] if noncontig else t
    a = mx.array(np.ascontiguousarray(x64, dtype=np.float32)).astype(MLX_DTYPE[dtype])
    return a[::2, ::2] if noncontig else a


def to_np64_dev(x) -> np.ndarray:
    """设备数组 → fp64 numpy（取的是舍入到被测 dtype 之后的真实输入值）。"""
    if torch.is_tensor(x):
        return x.detach().cpu().double().numpy()
    return np.asarray(x.astype(mx.float32)).astype(np.float64)


def evaluate(out, dev_inputs: list, op: Op) -> np.ndarray:
    """跑参考实现：输入用设备上那份（已舍入）。"""
    return op.ref(*[to_np64_dev(x) for x in dev_inputs])
