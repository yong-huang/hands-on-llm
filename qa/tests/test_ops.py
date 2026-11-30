"""算子正确性用例：算子 × 实现 × dtype × 输入用例 的参数化矩阵，全部对标 CPU fp64 参考。

矩阵规模 = Σ(每个算子的实现数) × 3 种 dtype × 7 类输入（按算子剔除不适用的用例）。
任何一格的结论不是 EXACT / PASS 即失败，失败信息里带全部指标与最坏元素位置。
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlx.core", reason="需要 MLX（本机 GPU）")

import mlx.core as mx
import torch

from framework.compare import DTYPES, compare, load_tolerance, tol_for
from framework.ops import CASES, OPS, evaluate, to_device

TOL = load_tolerance(Path(__file__).resolve().parents[1] / "framework" / "tolerance.yaml")

PARAMS = [pytest.param(op, impl, dtype, case, id=f"{op}-{impl}-{dtype}-{case}")
          for op, o in OPS.items() for impl in o.impls for dtype in DTYPES
          for case in CASES if case not in o.skips]


def run_case(op_name: str, impl: str, dtype: str, case_name: str, mutant: str | None = None):
    """跑一格：造输入 → 上设备 → 被测实现 → 对 fp64 参考比对。返回 (Result, 输入用例)。"""
    o, c = OPS[op_name], CASES[case_name]
    rng = np.random.default_rng(zlib.crc32(f"{op_name}/{case_name}".encode()))   # 每格固定种子，可复现
    dev = [to_device(x, impl, dtype, c.layout == "noncontig" and x.ndim == 2) for x in o.make(c, rng)]
    if mutant:                                             # 变异体：直接调带缺陷的手写 kernel
        from kernels import metal_ops
        out = getattr(metal_ops, op_name)(*dev, mutant=mutant)
    else:
        out = o.impls[impl](*dev)
    torch.mps.synchronize() if impl == "mps" else mx.eval(out)
    res = compare(out, evaluate(out, dev, o), tol_for(TOL, op_name, impl, dtype), dtype)
    return res, c


@pytest.mark.gpu
@pytest.mark.parametrize("op,impl,dtype,case", PARAMS)
def test_op(op, impl, dtype, case, record):
    res, _ = run_case(op, impl, dtype, case)
    record(op=op, impl=impl, dtype=dtype, case=case, **res.as_dict())
    assert res.verdict in ("EXACT", "PASS"), f"{op}/{impl}/{dtype}/{case}: {res.summary()}"
