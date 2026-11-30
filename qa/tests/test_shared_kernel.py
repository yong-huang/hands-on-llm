"""test_shared_kernel.py — 两个框架逐位一致，不代表它们互相验证过。

MLX 与 torch MPS 的 fp16 / bf16 matmul 走的是同一个底层 Metal kernel，结果逐位相同；
把其中一个当另一个的「参考」，等于拿被测对象自己验证自己。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlx.core", reason="需要 MLX（本机 GPU）")

import mlx.core as mx
import torch

from framework.compare import compare, load_tolerance, tol_for
from framework.ops import K_DIM, to_device

TOL = load_tolerance(Path(__file__).resolve().parents[1] / "framework" / "tolerance.yaml")


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_mlx_and_mps_matmul_are_bitwise_identical(dtype, record):
    rng = np.random.default_rng(7)
    a64, b64 = rng.standard_normal((128, K_DIM)), rng.standard_normal((K_DIM, 128))
    out_mlx = to_device(a64, "mlx", dtype, False) @ to_device(b64, "mlx", dtype, False)
    out_mps = to_device(a64, "mps", dtype, False) @ to_device(b64, "mps", dtype, False)
    torch.mps.synchronize()
    mx.eval(out_mlx)
    res = compare(out_mlx, out_mps, tol_for(TOL, "matmul", "mlx", dtype), dtype)
    record(op="matmul", impl="mlx-vs-mps", dtype=dtype, case="random", **res.as_dict())
    assert res.exact, f"MLX 与 torch MPS 的 {dtype} matmul 竟然不一致：{res.summary()}"
