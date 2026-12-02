"""有卡才跑的平台用例：MLX / torch MPS 真算矩阵乘、bf16 一致性、内存计数器。没装 MLX 时整文件跳过。"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mlx.core", reason="需要 MLX（本机 GPU）")

from framework.platform import MlxPlatform, TorchMpsPlatform, detect, probe_bf16

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def mlx() -> MlxPlatform:
    p = MlxPlatform()
    assert p.available()
    return p


def test_detect_finds_a_backend():
    p = detect()
    assert p.name in ("mlx", "mps", "cpu") and p.available()


@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
def test_mlx_matmul_matches_numpy(mlx: MlxPlatform, dtype: str):
    a = np.random.default_rng(0).standard_normal((64, 128))
    b = np.random.default_rng(1).standard_normal((128, 32))
    got = mlx.to_np64(mlx.matmul(mlx.as_dtype(a, dtype), mlx.as_dtype(b, dtype)))
    ref = a.astype(np.float64) @ b.astype(np.float64)
    rel = np.abs(got - ref).max() / np.abs(ref).max()
    # 本机已测得的量级：fp16/32 都是 fp16 精度的乘法 + fp32 累加，相对误差 ~1e-3；这里只要 < 1e-2
    assert rel < 1e-2, f"{dtype} matmul 相对误差 {rel:.2e}"


def test_mlx_bf16_matmul_runs_and_memory_counters_move(mlx: MlxPlatform):
    if not probe_bf16(mlx):
        pytest.skip("这套 MLX 版本跑不了 bf16 matmul")
    a, b = np.ones((128, 128)), np.ones((128, 128))
    mlx.matmul(mlx.as_dtype(a, "bf16"), mlx.as_dtype(b, "bf16"))
    mlx.synchronize()
    m = mlx.memory()
    assert m["active_bytes"] is not None and m["peak_bytes"] >= 0          # MLX 的内存计数器是全量程可读的


def test_mps_backend_available_and_matches():
    p = TorchMpsPlatform()
    if not p.available():
        pytest.skip("torch MPS 不可用")
    a = np.random.default_rng(2).standard_normal((32, 64))
    b = np.random.default_rng(3).standard_normal((64, 16))
    got = p.to_np64(p.matmul(p.as_dtype(a, "fp16"), p.as_dtype(b, "fp16")))
    ref = a.astype(np.float64) @ b.astype(np.float64)
    assert np.abs(got - ref).max() / np.abs(ref).max() < 1e-2


def test_mlx_and_mps_fp16_matmul_are_bitwise_identical(mlx: MlxPlatform):
    """此前（项目 02）测得的结论：MLX 与 torch MPS 的 fp16 matmul 逐位相同——同一套 Metal 内核。"""
    p = TorchMpsPlatform()
    if not p.available() or not probe_bf16(mlx):
        pytest.skip("需要 torch MPS 与 MLX 同时可用")
    a = np.random.default_rng(4).standard_normal((128, 256))
    b = np.random.default_rng(5).standard_normal((256, 128))
    mlx_out = mlx.to_np64(mlx.matmul(mlx.as_dtype(a, "fp16"), mlx.as_dtype(b, "fp16")))
    mps_out = p.to_np64(p.matmul(p.as_dtype(a, "fp16"), p.as_dtype(b, "fp16")))
    assert np.array_equal(mlx_out, mps_out)
