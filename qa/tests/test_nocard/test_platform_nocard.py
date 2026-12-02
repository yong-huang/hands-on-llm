"""无卡也跑的后端抽象用例：detect() 的回退顺序、cpu 后端的矩阵乘、不支持的精度要明确拒绝。"""
from __future__ import annotations

import numpy as np
import pytest

from framework.platform import CpuPlatform, MlxPlatform, TorchMpsPlatform, detect, probe_bf16

pytestmark = pytest.mark.nocard


def test_detect_falls_back_to_cpu_when_nothing_else():
    cpu = detect(("cpu",))
    assert isinstance(cpu, CpuPlatform) and cpu.name == "cpu" and cpu.available()


def test_detect_order_is_respected(monkeypatch):
    monkeypatch.setattr(MlxPlatform, "available", lambda self: False)
    monkeypatch.setattr(TorchMpsPlatform, "available", lambda self: False)
    assert isinstance(detect(("mlx", "mps", "cpu")), CpuPlatform)          # 两个有卡后端都不可用 → cpu


def test_detect_raises_when_order_has_no_usable_backend():
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(CpuPlatform, "available", lambda self: False)
    with pytest.raises(RuntimeError):
        detect(("cpu",))
    monkeypatch.undo()


def test_cpu_matmul_matches_numpy_and_keeps_dtype():
    p = CpuPlatform()
    a, b = np.random.default_rng(0).standard_normal((16, 32)), np.random.default_rng(1).standard_normal((32, 8))
    out = p.matmul(p.as_dtype(a, "fp32"), p.as_dtype(b, "fp32"))
    assert out.dtype == np.float32 and np.allclose(out, a @ b, rtol=1e-5, atol=1e-5)


def test_cpu_fp16_storage_rounds():
    p = CpuPlatform()
    assert float(p.as_dtype(np.array([1.0001]), "fp16")[0]) == float(np.float16(1.0001))


@pytest.mark.parametrize("cls,dtype", [(CpuPlatform, "bf16"), (CpuPlatform, "fp64"), (MlxPlatform, "fp64"), (TorchMpsPlatform, "fp64")])
def test_unsupported_dtype_is_rejected(cls, dtype):
    assert not cls().supports(dtype)
    with pytest.raises(ValueError):
        cls().as_dtype(np.ones((2, 2)), dtype)


def test_cpu_memory_counters_are_unknown_not_zero():
    """cpu 后端没有显存计数：记 None（不知道），不能记 0（会被当成"没占用"）。"""
    m = CpuPlatform().memory()
    assert m == {"active_bytes": None, "peak_bytes": None}


def test_available_is_a_bool_on_every_backend():
    for cls in (CpuPlatform, MlxPlatform, TorchMpsPlatform):
        assert isinstance(cls().available(), bool)                       # 没装 mlx / torch 的机器上也要给 bool，不能抛异常


def test_probe_bf16_on_cpu_is_false():
    assert probe_bf16(CpuPlatform()) is False
