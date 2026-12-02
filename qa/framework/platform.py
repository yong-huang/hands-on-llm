"""platform.py — 后端抽象：同一份算子测试跑在 MLX / torch MPS / numpy 三个后端上。

对应真实芯片栈里的 Platform / Worker 接口（vLLM 的 WorkerBase、PyTorch 的 PrivateUse1 后端）：
上层测试只认 Platform 的方法，不认具体后端；接一块新芯片 = 新增一个 Platform 子类，用例一行不改。
无卡 CI 容器里 detect() 落到 CpuPlatform，有卡的用例靠 Platform.available() 跳过而不是报错。
"""
from __future__ import annotations

import importlib

import numpy as np

from framework.compare import to_np64

_NP = {"fp32": np.float32, "fp16": np.float16}


class Platform:
    name = "base"
    dtypes: tuple[str, ...] = ()        # 这个后端能算的精度（决定算子矩阵里哪些格子跑得了）

    def available(self) -> bool:
        raise NotImplementedError

    def as_dtype(self, x: np.ndarray, dtype: str) -> object:
        """fp64 numpy → 后端数组（按 dtype 落精度）。"""
        raise NotImplementedError

    def matmul(self, a, b):
        raise NotImplementedError

    def synchronize(self) -> None:
        raise NotImplementedError

    def memory(self) -> dict:
        """{"active_bytes": 已分配, "peak_bytes": 峰值}——后端自己都说不清的项记 None。"""
        raise NotImplementedError

    def supports(self, dtype: str) -> bool:
        return dtype in self.dtypes

    def to_np64(self, x) -> np.ndarray:
        return to_np64(x)


class CpuPlatform(Platform):
    """numpy：没有 fp64 之外的原生低精度矩阵乘，fp16 存储按 fp16、累加走 fp32（numpy 的 half 循环内部用 float）。没有 bf16。"""
    name = "cpu"
    dtypes = ("fp32", "fp16")

    def available(self) -> bool:
        return True

    def as_dtype(self, x: np.ndarray, dtype: str) -> np.ndarray:
        if dtype not in _NP:
            raise ValueError(f"cpu 后端不支持 {dtype}")
        return x.astype(_NP[dtype])

    def matmul(self, a, b):
        return np.matmul(a, b)

    def synchronize(self) -> None:
        pass                                        # 同步执行，没有要等的

    def memory(self) -> dict:
        return {"active_bytes": None, "peak_bytes": None}


class MlxPlatform(Platform):
    name = "mlx"
    dtypes = ("fp32", "fp16", "bf16")               # MLX 没有 fp64

    def __init__(self) -> None:
        self._mx = None                             # 懒加载：detect() 要先构造再问 available()，没装 MLX 不能在构造时就炸

    @property
    def mx(self):
        if self._mx is None:
            self._mx = importlib.import_module("mlx.core")
        return self._mx

    def available(self) -> bool:
        try:
            importlib.import_module("mlx.core")
            return True
        except ImportError:
            return False

    def as_dtype(self, x: np.ndarray, dtype: str) -> object:
        if dtype not in self.dtypes:
            raise ValueError(f"mlx 后端不支持 {dtype}")
        return self.mx.array(x.astype(np.float32)).astype({"fp32": self.mx.float32, "fp16": self.mx.float16, "bf16": self.mx.bfloat16}[dtype])

    def matmul(self, a, b):
        return self.mx.matmul(a, b)

    def to_np64(self, x) -> np.ndarray:
        return to_np64(x)                           # bf16 先升 fp32 再转 fp64

    def synchronize(self) -> None:
        self.mx.synchronize()

    def memory(self) -> dict:
        return {"active_bytes": int(self.mx.get_active_memory()), "peak_bytes": int(self.mx.get_peak_memory())}

    def info(self) -> str:
        d = self.mx.default_device()
        return f"mlx {self.mx.__version__} device={d.type}"


class TorchMpsPlatform(Platform):
    name = "mps"
    dtypes = ("fp32", "fp16", "bf16")               # bf16 矩阵乘要 macOS 14+；探测失败就把它摘掉

    def __init__(self) -> None:
        self._torch = None                          # 懒加载，理由同 MlxPlatform

    @property
    def torch(self):
        if self._torch is None:
            self._torch = importlib.import_module("torch")
        return self._torch

    def available(self) -> bool:
        try:
            torch = importlib.import_module("torch")
        except ImportError:
            return False
        return bool(torch.backends.mps.is_available())

    def as_dtype(self, x: np.ndarray, dtype: str) -> object:
        if dtype not in self.dtypes:
            raise ValueError(f"mps 后端不支持 {dtype}")
        t = {"fp32": self.torch.float32, "fp16": self.torch.float16, "bf16": self.torch.bfloat16}[dtype]
        return self.torch.from_numpy(x.astype(np.float32)).to("mps").to(t)

    def matmul(self, a, b):
        return self.torch.matmul(a, b)

    def synchronize(self) -> None:
        self.torch.mps.synchronize()

    def memory(self) -> dict:
        m = self.torch.mps
        return {"active_bytes": int(m.current_allocated_memory()), "peak_bytes": int(m.driver_allocated_memory())}

    def info(self) -> str:
        return f"torch {self.torch.__version__} mps bf16={self.supports('bf16')}"


def detect(order: tuple[str, ...] = ("mlx", "mps", "cpu")) -> Platform:
    """按顺序找第一个可用后端；本机是 mlx，无卡容器是 cpu。"""
    table = {"mlx": MlxPlatform, "mps": TorchMpsPlatform, "cpu": CpuPlatform}
    for name in order:
        p = table[name]()
        if p.available():
            return p
    raise RuntimeError(f"没有可用后端：{order}")


def probe_bf16(p: Platform) -> bool:
    """真算一次 bf16 矩阵乘：算不出来（老系统 / 缺内核）就不认这个精度。"""
    try:
        p.synchronize()
        p.matmul(p.as_dtype(np.eye(4), "bf16"), p.as_dtype(np.eye(4), "bf16"))
        p.synchronize()
        return True
    except Exception:                                # noqa: BLE001 —— 后端报什么错都要兜住，结论就是"不支持"
        return False
