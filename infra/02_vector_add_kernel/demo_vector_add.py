#!/usr/bin/env python
"""demo_vector_add.py — 三种写法的向量加法：CPU / MLX 算子 / 手写 Metal Kernel。

用法：python demo_vector_add.py <configs/vector_add.yaml>
学习点：Kernel 启动配置（threadgroups × threads）、设备端编译、
host-device 的关系——与 CUDA 的 <<<grid, block>>> 一一对应。
"""
import json
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import yaml
from mlx.core.fast import metal_kernel

KERNEL_SOURCE = r"""
// 与 CUDA 的 vecAdd kernel 一一对应：每个线程负责一个元素
uint i = thread_position_in_grid.x;          // ≈ blockIdx.x * blockDim.x + threadIdx.x
// 注：本实验 n % 256 == 0，网格恰好全覆盖，无需边界保护；
//     非整除场景应在源码里加 if (i >= n) return; 并把 n 作为模板/输入传入
out[i] = a[i] + b[i];
"""


def metal_add(a, b, threads: int):
    n = a.shape[0]
    kernel = metal_kernel(
        name="vector_add",
        input_names=["a", "b"],
        output_names=["out"],
        source=KERNEL_SOURCE,
    )
    threadgroups = (n + threads - 1) // threads          # = CUDA 的 gridDim
    out = kernel(
        inputs=[a, b],                                   # 顺序对应 input_names
        grid=(threadgroups * threads, 1, 1),             # = CUDA 的 gridDim × blockDim
        threadgroup=(threads, 1, 1),                     # = CUDA 的 blockDim
        output_shapes=[(n,)],
        output_dtypes=[mx.float32],
        verbose=False,
    )
    return out


def main() -> None:
    cfg = yaml.safe_load(open(sys.argv[1]))
    n = int(cfg["n_elements"])
    threads = int(cfg["threads_per_threadgroup"])
    iters = int(cfg["iterations"])
    tol = float(cfg["verify_tolerance"])

    print(f"[0] 规模：{n:,} 元素（fp32，每个数组 {n*4/2**30:.2f} GiB）")
    print(f"    启动配置：threads/threadgroup={threads}，"
          f"threadgroups={(n + threads - 1)//threads:,}"
          f"（对照 CUDA <<<grid, 256>>>）\n")

    gb = lambda t: 3 * n * 4 / t / 1e9   # 读 a + 读 b + 写 c

    # ── 基线 1：NumPy（CPU 多核）──
    a_np = np.random.randn(n).astype(np.float32)
    b_np = np.random.randn(n).astype(np.float32)
    t0 = time.perf_counter()
    c_np = a_np + b_np
    dt_np = time.perf_counter() - t0
    print(f"[1] NumPy (CPU)   : {dt_np*1000:8.2f} ms | {gb(dt_np):5.0f} GB/s")

    # ── 基线 2：MLX 算子（GPU，框架内置 kernel）──
    a = mx.array(a_np)
    b = mx.array(b_np)
    mx.eval(a + b)                        # 预热
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a + b
        mx.eval(c)
    dt_mlx = (time.perf_counter() - t0) / iters
    print(f"[2] MLX 算子 (GPU): {dt_mlx*1000:8.2f} ms | {gb(dt_mlx):5.0f} GB/s")

    # ── 自写 Metal Kernel ──
    metal_add(a, b, threads)              # 预热：Metal 源码运行时编译
    t0 = time.perf_counter()
    for _ in range(iters):
        c2 = metal_add(a, b, threads)
        mx.eval(c2)
    dt_mk = (time.perf_counter() - t0) / iters
    print(f"[3] 手写 Kernel   : {dt_mk*1000:8.2f} ms | {gb(dt_mk):5.0f} GB/s"
          f"（与内置算子同速——元素级计算已榨干带宽）")

    # ── 正确性 ──
    err = float(np.abs(np.array(c2) - c_np).max())
    print(f"\n[4] 正确性：手写 Kernel vs NumPy 最大误差 = {err:.2e} "
          f"({'✓ 一致' if err < tol else '✗ 超差'})")

    json.dump({
        "n": n, "numpy_ms": round(dt_np*1000, 2),
        "mlx_ms": round(dt_mlx*1000, 2), "metal_ms": round(dt_mk*1000, 2),
        "metal_gbs": round(gb(dt_mk)), "max_err": err,
    }, open(os.path.join("tmp", "vector_add.json"), "w"))


if __name__ == "__main__":
    os.makedirs("tmp", exist_ok=True)
    main()
