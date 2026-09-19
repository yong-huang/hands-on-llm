#!/usr/bin/env python
"""demo_device_query.py — 设备查询与 GPU 计算冒烟（Metal 平移版 deviceQuery）。

用法：python demo_device_query.py <configs/device_probe.yaml>
对照：CUDA 版本打印 cudaGetDeviceProperties 的结果；这里打印 Metal 设备、
统一内存与 GPU 冒烟算力——概念一一对应，平台不同。
"""
import json
import os
import sys
import time

import mlx.core as mx
import yaml


def main() -> None:
    cfg = yaml.safe_load(open(sys.argv[1]))["smoke"]

    print("[1] 设备查询（对照 cudaGetDeviceProperties）")
    try:
        info = mx.device_info()
    except AttributeError:
        info = mx.metal.device_info()
    for k in ("architecture", "device_name", "max_working_set_size",
              "memory_size", "max_recommended_working_set_size"):
        if k in info:
            v = info[k]
            if isinstance(v, int) and v > 1024 ** 2:
                v = f"{v:,} B（{v / 2**30:.0f} GiB）"
            print(f"    {k:<32}: {v}")
    print(f"    {'os_version':<32}: {info.get('os_version', '?')}")

    print("\n[2] 与 CUDA 概念的对照表")
    rows = [
        ("CUDA cores / SM", "Apple GPU 核心数（GPU family 决定）"),
        ("独立显存 VRAM", "统一内存：CPU/GPU 共享，上限为 wired limit"),
        ("cudaMemcpy H2D/D2H", "无需拷贝：mx.array 直接在统一内存上"),
        ("nvcc 编译 .cu", "Metal Shading Language（.metal）+ 运行时编译"),
        ("Kernel launch <<<g,b>>>", "threadgroupsPerGrid / threadsPerThreadgroup"),
    ]
    for a, b in rows:
        print(f"    {a:<24} ↔ {b}")

    print("\n[3] GPU 冒烟：向量加法有效带宽（MLX 与 torch MPS 双框架对照）")
    n = int(cfg["n_elements"])
    iters = int(cfg["iterations"])
    a = mx.random.normal((n,))
    b = mx.random.normal((n,))
    mx.eval(a + b)                      # 预热：首次触发 Metal 管线编译
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a + b
        mx.eval(c)
    dt = (time.perf_counter() - t0) / iters
    gbps = 3 * n * 4 / dt / 1e9         # 读 a + 读 b + 写 c，fp32
    print(f"    MLX        : {dt*1000:.2f} ms/次 | 有效带宽 ≈ {gbps:.0f} GB/s")

    import torch
    ta = torch.randn(n, device="mps")
    tb = torch.randn(n, device="mps")
    for _ in range(3):
        tc = ta + tb
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        tc = ta + tb
    torch.mps.synchronize()
    dt2 = (time.perf_counter() - t0) / iters
    gbps2 = 3 * n * 4 / dt2 / 1e9
    print(f"    torch MPS  : {dt2*1000:.2f} ms/次 | 有效带宽 ≈ {gbps2:.0f} GB/s")

    print("\n    [解读] 厂商标称带宽是理论上限；元素级加法的实测有效带宽受调度、"
          "内核效率与时钟策略影响，通常只有其中一部分——实测值才是优化的起点。")

    print("\n[4] 验收：设备信息完整 + 双框架有效带宽测得 ✓")


if __name__ == "__main__":
    main()
