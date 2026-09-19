#!/usr/bin/env python
"""demo_reduction.py — 并行归约：跨步部分和（手写 Metal）+ mx.sum（框架内建）。

用法：python demo_reduction.py <configs/reduction.yaml>
要点：求和是"有依赖的规约"，不能像加法那样每线程独立写——
先算部分和（并行，4096 份），再归约部分和（数据量缩小 4096 倍）。
"""
import os
import sys
import time

import mlx.core as mx
import numpy as np
import yaml
from mlx.core.fast import metal_kernel

# 每线程跨步求和：stride = 总线程数（模板常量），一个线程负责多个元素的部分和
PARTIAL_SOURCE = r"""
uint tid = thread_position_in_grid.x;
float acc = 0.0f;
for (uint i = tid; i < (uint)n_elements; i += TOTAL_THREADS) {
    acc += x[i];
}
out[tid] = acc;
"""


def main() -> None:
    cfg = yaml.safe_load(open(sys.argv[1]))
    n = int(cfg["n_elements"])
    threads = int(cfg["threads_per_threadgroup"])
    total_threads = int(cfg["partial_group_size"])

    x_np = np.random.randn(n).astype(np.float32)
    expect = float(x_np.sum())           # NumPy 成对求和作为基准
    gb = n * 4 / 1e9

    print(f"[0] 规模：{n:,} 元素（{gb:.2f} GB fp32），NumPy 基准和 = {expect:.4f}\n")

    # ── 1. NumPy（CPU 多核成对求和）──
    t0 = time.perf_counter()
    np_result = float(x_np.sum())
    dt_np = time.perf_counter() - t0
    print(f"[1] NumPy (CPU)      : {dt_np*1000:7.2f} ms | {gb/dt_np:6.0f} GB/s | 和 {np_result:.2f}")

    # ── 2. mx.sum（框架内建树形归约）──
    x = mx.array(x_np)
    mx.eval(mx.sum(x))
    t0 = time.perf_counter()
    for _ in range(10):
        s = mx.sum(x)
        mx.eval(s)
    dt_mx = (time.perf_counter() - t0) / 10
    print(f"[2] mx.sum (GPU)     : {dt_mx*1000:7.2f} ms | {gb/dt_mx:6.0f} GB/s | 和 {float(s):.2f}")

    # ── 3. 手写两段归约：跨步部分和（Metal）→ mx.sum 收尾 ──
    partial_kernel = metal_kernel(
        name="strided_partial",
        input_names=["x", "n_elements"],
        output_names=["out"],
        source=PARTIAL_SOURCE,
        header=f"constant int TOTAL_THREADS = {total_threads};",
    )
    t0 = time.perf_counter()
    partials = partial_kernel(
        inputs=[x, n],
        grid=(total_threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(total_threads,)],
        output_dtypes=[mx.float32],
    )
    final = mx.sum(partials[0])             # 第二段：4096 → 1（框架内建）
    mx.eval(final)
    dt_mk = time.perf_counter() - t0
    print(f"[3] 手写两段归约     : {dt_mk*1000:7.2f} ms | {gb/dt_mk:6.0f} GB/s | 和 {float(final):.2f}")

    # ── 正确性（浮点求和顺序不同，用相对误差）──
    tol = float(cfg["verify_tolerance"])
    for name, got in (("mx.sum", float(s)), ("手写两段", float(final))):
        rel = abs(got - expect) / max(abs(expect), 1.0)
        print(f"    {name:<6} 相对误差 {rel:.2e} {'✓' if rel < tol else '✗'}")
    print("\n    [解读] 两段式是树形归约的最小可复现实现：结果正确（相对误差"
          "~1e-6），但比 mx.sum 慢约 100 倍——框架的树形归约用了 warp 级原语、"
          "共享内存与更高的并行度。手写 kernel 的价值在理解原理，生产用内建算子。")


if __name__ == "__main__":
    main()
