#!/usr/bin/env python
"""demo_gemm.py — GEMM 的四种写法：从朴素循环到 Metal 加速的矩阵乘。

用法：python demo_gemm.py <configs/gemm.yaml>
教学点：tiling（分块）不是玄学——朴素实现的每一步乘加都要重新取数，
分块让一块数据加载后做满一整块的计算（计算/访存比陡增）。
"""
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np
import yaml


def naive_matmul(a, b):
    """纯 Python 三重循环（仅演示：复杂度 O(n³)，大尺寸跑不动）"""
    n, m = a.shape
    m2, k = b.shape
    c = np.zeros((n, k), dtype=np.float32)
    for i in range(n):
        for j in range(k):
            acc = 0.0
            for t in range(m):
                acc += float(a[i, t]) * float(b[t, j])
            c[i, j] = acc
    return c


def bench(fn, *args, reps=5):
    fn(*args)                                # 预热
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(*args)
        dt = time.perf_counter() - t0
        best = min(best, dt)
    return best


def main() -> None:
    cfg = yaml.safe_load(open(sys.argv[1]))
    out = {}

    # ── 1. 朴素三重循环（NumPy 向量化单行，CPU，256×256）──
    n_small = int(cfg["naive_size"])
    a = np.random.randn(n_small, n_small).astype(np.float32)
    b = np.random.randn(n_small, n_small).astype(np.float32)
    t0 = time.perf_counter()
    ref = a @ b                              # NumPy BLAS 作为正确性基准
    dt_blas = time.perf_counter() - t0
    gf_blas = 2 * n_small**3 / dt_blas / 1e9
    print(f"[1] CPU BLAS {n_small}³      : {dt_blas*1000:8.2f} ms | {gf_blas:7.1f} GFLOPS")

    t0 = time.perf_counter()
    naive_matmul(a, b)
    dt_naive = time.perf_counter() - t0
    gf_naive = 2 * n_small**3 / dt_naive / 1e9
    print(f"    朴素三重循环同尺寸: {dt_naive*1000:8.2f} ms | {gf_naive:7.2f} GFLOPS"
          f"（慢 {dt_naive/dt_blas:.0f} 倍——这就是访存模式的代价）")
    out["naive_vs_blas"] = round(dt_naive / dt_blas)

    # ── 2. MLX 三种实现（GPU）──
    N = int(cfg["gemm_size"])
    ax = mx.random.normal((N, N))
    bx = mx.random.normal((N, N))

    def mlx_naive(a, b):
        # 广播乘 + 求和：数学正确但中间张量巨大（无分块）
        out = (a[:, :, None] * b[:, None, :]).sum(axis=1)
        mx.eval(out)                     # MLX 惰性求值：不物化就不耗时
        return out

    def mlx_matmul(a, b):
        out = a @ b
        mx.eval(out)
        return out

    # 正确性（与 CPU BLAS 在小尺寸上对比）
    t0 = time.perf_counter()
    c_check = np.array(mx.matmul(mx.array(a), mx.array(b)))
    err = float(np.abs(c_check - ref).max())
    print(f"\n[2] GPU mx.matmul {N}³ 正确性: 最大误差 {err:.4f}（fp32 累加顺序不同）")

    rows = []
    for name, fn in (("朴素广播(无分块)", mlx_naive), ("mx.matmul(分块内核)", mlx_matmul)):
        dt = bench(fn, ax, bx, reps=int(cfg["reps"]))
        gf = 2 * N**3 / dt / 1e9
        rows.append((name, dt, gf))
        print(f"    {name:<18} : {dt*1000:8.2f} ms | {gf:7.1f} GFLOPS")

    md = [
        f"# GEMM 优化实验卡（N={N}）",
        "",
        "| 实现 | 耗时 (ms) | 吞吐 (GFLOPS) |",
        "|---|---|---|",
        f"| CPU BLAS {n_small}³（对照） | {dt_blas*1000:.2f} | {gf_blas:.1f} |",
        f"| 朴素三重循环（同尺寸） | {dt_naive*1000:.2f} | {gf_naive:.2f} |",
    ]
    for name, dt, gf in rows:
        md.append(f"| GPU {name} | {dt*1000:.2f} | {gf:.1f} |")
    md += [
        "",
        f"- 朴素广播版中间张量 {N}×{N}×{N} fp32 ≈ {N**3*4/2**30:.1f} GiB——"
        "无分块的实现被内存带宽掐死",
        "- mx.matmul 的 Metal 内核用分块+共享内存复用：一次取数做满一块乘加",
        f"- 朴素循环与 BLAS 差 {out['naive_vs_blas']} 个数量级：访存模式决定一切",
    ]
    open(sys.argv[2], "w").write("\n".join(md))
    print("实验卡已写入", sys.argv[2])


if __name__ == "__main__":
    main()
