"""实验 09 主程序：分块 Attention 的内存收益、数值等价与延迟对照。

验收（docs/llm_engine_dev.md 项目 9）：
  ① 8K 上下文：分块版峰值内存 < 朴素全矩阵版 1/3（torch profiler 实测）
  ② 分块版输出与朴素版 allclose（fp32 atol=1e-4，CPU 与 MPS 双验）
  ③ 与 torch SDPA 的延迟对照表（MPS，fp32，8K）

口径说明：
- 内存对照在 **CPU** 上做：MPS 无公开的峰值内存接口，CPU 的 torch
  profiler 可按事件时间线累积出真实峰值；算法收益与设备无关，
  理论分数矩阵大小同表列出。
- 延迟对照在 **MPS** 上做（生产设备）；教学版分块循环不追求赢过
  SDPA（Apple 融合内核），表如实展示差距——这是「懂原理」与
  「造轮子」的边界。

用法：python flash_attn_lab.py --out <报告.md> [--seq 8192] [--device mps]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from minivll.flash_attn import flash_attention_blockwise, naive_attention

REPEAT = 3


def peak_cpu_bytes(fn) -> int:
    """按事件时间线累积 self_cpu_memory_usage，取运行峰值。"""
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    total, peak = 0, 0
    for e in sorted(prof.events(), key=lambda e: e.time_range.start):
        total += e.self_cpu_memory_usage
        peak = max(peak, total)
    return peak


def bench(fn, repeat: int = REPEAT) -> float:
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    seq, nh, hd = args.seq, 16, 128
    ok_all = True
    L = ["# engine 09 · 分块 Attention 报告（FlashAttention 思想教学版）\n",
         f"- 形状：{nh} 头 × seq {seq} × head_dim {hd}，fp32，block_q=block_k=1024",
         f"- 理论分数矩阵：朴素 {nh * seq * seq * 4 / 1e9:.2f} GB vs "
         f"分块 {nh * 1024 * seq * 4 / 1e9:.2f} GB/块\n"]

    # ---------- 验收 ①：8K 峰值内存对照（CPU + profiler） ----------
    torch.manual_seed(0)
    qc = torch.randn(nh, seq, hd)
    kc = torch.randn(nh, seq, hd)
    vc = torch.randn(nh, seq, hd)
    peak_n = peak_cpu_bytes(lambda: naive_attention(qc, kc, vc))
    peak_f = peak_cpu_bytes(lambda: flash_attention_blockwise(qc, kc, vc))
    ratio = peak_f / peak_n
    mem_ok = ratio < 1 / 3
    ok_all &= mem_ok
    L += ["## 验收 ①：8K 峰值内存对照（CPU · torch profiler 事件时间线）", "",
          f"| 实现 | 实测峰值 | 与朴素版之比 |",
          f"|:---|---:|---:|",
          f"| 朴素全矩阵 | {peak_n / 1e9:.2f} GB | 100% |",
          f"| 分块 online-softmax | {peak_f / 1e6:.0f} MB | **{ratio * 100:.1f}%** |",
          "",
          f"- 阈值 <33.3%：{'✅ 达标' if mem_ok else '❌ 未达标'}"
          f"（朴素版的巨物是 scores+softmax 两份 4.3 GB；分块版任何时刻只持有"
          f"一个 67 MB 的块）\n"]

    # ---------- 验收 ②：数值等价（CPU + MPS，fp32 atol=1e-4） ----------
    L += ["## 验收 ②：分块版 vs 朴素版 allclose（fp32 atol=1e-4）", ""]
    ref_c = naive_attention(qc, kc, vc)
    blk_c = flash_attention_blockwise(qc, kc, vc)
    d_c = (ref_c - blk_c).abs().max().item()
    ok_c = torch.allclose(ref_c, blk_c, atol=1e-4)
    ok_all &= ok_c
    L.append(f"- CPU：max_abs_diff = {d_c:.3e}，{'✅' if ok_c else '❌'}")
    del ref_c, blk_c, qc, kc, vc
    if device == "mps":
        qm = torch.randn(nh, seq, hd, device=device)
        km = torch.randn(nh, seq, hd, device=device)
        vm = torch.randn(nh, seq, hd, device=device)
        ref_m = naive_attention(qm, km, vm)
        blk_m = flash_attention_blockwise(qm, km, vm)
        d_m = (ref_m - blk_m).abs().max().item()
        ok_m = torch.allclose(ref_m, blk_m, atol=1e-4)
        ok_all &= ok_m
        L.append(f"- MPS：max_abs_diff = {d_m:.3e}，{'✅' if ok_m else '❌'}")
        L.append("")
        # ---------- 验收 ③：延迟对照（MPS，fp32，中位数） ----------
        t_naive = bench(lambda: naive_attention(qm, km, vm))
        t_blk = bench(lambda: flash_attention_blockwise(qm, km, vm))

        def sdpa():
            torch.nn.functional.scaled_dot_product_attention(qm, km, vm)
        t_sdpa = bench(sdpa)
        L += ["## 验收 ③：8K 延迟对照（MPS · fp32 · 3 次取中位数）", "",
              f"| 实现 | 中位延迟 | 相对 SDPA |",
              f"|:---|---:|---:|",
              f"| 朴素全矩阵 | {t_naive * 1e3:.0f} ms | {t_naive / t_sdpa:.1f}× |",
              f"| 分块教学版 | {t_blk * 1e3:.0f} ms | {t_blk / t_sdpa:.1f}× |",
              f"| torch SDPA（融合内核） | {t_sdpa * 1e3:.0f} ms | 1.0× |",
              "",
              "- 教学版与 SDPA 的差距就是「融合内核」的价值：SDPA 把分块循环"
              "压进一个 Metal/CUDA kernel，省掉中间块的显存往返与调度开销。",
              "- 本篇目标是把「为什么省内存、为什么数值等价」写成看得见的代码；"
              "生产速度属于融合内核（llama.cpp/MLX/SDPA 已内置）。"]
        del qm, km, vm, ref_m, blk_m

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- online softmax 的恒等性：softmax 按行归一化，行可任意分块增量累算，"
          "运行最大值重标定保证中途不溢出、结果与全矩阵版本数值等价。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[flash_attn_lab] 报告已写入 {args.out}")
    print(f"[flash_attn_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
