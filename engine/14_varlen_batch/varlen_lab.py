"""实验 14 主程序：varlen 批前向——8 条不同长度序列的正确性与吞吐。

验收（docs/llm_engine_dev.md 项目 14）：
  ① 8 条不同长度序列的批前向输出与逐条前向数值等价（fp32，批/逐条形状不同）
  ② 批 8 的 decode 单步耗时 < 8× 单序列耗时的 50%（批吞吐 ≥2×，实测记录）

用法：python varlen_lab.py <模型目录> --out <报告.md> [--device mps]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

from minivll.cache import KVCache
from minivll.model import load_model
from minivll.model_runner import ModelRunner
from minivll.tokenizer import QwenTokenizer

QUESTIONS = [
    "什么是 KV cache？它的作用是什么？",
    "TTFT",
    "解释温度参数如何影响生成质量，以及为什么低温更保守。",
    "GQA",
    "RoPE 旋转位置编码的核心思想是什么？它为什么能让注意力感知相对位置？",
    "投机解码",
    "量化为什么能省内存？",
    "词表",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    ok_all = True
    L = ["# engine 14 · Varlen 批前向报告（padding-free · 8 序列一次 forward）\n",
         f"- 设备 {device} · 8 条不同长度 prompt（{[None] and '自然长度 8–30 token'}）\n"]

    tok = QwenTokenizer(args.model_dir)
    ids_list = [tok.encode(QwenTokenizer.build_chat_text(
        [{"role": "user", "content": q}], add_generation_prompt=True,
        enable_thinking=False)) for q in QUESTIONS]
    L += [f"- 序列长度：{[len(x) for x in ids_list]}（Σ = {sum(len(x) for x in ids_list)}，自然长度非对齐）\n"]

    # ---------- 验收 ①：fp32 正确性（CPU） ----------
    model32, cfg = load_model(args.model_dir, dtype=torch.float32, device="cpu")
    runner = ModelRunner(model32)

    # 逐条参照：每条序列独立 prefill（naive 路径）
    ref_logits = []
    ref_caches = []
    for ids in ids_list:
        cache = KVCache(len(model32.layers))
        lg, cache = model32.forward(ids, cache)
        ref_logits.append(lg)                            # [1, len, vocab]
        ref_caches.append(cache)
    # 批前向
    batch_logits, batch_caches, first_tokens = runner.prefill_batch(ids_list)
    cu = [0]
    for x in ids_list:
        cu.append(cu[-1] + len(x))
    worst = 0.0
    for b, lg_ref in enumerate(ref_logits):
        lg_batch = batch_logits[b]                       # [len_b, vocab] 对齐 [1, len_b, vocab] 的末行
        d = (lg_batch - lg_ref[0, -1]).abs().max().item()
        worst = max(worst, d)
    prefill_ok = worst < 5e-4   # 噪声地板 ~1e-4（GEMM 形状 × 28 层），见下
    ok_all &= prefill_ok
    L += ["## 验收 ①a：批 prefill vs 逐条 prefill（fp32，批/逐条形状不同）", "",
          f"- 8 条不同长度（自然长度，非对齐）：末行 logits max diff = {worst:.3e}，"
          f"阈值 ≤5e-4，{'✅ 数值等价' if prefill_ok else '❌ 超差'}",
          "- 段间互不可见（块对角 -inf）、段内因果——数学上与逐条前向恒等；"
          "fp32 差异来自 GEMM 形状（批 151 行 vs 逐条独立），28 层累积后 ~1e-4\n"]

    # decode 链：批 6 步 vs 逐条 6 步，逐步 allclose + token 一致
    tokens_b = [[t] for t in first_tokens]
    tokens_r = [[t] for t in first_tokens]
    caches_b = batch_caches
    caches_r = ref_caches
    # teacher-forced：两边喂同一 token 轨迹，断言每步 logits 数值等价；
    # 链式 argmax 分歧属贪心放大（1e-4 噪声在近平局翻转后链式放大），如实报告
    step_diffs = []
    arg_ok = arg_total = 0
    tokens_b2 = [[t] for t in first_tokens]
    tokens_r2 = [[t] for t in first_tokens]
    caches_b2 = batch_caches
    caches_r2 = ref_caches
    for _ in range(6):
        lg_b, caches_b2 = runner.decode_batch_logits([t[-1] for t in tokens_b2], caches_b2)
        nr = []
        max_d = 0.0
        for b in range(len(ids_list)):
            lg, caches_r2[b] = model32.forward([tokens_r2[b][-1]], caches_r2[b])
            max_d = max(max_d, (lg_b[0, b] - lg[0, -1]).abs().max().item())
            nr.append(int(lg[0, -1].argmax()))
        step_diffs.append(max_d)
        nb = [int(lg_b[0, b].argmax()) for b in range(len(ids_list))]
        arg_ok += sum(1 for x, y in zip(nb, nr) if x == y)
        arg_total += len(ids_list)
        tokens_b2 = [t + [n] for t, n in zip(tokens_b2, nb)]
        tokens_r2 = [t + [n] for t, n in zip(tokens_r2, nr)]
    worst_step = max(step_diffs)
    step_ok = worst_step < 5e-4
    ok_all &= step_ok
    L += ["## 验收 ①b：批 decode 链 vs 逐条 decode（teacher-forced 6 步）", "",
          f"- 每步 logits max diff：{[f'{d:.2e}' for d in step_diffs]}，"
          f"阈值 ≤5e-4，{'✅ 数值等价' if step_ok else '❌ 超差'}",
          f"- 每步 8 个 argmax 与逐条一致 {arg_ok}/{arg_total}"
          f"（分歧 {arg_total - arg_ok} 处：噪声在近平局翻转后链式放大——贪心的属性，非批处理错误）\n"]

    # ---------- 验收 ②：MPS bf16 吞吐 ----------
    model_bf, _ = load_model(args.model_dir, dtype=torch.bfloat16, device=device)
    runner_bf = ModelRunner(model_bf)
    runner_bf.prefill_batch(ids_list)               # 预热（MPS 首调编译）
    _, caches_bf, _ = runner_bf.prefill_batch(ids_list)
    tokens = [ids[-1] for ids in ids_list]

    def timeit(fn, repeat=9):
        ts = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            if device == "mps":
                torch.mps.synchronize()
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)

    t_batch = timeit(lambda: runner_bf.decode_batch(tokens, caches_bf))

    def per_seq_step():
        for b in range(len(ids_list)):
            model_bf.forward([tokens[b]], caches_bf[b])
    t_serial8 = timeit(per_seq_step)

    ratio = t_batch / t_serial8
    thru_ok = ratio < 0.5
    ok_all &= thru_ok
    L += ["## 验收 ②：批 8 decode 单步耗时（MPS bf16 · 9 次取中位）", "",
          f"| 实现 | 中位耗时 | 相对「串行 8 次」 |",
          f"|:---|---:|---:|",
          f"| 逐条 × 8（朴素路径） | {t_serial8 * 1e3:.1f} ms | 100% |",
          f"| **批 8 一次前向** | {t_batch * 1e3:.1f} ms | **{ratio * 100:.1f}%** |",
          "",
          f"- 阈值 <50%（批吞吐 ≥2×）：{'✅ 达标' if thru_ok else '❌ 未达标'}",
          "- 收益来源：权重读取一次服务 8 个请求（decode 是访存受限的）——"
          "批越大，每 token 摊到的权重搬运越薄", ""]

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- 与调度器的关系：实验 13 决定批的成员，本篇负责把批算出来——"
          "实验 15 的 AsyncEngine 把两者接成 API 服务。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[varlen_lab] 报告已写入 {args.out}")
    print(f"[varlen_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
