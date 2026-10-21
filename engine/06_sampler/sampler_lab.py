"""实验 06 主程序：采样器全家桶的单元断言与端到端复现性。

验收（docs/llm_engine_dev.md 项目 6）：
  ① 固定种子同参数连跑 3 遍 token 序列完全一致
  ② 构造已知分布的单测验证 min-p 只保留 prob ≥ min_p×top1 的 token
  ③ top_p→0 退化为 greedy

附加单测：top-p 的「凑够即停」集合、repetition penalty 双向公式、
贪心路径等价性（Sampler 全关闭 == argmax）、端到端采样生成（真模型）。

用法：python sampler_lab.py <模型目录> --out <报告.md> [--device mps]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from minivll.model import generate, load_model
from minivll.sampler import (Sampler, min_p_logits, repetition_penalty_logits,
                             top_k_logits, top_p_logits)
from minivll.tokenizer import QwenTokenizer

PROMPT = "写一句关于秋天的话。"


def known_logits() -> torch.Tensor:
    """构造 probs ≈ [0.5, 0.3, 0.15, 0.05, 其余~0] 的已知分布（fp32 精确）。"""
    base = torch.full((20,), -50.0)
    base[3], base[7], base[11], base[15] = 0.0, -0.511, -1.197, -2.303
    return base


def check(name: str, ok: bool, detail: str, L: list, state: dict) -> None:
    state["ok"] &= ok
    L.append(f"- {'✅' if ok else '❌'} {name}：{detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    state = {"ok": True}
    L = ["# engine 06 · 采样器全家桶报告（处理器链 + 可复现采样）\n",
         f"- 设备 {device} · 链顺序：penalty → temperature → top-k → top-p → min-p\n"]

    # ---------- 验收 ②：min-p 已知分布单测 ----------
    lg = known_logits()
    probs = torch.softmax(lg, dim=-1)
    kept = min_p_logits(lg.clone(), 0.3)
    kept_ids = set((kept > -1e9).nonzero().flatten().tolist())
    expect = {i for i in range(20) if probs[i] >= 0.3 * probs.max() - 1e-6}
    check("min-p 单测", kept_ids == expect,
          f"min_p=0.3 → 保留 {sorted(kept_ids)}（阈值 {0.3 * probs.max():.3f}），"
          f"期望 {sorted(expect)}", L, state)

    # top-p「凑够即停」：p=0.65 → 累积 [0.5, 0.8, 0.95, 1.0] → 保留前 2 名
    keptp = top_p_logits(lg.clone(), 0.65)
    keptp_ids = set((keptp > -1e9).nonzero().flatten().tolist())
    check("top-p 凑够即停", keptp_ids == {3, 7},
          f"p=0.65 → 保留 {sorted(keptp_ids)}（0.5+0.3=0.8 ≥ 0.65，第 3 名进不来）",
          L, state)

    # repetition penalty 双向公式（正分与负分各测一个，选非零 logit 的 token）
    lg2 = known_logits()
    lg2[3] = 2.0                                     # 正分样本
    seen, penal = {3, 7}, 1.8
    outp = repetition_penalty_logits(lg2.clone(), seen, penal)
    v_pos, v_neg = outp[3].item(), outp[7].item()
    exp_pos, exp_neg = 2.0 / penal, -0.511 * penal
    check("penalty 双向公式", abs(v_pos - exp_pos) < 1e-6 and abs(v_neg - exp_neg) < 1e-6,
          f"正分 2.000 → {v_pos:.3f}（/{penal}），负分 -0.511 → {v_neg:.3f}（×{penal}）",
          L, state)

    # top-k=1 / top-p→0 都退化为贪心
    greedy = int(lg.argmax())
    k1 = int(top_k_logits(lg.clone(), 1).argmax())
    p0 = int(top_p_logits(lg.clone(), 1e-9).argmax())
    check("top-k=1 / top-p→0 退化贪心", k1 == greedy and p0 == greedy,
          f"argmax={greedy}，top_k=1 → {k1}，top_p=1e-9 → {p0}", L, state)

    # Sampler 全关闭 == argmax（贪心路径等价性）
    s_off = Sampler(seed=0, device="cpu")
    check("全关闭等价 argmax", s_off.step(lg.clone()) == greedy,
          f"Sampler() 无参数 step → {s_off.step(lg.clone())}", L, state)
    L.append("")

    # ---------- 验收 ①：固定种子 3 遍复现（合成分布 + 端到端真模型） ----------
    # 复现语义 = 「同种子 + 全新随机流状态」：每遍新建 Sampler，而不是复用
    # 同一个（复用会让随机流状态递进，序列本就该不同）
    runs = []
    for _ in range(3):
        s = Sampler(temperature=0.8, top_p=0.9, seed=42, device="cpu")
        runs.append(tuple(s.step(lg.clone()) for _ in range(20)))
    check("复现①a 合成分布 3 遍", runs[0] == runs[1] == runs[2],
          f"seed=42 三连逐 token 一致（前 8: {list(runs[0][:8])}）", L, state)

    tok = QwenTokenizer(args.model_dir)
    ours, _ = load_model(args.model_dir, dtype=torch.bfloat16, device=device)
    seqs = []
    t0 = time.perf_counter()
    for _ in range(3):
        s = Sampler(temperature=0.7, top_p=0.9, seed=7, device=device)
        seqs.append(generate(ours, tok, prompt=PROMPT, max_new_tokens=40, sampler=s))
    gen_s = time.perf_counter() - t0
    e2e_ok = seqs[0] == seqs[1] == seqs[2]
    check("复现①b 端到端 3 遍", e2e_ok,
          f"temp=0.7 top_p=0.9 seed=7 → 三连 {len(seqs[0])} token 逐位一致"
          f"（{gen_s / 3:.1f}s/遍）；文本「{tok.decode(seqs[0])[:60]}…」", L, state)

    # 采样 vs 贪心确实不同（链在起作用，不是摆设）
    greedy_ids = generate(ours, tok, prompt=PROMPT, max_new_tokens=40)
    s2 = Sampler(temperature=0.7, top_p=0.9, seed=123, device=device)
    sampled_ids = generate(ours, tok, prompt=PROMPT, max_new_tokens=40, sampler=s2)
    check("采样 ≠ 贪心", sampled_ids != greedy_ids,
          f"temp=0.7 序列与贪心不同（首个分歧位置 "
          f"{next((i for i, (a, b) in enumerate(zip(sampled_ids, greedy_ids)) if a != b), '长度')}）",
          L, state)

    verdict = "✅ 全部断言通过" if state["ok"] else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- 复现口径：同设备 + 同种子 + 同参数。跨设备（MPS vs CPU）的多项式抽样"
          "不保证同序列——那是不同随机流，不是不确定性。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[sampler_lab] 报告已写入 {args.out}")
    print(f"[sampler_lab] {verdict}")
    return 0 if state["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
