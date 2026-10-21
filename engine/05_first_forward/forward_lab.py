"""实验 05 主程序：手写模型 vs HF transformers 的端到端对齐。

验收（docs/llm_engine_dev.md 项目 5）：
  ① CLI 吐出通顺中文（由 first_forward.sh 单独运行 generate_cli 验证）
  ② 同 prompt 下 logits max_abs_diff < 1e-3（bf16），greedy 前 100 token 完全一致

对照方法：两侧同一分词器（本引擎的 QwenTokenizer——排除分词差异）、
同一 chat 模板输入（enable_thinking=False）、HF 侧显式 attn_implementation="eager"
（与手写实现同算式，实验 04 的结论）。

用法：python forward_lab.py <模型目录> --out <报告.md> [--device mps] [--tokens 100]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from minivll.model import generate, load_model
from minivll.tokenizer import QwenTokenizer

PROMPT = "你好，用一句话介绍你自己。"
MAX_NEW = 100
DIFF_TOL = 1e-3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tokens", type=int, default=MAX_NEW)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    ok_all = True
    L = ["# engine 05 · 完整前向对照报告（手写 Qwen3ForCausalLM vs HF，bf16）\n",
         f"- 设备 {device} · dtype bfloat16 · prompt「{PROMPT}」· 贪心解码",
         "- HF 侧：attn_implementation=eager（与手写同算式，实验 04 结论）；"
         "两侧共用 minivll 的 QwenTokenizer（排除分词差异）\n"]

    tok = QwenTokenizer(args.model_dir)
    # 与 generate() 同款：必须带 add_generation_prompt——少了 assistant 头，
    # 模型的首个 argmax 是 <|im_start|>（自己开新一轮），两侧对照就比错了对象
    chat = QwenTokenizer.build_chat_text([{"role": "user", "content": PROMPT}],
                                         add_generation_prompt=True,
                                         enable_thinking=False)
    ids = tok.encode(chat)

    t0 = time.perf_counter()
    ours, cfg = load_model(args.model_dir, dtype=torch.bfloat16, device=device)
    load_s = time.perf_counter() - t0

    from transformers import Qwen3ForCausalLM
    hf = Qwen3ForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16,
                                          attn_implementation="eager").to(device).eval()

    # ---------- 验收 ②a：logits 逐位差 ----------
    input_t = torch.tensor([ids], device=device)
    with torch.no_grad():
        hf_logits = hf(input_t).logits[0]              # [seq, vocab]
    ours_logits, _ = ours.forward(ids)
    ours_logits = ours_logits[0]                       # [1, seq, vocab] → [seq, vocab]
    diff = (ours_logits - hf_logits).abs().max().item()
    ok_logit = diff < DIFF_TOL
    ok_all &= ok_logit
    last_same = int(ours_logits[-1].argmax()) == int(hf_logits[-1].argmax())
    ok_all &= last_same
    L += ["## 验收 ②a：logits 对照（bf16）", "",
          f"- 全序列 {len(ids)} 个位置 × 词表 {cfg['vocab_size']:,}："
          f"max_abs_diff = {diff:.3e}（阈值 {DIFF_TOL}），{'✅' if ok_logit else '❌'}",
          f"- 末位置 argmax：{'✅ 两侧同 token（' + str(int(ours_logits[-1].argmax())) + '）' if last_same else '❌ 不一致'}",
          f"- 模型加载：手写 {load_s:.1f}s（fp32/bf16 权重从 safetensors 直读）\n"]

    # ---------- 验收 ②b：greedy 100 token 一致 ----------
    t0 = time.perf_counter()
    ours_ids = generate(ours, tok, messages=[{"role": "user", "content": PROMPT}],
                        max_new_tokens=args.tokens, enable_thinking=False)
    ours_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ours_100 = generate(ours, tok, messages=[{"role": "user", "content": PROMPT}],
                        max_new_tokens=100, enable_thinking=False, min_new_tokens=100)
    ours_100_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    with torch.no_grad():
        from transformers.cache_utils import DynamicCache
        cache = DynamicCache()
        inp = input_t
        lg_h = hf(inp, past_key_values=cache).logits
        hf_100: list[int] = []
        row = lg_h[0, -1]
        for step in range(100):
            if len(hf_100) < 100:                    # 与手写侧同款禁用逻辑
                row = row.clone()
                for s in (151645, 151643):
                    row[s] = -torch.inf
            nxt = int(row.argmax())
            hf_100.append(nxt)
            inp = torch.tensor([[nxt]], device=device)
            lg_h = hf(inp, past_key_values=cache,
                      cache_position=torch.tensor([len(ids) + step])).logits
            row = lg_h[0, -1]
    hf_s = time.perf_counter() - t0
    hf_new = hf_100

    # 停止约定：ours 在 eos 前停（不含）；HF 把 eos 收进序列后补 pad。
    # parity 用「双侧 min_new_tokens=100」的强制段（无 eos，天然同长）；
    # 自然停止段只用于展示真实回答。
    stops = {151645, 151643}

    def clean(seq: list[int]) -> list[int]:
        for i, t in enumerate(seq):
            if t in stops:
                return seq[:i]
        return seq

    n = min(len(ours_100), len(hf_new))
    prefix_ok = ours_100[:n] == hf_new[:n]
    same_len = len(ours_100) == len(hf_new)
    ok_greedy = prefix_ok and same_len and n == 100
    ok_all &= ok_greedy
    L += ["## 验收 ②b：greedy 生成 token 序列一致（双侧同款贪心循环，禁 eos 强制 100 token）", "",
          "- 说明：不用 HF 的 generate()（其处理器链含采样参数与停止时机差异，"
          "属「生成策略」而非「模型前向」）；两侧用同一套贪心循环机制对照",
          f"- 自然停止：手写 {len(ours_ids)} token（{ours_s:.1f}s）——"
          f"回答「{tok.decode(ours_ids)}」",
          f"- 强制 100：手写 {ours_100_s:.1f}s（{100 / ours_100_s:.1f} tok/s）vs "
          f"HF eager {hf_s:.1f}s（{100 / hf_s:.1f} tok/s）",
          f"- 前 100 个 token：{'✅ 逐位一致' if prefix_ok else '❌ 有分歧'}；"
          f"长度一致：{'✅' if same_len else '❌'}",
          f"- 第 100 token 截断的文本尾部：「…{tok.decode(ours_100[-20:])}」\n"]

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- 注意：HF 侧若改回 SDPA 内核，逐位一致将不成立（实验 04 Q1）；"
          "本对照的「同算式」前提是 eager。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[forward_lab] 报告已写入 {args.out}")
    print(f"[forward_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
