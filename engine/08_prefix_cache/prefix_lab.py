"""实验 08 主程序：Prefix KV 复用——TTFT 收益与命中一致性。

验收（docs/llm_engine_dev.md 项目 8）：
  ① 相同 1K-token system prompt 二次请求 TTFT 降幅 ≥50%
  ② 命中/未命中两条路径的 greedy 输出一致

口径（实验 07 的教训直接沿用）：
- 一致性放 fp32（命中路的余段前向与未命中路的整段前向算子形状不同，
  bf16 会近平局翻转）；TTFT 计时放 bf16 MPS。
- 1K system prompt：中文重复语料喂到 tokenizer ≥1000 token 为止。
- 请求序列：A(SYS+qA) 存储 → B(SYS+qB) 命中 SYS（A 不是 B 的前缀，
  但公共前缀 SYS 收敛后命中）→ 无关 C（miss，验证统计与回退）。

用法：python prefix_lab.py <模型目录> --out <报告.md> [--device mps] [--sys-tokens 1024]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from minivll.model import load_model
from minivll.prefix_cache import PrefixCache, greedy_with_prefix
from minivll.tokenizer import QwenTokenizer

SYS_SEED = ("你是一个严谨的技术助理，回答必须基于事实。" 
            "如果不确定，请明确说明不确定，而不是编造。")


def build_sys_ids(tok: QwenTokenizer, target: int) -> list[int]:
    """构造 ≥target token 的 system prompt（重复语料，确定性）。"""
    text = SYS_SEED
    ids = tok.encode(text)
    while len(ids) < target:
        text += "此外，请在回答前先复述问题的关键约束。" + SYS_SEED
        ids = tok.encode(text)
    return ids[:target] if len(ids) > target else ids


def make_messages(sys_text: str, user: str) -> list[dict]:
    return [{"role": "system", "content": sys_text},
            {"role": "user", "content": user}]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sys-tokens", type=int, default=1024)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    ok_all = True
    L = ["# engine 08 · Prefix KV 复用报告（token 级精确匹配，单槽位）\n",
         f"- 设备 {device} · system prompt ≥{args.sys_tokens} token · 贪心\n"]

    tok = QwenTokenizer(args.model_dir)
    sys_ids = build_sys_ids(tok, args.sys_tokens)
    sys_text = tok.decode(sys_ids)
    QA = "什么是 KV cache？一句话回答。"
    QB = "TTFT 是什么？一句话回答。"
    QC = "推荐一部电影。"
    a_ids = tok.encode(QwenTokenizer.build_chat_text(
        make_messages(sys_text, QA), add_generation_prompt=True, enable_thinking=False))
    b_ids = tok.encode(QwenTokenizer.build_chat_text(
        make_messages(sys_text, QB), add_generation_prompt=True, enable_thinking=False))
    c_ids = tok.encode(QwenTokenizer.build_chat_text(
        make_messages(sys_text, QC), add_generation_prompt=True, enable_thinking=False))
    L += [f"- prompt 长度：SYS={len(sys_ids)}，A={len(a_ids)}，B={len(b_ids)}，C={len(c_ids)}\n"]

    # ---------- 验收 ①：bf16 MPS，TTFT 降幅 ----------
    model_bf, _ = load_model(args.model_dir, dtype=torch.bfloat16, device=device)
    stops = {tok.im_end_id, 151643}
    # 预热：MPS 首调含内核编译（实验 07 教训），不计入任何一档
    warm = tok.encode(QwenTokenizer.build_chat_text(
        [{"role": "user", "content": "你好"}], add_generation_prompt=True,
        enable_thinking=False))
    pc_warm = PrefixCache(model_bf)
    greedy_with_prefix(model_bf, pc_warm, warm, 3, stops)

    pc = PrefixCache(model_bf)
    # 计时做 3 轮取中位数：单次测量在 MPS 上抖动大（实测同一代码 78%↔40%）
    # 每轮新建 PrefixCache，保证 A 恒为冷启动
    import statistics
    a_ts, b_ts, hit_a, comp_a, comp_b = [], [], 0, 0, 0
    for _ in range(3):
        pc = PrefixCache(model_bf)
        _, info_a = greedy_with_prefix(model_bf, pc, a_ids, 5, stops)
        _, info_b = greedy_with_prefix(model_bf, pc, b_ids, 5, stops)
        a_ts.append(info_a["prefill_s"])
        b_ts.append(info_b["prefill_s"])
        hit_a, comp_a, comp_b = info_a["hit"], info_a["computed"], info_b["computed"]
    med_a, med_b = statistics.median(a_ts), statistics.median(b_ts)
    # 场景演示（计时不作断言）：C 同前缀异后缀 / D 真 miss
    out_a1, info_a = greedy_with_prefix(model_bf, pc, a_ids, 60, stops)
    out_b_hit, info_b = greedy_with_prefix(model_bf, pc, b_ids, 60, stops)
    out_c, info_c = greedy_with_prefix(model_bf, pc, c_ids, 60, stops)
    d_ids = tok.encode(QwenTokenizer.build_chat_text(
        [{"role": "user", "content": "你好"}], add_generation_prompt=True,
        enable_thinking=False))
    out_d, info_d = greedy_with_prefix(model_bf, pc, d_ids, 10, stops)
    reduction = 1 - med_b / med_a
    ttft_ok = reduction >= 0.5
    ok_all &= ttft_ok
    L += ["## 验收 ①：TTFT 降幅（bf16 计时，预热后，3 轮取中位数）", "",
          f"| 请求 | 命中 | 前向 token | prefill 耗时 |",
          f"|:---|---:|---:|---:|",
          f"| A（冷，建存储） | {hit_a} | {comp_a} | 中位 {med_a * 1e3:.0f} ms（3 轮）|",
          f"| B（命中 SYS） | {info_b['hit']} | {comp_b} | 中位 {med_b * 1e3:.0f} ms（3 轮）|",
          f"| C（同前缀异后缀） | {info_c['hit']} | {info_c['computed']} | {info_c['prefill_s'] * 1e3:.0f} ms |",
          f"| D（无 system，真 miss） | {info_d['hit']} | {info_d['computed']} | {info_d['prefill_s'] * 1e3:.0f} ms |",
          "",
          f"- B 相对 A 的 prefill 降幅（中位）：**{reduction * 100:.1f}%**（阈值 ≥50%），"
          f"{'✅ 达标' if ttft_ok else '❌ 未达标'}"
          f"（3 轮原始降幅：{[f'{(1 - b / a) * 100:.0f}%' for a, b in zip(a_ts, b_ts)]}）",
          f"- 命中统计（演示轮）：{pc.report()}",
          f"- C 验证「后缀不同、前缀相同时仍命中」；D 验证真 miss 正确回退全量\n"]

    # ---------- 验收 ②：fp32 命中/未命中输出一致 ----------
    model32, _ = load_model(args.model_dir, dtype=torch.float32, device=device)
    pc32 = PrefixCache(model32)
    # 路径 1（命中）：先 A 存储，再走命中路生成 B
    greedy_with_prefix(model32, pc32, a_ids, 60, stops)
    hit_out, info_h32 = greedy_with_prefix(model32, pc32, b_ids, 60, stops)
    # 路径 2（未命中）：全新 PrefixCache 直接生成 B
    pc_fresh = PrefixCache(model32)
    miss_out, info_m32 = greedy_with_prefix(model32, pc_fresh, b_ids, 60, stops)
    same = hit_out == miss_out
    ok_all &= same
    L += ["## 验收 ②：命中/未命中 greedy 输出一致（fp32）", "",
          f"- B 经命中路（复用 {info_h32['hit']} token）vs 未命中路（全量）："
          f"{len(hit_out)} vs {len(miss_out)} token，"
          f"{'✅ 逐位一致' if same else '❌ 有分歧'}",
          f"- B 的回答：「{tok.decode(hit_out)}」\n"]

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- 复用正确的根因是因果性：token i 的 K/V 只依赖 ≤i，公共前缀的 KV "
          "与「它当时是否顺带算过后文」无关。命中路的余段前向与整段前向形状"
          "不同，所以一致性仍在 fp32 断言（实验 07 同款口径）。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[prefix_lab] 报告已写入 {args.out}")
    print(f"[prefix_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
