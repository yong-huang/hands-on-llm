#!/usr/bin/env python
"""demo_eval.py — 微调前后对比评测：领域 10 题 + 通用 10 题 + 遗忘检查。

用法：python demo_eval.py <底座目录> <adapter路径> <configs/eval_sets.yaml> <输出md>
评分：关键词命中率（自动最低标准）；人工盲评表随报告输出，用于补充主观质量。
"""
import os
import sys
from datetime import datetime

import mlx.core as mx
import yaml
from mlx_lm import load
from mlx_lm.generate import generate
from mlx_lm.sample_utils import make_sampler


def keyword_score(answer: str, keywords: list) -> float:
    hits = sum(1 for k in keywords if k.lower() in answer.lower())
    return hits / len(keywords)


def answer_of(model, tok, system: str, question: str, max_tokens: int) -> str:
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": question}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
    out = generate(model, tok, prompt=ids, max_tokens=max_tokens,
                   sampler=make_sampler(temp=0))
    return str(getattr(out, "text", out)).strip()


def main() -> None:
    model_dir = os.path.expanduser(sys.argv[1])
    adapter = os.path.expanduser(sys.argv[2])
    cfg = yaml.safe_load(open(sys.argv[3]))
    out_md = sys.argv[4]
    mt = int(cfg["scoring"]["max_tokens"])
    system = "你是 Godot 游戏开发助手。"   # 与训练 system 一致

    print("[0] 加载基座模型与微调后模型（挂 adapter）...")
    base_model, tok = load(model_dir)
    tuned_model, _ = load(model_dir, adapter_path=adapter)

    report_rows, blind_rows = [], []
    stats = {"domain": {"win": 0, "tie": 0, "lose": 0},
             "general": {"win": 0, "tie": 0, "lose": 0}}
    for kind in ("domain_eval", "general_eval"):
        print(f"\n=== {kind} ===")
        for i, item in enumerate(cfg[kind], 1):
            a_base = answer_of(base_model, tok, system, item["q"], mt)
            a_tuned = answer_of(tuned_model, tok, system, item["q"], mt)
            sb = keyword_score(a_base, item["keywords"])
            st = keyword_score(a_tuned, item["keywords"])
            delta = st - sb
            if kind == "domain_eval":
                verdict = "提升" if delta > 0 else ("持平" if delta == 0 else "回退")
            else:
                verdict = "保持" if delta >= 0 else "回退"
            stats["domain" if kind == "domain_eval" else "general"]["win" if delta > 0 else ("lose" if delta < 0 else "tie")] += 0
            stats["domain" if kind == "domain_eval" else "general"][{"提升": "win", "持平": "tie", "回退": "lose", "保持": "tie"}[verdict]] += 1
            report_rows.append((kind, i, item["q"], sb, st, verdict, a_base, a_tuned))
            blind_rows.append((kind, i, item["q"], a_base, a_tuned))
            print(f"  [{i:>2}] base {sb:.2f} → tuned {st:.2f}  {verdict}")

    d = stats["domain"]
    g = stats["general"]
    forget_n = g["lose"]
    forget_verdict = "未检出 ✓" if forget_n == 0 else f"检出 {forget_n} 例，需整改"
    md = [
        f"# 微调评估报告（生成于 {datetime.now():%F %T}）",
        "",
        f"- 底座：Qwen3-4B QLoRA 适配器（r=8，Godot 问答 90 条训练）；temp=0，max_tokens {mt}",
        "- 评分：关键词命中率（自动），人工盲评表见文末",
        "",
        "## 总评",
        "",
        f"- **领域题**（10 题）：提升 {d['win']} / 持平 {d['tie']} / 回退 {d['lose']}"
        f" —— 领域改善率 {d['win'] + d['tie']}/10",
        f"- **通用题**（10 题）：保持 {g['win'] + g['tie']} / 回退 {forget_n}"
        f" —— 灾难性遗忘{forget_verdict}",
        "",
        "## 明细（关键词分：命中数/关键词总数）",
        "",
        "| # | 类型 | 问题 | 基座分 | 微调分 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for kind, i, q, sb, st, verdict, _, _ in report_rows:
        tag = "领域" if kind == "domain_eval" else "通用"
        md.append(f"| {i} | {tag} | {q[:28]} | {sb:.2f} | {st:.2f} | {verdict} |")

    md += ["", "## 答案节选（前 3 题，人工复核用）", ""]
    for kind, i, q, ab, at in blind_rows[:3]:
        md += [f"### [{kind} #{i}] {q}", "", f"- **基座**：{ab[:160]}", f"- **微调**：{at[:160]}", ""]

    md += [
        "## 人工盲评打分表（模板：每题 1-5 分，两列答案打乱后盲打）",
        "",
        "| # | 问题 | 答案 A 分 | 答案 B 分 | 备注 |",
        "|---|---|---|---|---|",
    ]
    for kind, i, q, _, _ in blind_rows:
        md.append(f"| {i} | {q[:30]} |  |  |  |")
    md += [
        "",
        "## 遗忘整改预案（若回退明显）",
        "",
        "1. 训练集中混入 20%~50% 通用指令数据（如 smoltalk 子集）重训；",
        "2. 降低学习率或减少 epoch，让 LoRA 更新幅度变小；",
        "3. 只在领域相关层挂 LoRA（--num-layers 收窄），减少对通用能力的扰动；",
        "4. 重训后重跑本实验（自动比对 + 盲评）复测。",
    ]
    open(out_md, "w").write("\n".join(md))
    print(f"\n评估报告已写入 {out_md}")


if __name__ == "__main__":
    main()
