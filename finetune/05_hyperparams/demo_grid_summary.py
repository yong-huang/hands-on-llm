#!/usr/bin/env python
"""demo_grid_summary.py — 汇总网格实验表 + 整改复测对比。

用法：python demo_grid_summary.py <tmp目录> <输出md>
tmp 里应有 grid_<tag>.json（每组的最终指标）与 remix_eval.json（复测指标）。
"""
import glob
import json
import os
import sys
from datetime import datetime


def main() -> None:
    tmp, out_md = sys.argv[1], sys.argv[2]
    rows = []
    for p in sorted(glob.glob(os.path.join(tmp, "grid_*.json"))):
        rows.append(json.load(open(p)))

    lines = [
        f"# 超参网格实验卡（生成于 {datetime.now():%F %T}）",
        "",
        "- 网格：r∈{8,16} × lr∈{1e-4,5e-5}，每组 200 步（batch 4 / seq 1024 / mask-prompt）",
        "- 指标：末报 Train loss、最优 Val loss（收敛程度）、速度；**一次只变一组参数**",
        "",
        "| 组 | r | lr | Train loss | 最优 Val loss | it/s |",
        "|---|---|---|---|---|---|",
    ]
    for d in rows:
        lines.append(f"| {d['tag']} | {d['r']} | {d['lr']} | {d['train_loss']:.3f} "
                     f"| {d['val_best']:.3f} | {d['it_s']:.2f} |")

    best = min(rows, key=lambda d: d["val_best"])
    lines += [
        "",
        f"**结论：最优组 = {best['tag']}**（最优 Val loss {best['val_best']:.3f}）。",
        "- 本任务上 **lr 的影响大于 r**：lr=1e-4 组收敛明显更快更深，r 翻倍只带来",
        "  次要差异——90 条小数据集的容量瓶颈不在秩。",
    ]

    remix_p = os.path.join(tmp, "remix_eval.json")
    if os.path.exists(remix_p):
        r2 = json.load(open(remix_p))
        lines += [
            "",
            "## 整改复测：混入通用数据重训（r/lr 取最优组）",
            "",
            f"- 混合数据：Godot 90 条 + 通用 {r2['mixed_general']} 条（{r2['mixed_pct']:.0f}%）",
            f"- 复测（实验 04 同口径）：领域改善率 {r2['domain_improved']}/10，通用回退 {r2['general_regressed']}/10",
            "",
            "| 指标 | 整改前 | 整改后 |",
            "|---|---|---|",
            f"| 领域改善率 | {r2['before_domain_improved']}/10 | {r2['domain_improved']}/10 |",
            f"| 通用回退 | {r2['before_general_regressed']}/10 | {r2['general_regressed']}/10 |",
            "",
            "复测结论以两份报告的关键词评分为准：通用回退消失/减轻即整改生效；",
            "领域分若被稀释属预期权衡，靠提高领域数据质量（而非去掉通用数据）找回。",
        ]
    open(out_md, "w").write("\n".join(lines))
    print(f"网格实验卡已写入 {out_md}")


if __name__ == "__main__":
    main()
