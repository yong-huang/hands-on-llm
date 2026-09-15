#!/usr/bin/env python
"""demo_archive.py — 汇编《微调实验档案》：数据集→训练→评估→超参→导出→服务。

用法：python demo_archive.py <仓库根> <输出md>
"""
import glob
import json
import os
import re
import sys
from datetime import datetime

import yaml


def table_of(path, max_rows=10):
    if not os.path.exists(path):
        return f"> 缺失：{path}"
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    table, in_table = [], False
    for line in lines:
        if line.startswith("|"):
            in_table = True
            table.append(line)
        elif in_table:
            break
    return "\n".join(table[:max_rows + 2])


def main() -> None:
    root, out_md = sys.argv[1], sys.argv[2]
    cfg = yaml.safe_load(open(os.path.join(root, "finetune/08_capstone/configs/capstone_ft.yaml")))

    # 数据集构成
    ds_dir = os.path.join(root, "finetune/02_dataset/data")
    ds = {n: sum(1 for _ in open(os.path.join(ds_dir, f"{n}.jsonl")))
          for n in ("train", "valid", "test") if os.path.exists(os.path.join(ds_dir, f"{n}.jsonl"))}

    lines = [
        f"# 微调实验档案（生成于 {datetime.now():%F %T}）",
        "",
        "## 故事线",
        "",
        "1. **管线验证**（01）：LoRA 参数手算零误差 + 100 步 smoke，训练门槛清零；",
        "2. **食粮**（02）：120 条人工撰写 Godot 问答，三道质检后 90/20/10 切分；",
        "3. **首训**（03）：600 步 QLoRA，train loss 0.02——小数据记忆化的典型曲线；",
        "4. **判决**（04）：领域改善率仅 5/10、通用回退 1 例——过拟合在评估端现形；",
        "5. **定位与整改**（05）：网格定位 lr 影响大于 r，混入 40 条通用数据重训，",
        "   复测领域改善率 7/10、遗忘清零——闭环完成；",
        "6. **出品**（06-08）：fuse → GGUF → Q4_K_M → Ollama/llama-server 双形态上线。",
        "",
        "## 关键数据表",
        "",
        f"### 数据集构成（finetune/02）",
        "",
        f"train {ds.get('train', 0)} / valid {ds.get('valid', 0)} / test {ds.get('test', 0)} 条"
        f"（Godot 问答，三段式 chat 格式）",
        "",
    ]
    for card in cfg["archive"]["cards"]:
        if card["kind"] != "md":
            continue
        path = os.path.join(root, card["path"])
        lines += [f"### {card['name']}（`{card['path']}`）", "", table_of(path), ""]

    lines += [
        "## 服务运行参数（实验 08 压测时）",
        "",
        f"- llama-server + my-model-Q4_K_M（:8902，ctx {cfg['service']['ctx']}）",
        f"- SYSTEM 人设固化：{cfg['service']['system']}",
        "",
        "## 下次微调要改什么（复盘清单）",
        "",
        "1. **数据先行**：首版就把 20%~50% 通用指令混进训练集，省一整轮整改重训；",
        "2. **lr 默认取 5e-5**：网格实测 5e-5 组 Val loss 全面优于 1e-4（小数据集）；",
        "3. **评估题必须另写**：训练原题测出的提升是记忆；泛化题才算数；",
        "4. **警惕 train/val 差距**：train 0.02 vs val 3.98 就是过拟合警告，"
        "当时就该减半 iters；",
        "5. **checkpoint 分段存**：每 200 步一份，过拟合拐点可直接回退到最优存档；",
        "6. **两个 deployment 形态各有用途**：Ollama 给人用（一键+人设固化），",
        "   llama-server 给程序用（OpenAI 兼容+可压测）。",
    ]
    open(out_md, "w").write("\n".join(lines))
    print(f"微调实验档案已写入 {out_md}")


if __name__ == "__main__":
    main()
