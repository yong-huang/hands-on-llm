#!/usr/bin/env python
"""demo_collect.py — 把全系列 results/ 的实测卡收进《选型笔记》附录。

用法：python demo_collect.py <configs/frameworks.yaml> <仓库根> <输出md>
每张卡截取表头与前几行数据：档案不是全文拷贝，出处指向原卡。
"""
import os
import re
import sys
from datetime import datetime

import yaml


def card_excerpt(path: str, max_rows: int = 8) -> str:
    """取 markdown 表格部分（表头 + 数据行前几行）。"""
    if not os.path.exists(path):
        return f"> 缺失：{path}（先跑对应实验）"
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    table, in_table = [], False
    for line in lines:
        if line.startswith("|"):
            in_table = True
            table.append(line)
        elif in_table:
            break
    return "\n".join(table[: max_rows + 2])


def main() -> None:
    cfg_path, root, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = yaml.safe_load(open(cfg_path))

    lines = [
        f"# 推理实验档案 · 数据附录（收集于 {datetime.now():%F %T}）",
        "",
        "全部结论可在 results/ 原卡复核；本附录只保留表格主体。",
        "",
    ]
    for card in cfg["collect"]["cards"]:
        lines += [f"## {card['name']}（`{card['path']}`）", "",
                  card_excerpt(os.path.join(root, card["path"])), ""]

    lines += [
        "## 本机三框架一句话定位（实测口径）",
        "",
    ]
    for fw in cfg["frameworks"]:
        measured = isinstance(fw.get("本机实测"), dict)
        if measured:
            lines.append(f"- **{fw['name']}**（{fw['路线']}）：{fw['适合']}。"
                         f"decode {fw['本机实测'].get('decode', '—')}。")
        else:
            lines.append(f"- **{fw['name']}**（{fw['路线']}）：{fw.get('适合', '见要点')}。{fw['要点']}")
    open(out_md, "w").write("\n".join(lines))
    print(f"档案附录已写入 {out_md}")


if __name__ == "__main__":
    main()
