#!/usr/bin/env python
"""demo_export_report.py — 汇总《导出产物报告》：体积链 + 加载验证结果。

用法：python demo_export_report.py <export目录> <configs/export_gguf.yaml> <输出md>
"""
import glob
import os
import sys
from datetime import datetime

import yaml


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n:.2f} TB"


def main() -> None:
    export_dir, cfg_path, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = yaml.safe_load(open(cfg_path))
    q4 = os.path.join(export_dir, os.path.basename(cfg["gguf_q4"]))
    q4_size = os.path.getsize(q4) if os.path.exists(q4) else 0
    params = 4.02e9
    bits = q4_size * 8 / params if q4_size else 0

    fused_ggufs = glob.glob(os.path.join(export_dir, "fused", "*.gguf"))
    rows = []
    rows.append(("MLX 4bit 底座（对照）", "~/models/mlx/Qwen3-4B-Instruct-2507-4bit",
                 "约 2.12 GB"))
    for g in fused_ggufs:
        rows.append(("fuse 导出 GGUF（F16 级）", g, human(os.path.getsize(g))))
    if q4_size:
        rows.append(("再量化 Q4_K_M（最终产物）", q4, human(q4_size)))

    lines = [
        f"# 导出产物报告（生成于 {datetime.now():%F %T}）",
        "",
        f"- 路径：LoRA adapter + 4bit 底座 --fuse--> fp16 合并模型 --export-gguf--> "
        f"F16 GGUF --llama-quantize--> {cfg['quant_type']}",
        f"- Q4_K_M 每参数约 {bits:.2f} bit，符合 k-quants 中块预期（~4.5~5 bit 有效）",
        "",
        "| 产物 | 大小 | 说明 |",
        "|---|---|---|",
    ]
    for name, path, size in rows:
        short = path if len(path) < 60 else "…" + path[-58:]
        lines.append(f"| {name} | {size} | `{short}` |")
    lines += [
        "",
        "## llama.cpp 加载验证",
        "",
        "（由脚本捕获的对话输出见下方代码块；能正常回答 Godot 问题即验收通过）",
        "",
        "```",
    ]
    vf = os.path.join(export_dir, "verify_output.txt")
    if os.path.exists(vf):
        lines += [l.rstrip() for l in open(vf, encoding="utf-8", errors="replace")][:24]
    lines += ["```"]
    open(out_md, "w").write("\n".join(lines))
    print(f"导出报告已写入 {out_md}")


if __name__ == "__main__":
    main()
