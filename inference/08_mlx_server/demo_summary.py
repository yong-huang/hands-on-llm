#!/usr/bin/env python
"""demo_summary.py — 拼装《双框架服务对比卡》。

用法：python demo_summary.py <tmp目录> <configs/serving.yaml> <输出md>
tmp 里应已有：mlx_cache.txt / llama_cache.txt / concurrency_result.json（两份，后者在临时目录）。
"""
import json
import glob
import os
import re
import sys
from datetime import datetime


def parse_cache(path):
    """从 cache 实验输出提取每问 TTFT(ms)。"""
    ttfts = []
    if not os.path.exists(path):
        return ttfts
    for line in open(path, encoding="utf-8"):
        m = re.search(r"TTFT=\s*(\d+)ms", line)
        if m:
            ttfts.append(int(m.group(1)))
    return ttfts


def main() -> None:
    tmp, cfg_path, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = {}
    for tag in ("mlx", "llama"):
        rows[tag] = {"cache": parse_cache(os.path.join(tmp, f"{tag}_cache.txt")), "conc": None}
    for p in glob.glob(os.path.join(tmp, "**", "concurrency_result_*.json"), recursive=True):
        d = json.load(open(p))
        if d.get("tag") in rows:
            rows[d["tag"]]["conc"] = d

    lines = [
        f"# 双框架服务对比卡（生成于 {datetime.now():%F %T}）",
        "",
        "- 同一套实验（同前缀 cache 四连问 + 4 路并发连发）分别打两个 OpenAI 兼容服务",
        "- MLX=社区 4bit，llama.cpp=Q4_K_M；速度绝对值受运行时影响，重点看相对行为",
        "",
        "## 指标对照",
        "",
        "| 指标 | MLX server | llama-server |",
        "|---|---|---|",
    ]

    def fmt_cache(tag):
        t = rows[tag]["cache"]
        if not t:
            return "—"
        return " → ".join(f"{x}" for x in t) + " ms"

    def fmt_conc(tag):
        d = rows[tag]["conc"]
        if not d:
            return "—"
        ttfts = ", ".join(f"{x:.0f}" if x else "超时" for x in d["ttfts_ms"])
        return f"墙钟 {d['wall_s']:.1f}s（TTFT: {ttfts} ms）"

    lines.append(f"| cache 命中（Q1→Q4 TTFT） | {fmt_cache('mlx')} | {fmt_cache('llama')} |")
    lines.append(f"| 4 路并发 | {fmt_conc('mlx')} | {fmt_conc('llama')} |")
    lines += [
        "",
        "## 选型结论",
        "- **日常自用（Python 生态、脚本内嵌）**：mlx_lm 一行加载即可；mlx_lm.server 适合快速给本地工具挂个端点",
        "- **给 Agent / 多客户端**：llama-server——slot 级 prompt cache、-np 并发、--cache-reuse 都是现成的",
        "- cache 实验收看 TTFT 是否从 Q1 的全价断崖下降：llama-server 命中显著；",
        "  mlx_lm.server 的行为以本卡实测为准（它是面向单用户的简单服务器）",
        "- 并发实验收看墙钟与各请求 TTFT：排队会推高后发请求的 TTFT，这就是实验 10 要量化的「并发甜点」",
    ]
    open(out_md, "w").write("\n".join(lines))
    print(f"对比卡已写入 {out_md}")


if __name__ == "__main__":
    main()
