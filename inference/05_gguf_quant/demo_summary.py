#!/usr/bin/env python
"""demo_summary.py — 把四关原始输出拼成《GGUF 量化三角卡》。

用法：python demo_summary.py <tmp目录> <configs/gguf_quants.yaml> <输出md>
tmp 里应已有：sizes.txt / bench_Q*.txt / ppl.txt / answers.txt（bash 侧采集）。
"""
import glob
import os
import re
import sys
from datetime import datetime

import yaml


def parse_bench(path: str):
    """llama-bench 输出：pp512 与 tg128 各占一行，按 test 列分别取末列数值。"""
    pp = tg = None
    for line in open(path, encoding="utf-8", errors="replace"):
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|") if c.strip()]
        if len(cells) < 3:
            continue
        value = re.match(r"([\d.]+)", cells[-1])
        if not value:
            continue
        if any("pp512" in c for c in cells):
            pp = value.group(1)
        elif any("tg128" in c for c in cells):
            tg = value.group(1)
    return pp, tg


def parse_ppl(path: str) -> dict:
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"(Q[\w]+)\s+([0-9.]+)\s*$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def main() -> None:
    tmp, cfg_path, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = yaml.safe_load(open(cfg_path))
    quants = [q["name"] for q in cfg["gguf"]["quants"]]
    file_of = {q["name"]: f"Qwen3-4B-Instruct-2507-{q['name']}.gguf" for q in cfg["gguf"]["quants"]}

    sizes = {}
    for line in open(os.path.join(tmp, "sizes.txt"), encoding="utf-8"):
        parts = line.split()
        if len(parts) == 2:
            sizes[os.path.basename(parts[1])] = parts[0]

    bench = {}
    for q in quants:
        p, t = parse_bench(os.path.join(tmp, f"bench_{q}.txt"))
        bench[q] = (p, t)
    ppl = parse_ppl(os.path.join(tmp, "ppl.txt"))

    lines = [
        f"# GGUF 量化三角卡（生成于 {datetime.now():%F %T}）",
        "",
        f"- 同一权重 Qwen3-4B-Instruct-2507，只变量化档位；速度 = llama-bench，"
        f"质量 = 固定中文语料困惑度（ctx {cfg['ppl']['ctx']}，只看相对值）",
        "",
        "| 档位 | 体积 | prefill (t/s) | decode (t/s) | 困惑度 | 定位 |",
        "|---|---|---|---|---|---|",
    ]
    for q in cfg["gguf"]["quants"]:
        name = q["name"]
        f = file_of[name]
        p, t = bench.get(name, (None, None))
        pv = f"{ppl[name]:.2f}" if name in ppl else "—"
        lines.append(f"| {name} | {sizes.get(f, '—')} | {p or '—'} | {t or '—'} | {pv} | {q['note']} |")

    answers = os.path.join(tmp, "answers.txt")
    if os.path.exists(answers):
        lines += ["", "## 同题答案节选（temp=0）", "", "```"]
        lines += [l.rstrip() for l in open(answers, encoding="utf-8", errors="replace")][:40]
        lines += ["```"]

    lines += [
        "",
        "## 怎么读",
        "- 体积与 decode 速度几乎线性相关：每一步都要搬全部权重，权重小一半 ≈ 快接近一倍",
        "- 困惑度随比特数单调下降：Q8_0 近无损，Q4_K_M 只轻微抬升",
        "- Q4_K_M 是甜点：比 Q8_0 小约 40%，质量损失肉眼难辨，比 IQ 系列兼容性好"
        "（无 iqk kernel 依赖），速度与 Q5_K_M 几乎持平",
        "- 下一步拿这张表和实验 04 的基线卡、实验 06 的 MLX 4bit/8bit 对齐比较",
    ]
    open(out_md, "w").write("\n".join(lines))
    print(f"三角卡已写入 {out_md}")


if __name__ == "__main__":
    main()
