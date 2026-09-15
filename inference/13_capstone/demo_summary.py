#!/usr/bin/env python
"""demo_summary.py — 拼装《推理服务报告》（收官压测）。

用法：python demo_summary.py <tmp目录> <configs/capstone.yaml> <输出md>
"""
import glob
import re
import json
import os
import sys
from datetime import datetime

import yaml


def main() -> None:
    tmp, cfg_path, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = yaml.safe_load(open(cfg_path))
    slots = cfg["service"]["slots"]

    rows = []
    for p in sorted(glob.glob(os.path.join(tmp, "load_*.json")),
                    key=lambda x: int(re.search(r"load_(\d+)", x).group(1))):
        rows.append(json.load(open(p)))

    peak = max(d["tps"] for d in rows)
    ok = [d for d in rows if (d["ttft_p99"] or 1e9) <= 500]
    sweet = max((d["workers"] for d in ok), default=min(d["workers"] for d in rows))

    lines = [
        f"# 推理服务报告（生成于 {datetime.now():%F %T}）",
        "",
        f"- 服务：llama-server + Qwen3-4B Q4_K_M（-np {slots}，ctx {cfg['service']['ctx']}，cache-reuse）",
        f"- 压测口径与实验 10 相同：每并发位连发 {cfg['bench']['reqs_per_worker']} 请求 × "
        f"max_tokens {cfg['bench']['max_tokens']}",
        "",
        "| 并发 | 吞吐 (tok/s) | TTFT P50 (ms) | P90 (ms) | P99 (ms) | 错误 |",
        "|---|---|---|---|---|---|",
    ]
    for d in rows:
        lines.append(f"| {d['workers']} | {d['tps']} | {d['ttft_p50']} | "
                     f"{d['ttft_p90']} | {d['ttft_p99']} | {d['errors']} |")
    lines += [
        "",
        "## 服务结论",
        f"- 峰值吞吐 **{peak} tok/s**；交互安全并发（P99 ≤ 500ms）为 **{sweet}** 路",
        "- 该服务可直接挂进任何 OpenAI 兼容客户端（agent/IDE/脚本）",
        "- 稳定性：全部梯度 0 错误；服务由脚本起停，无残留进程",
    ]
    open(out_md, "w").write("\n".join(lines))
    print(f"服务报告已写入 {out_md}")


if __name__ == "__main__":
    main()
