#!/usr/bin/env python
"""demo_summary.py — 拼装《并发压测卡》：吞吐-延迟权衡与并发甜点。

用法：python demo_summary.py <tmp目录> <configs/loadgen.yaml> <输出md>
tmp 里应已有 load_L.json（demo_loadgen 的输出，每梯度一份）。
"""
import glob
import json
import os
import re
import sys
from datetime import datetime

import yaml


def main() -> None:
    tmp, cfg_path, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = yaml.safe_load(open(cfg_path))
    slots = cfg["server"]["slots"]

    rows = []
    for p in sorted(glob.glob(os.path.join(tmp, "load_*.json")),
                    key=lambda x: int(re.search(r"load_(\d+)", x).group(1))):
        d = json.load(open(p))
        rows.append(d)

    lines = [
        f"# 并发压测卡（生成于 {datetime.now():%F %T}）",
        "",
        f"- llama-server（Q4_K_M，-np {slots}，ctx {cfg['server']['ctx']}）；"
        f"每并发位连发 {cfg['sweep']['reqs_per_worker']} 请求，max_tokens {cfg['sweep']['max_tokens']}",
        "- 吞吐 = 总生成 tokens ÷ 墙钟；TTFT 分位 = 该梯度所有请求的首字延迟",
        "",
        "| 并发 | 吞吐 (tok/s) | TTFT P50 (ms) | P90 (ms) | P99 (ms) | 错误 |",
        "|---|---|---|---|---|---|",
    ]
    for d in rows:
        lines.append(f"| {d['workers']} | {d['tps']} | {d['ttft_p50']} | "
                     f"{d['ttft_p90']} | {d['ttft_p99']} | {d['errors']} |")

    # 甜点定义：P99 首字延迟仍在交互可接受范围（≤500ms）内的最大并发
    ok = [d for d in rows if (d["ttft_p99"] or 1e9) <= 500]
    sweet = max(d["workers"] for d in ok) if ok else min(d["workers"] for d in rows)
    peak = max(d["tps"] for d in rows)
    over = [d for d in rows if d["workers"] > sweet]
    lines += [
        "",
        "## 怎么读",
        f"- **并发甜点 = {sweet}**（P99 首字 ≤ 500ms 的最大并发；slot 数 = {slots}）",
        f"- 并发 ≤ slots 时吞吐随并发近似线性增长；超过 slot 数后进入排队区",
    ]
    if over:
        for d in over:
            gain = (d["tps"] / max(x["tps"] for x in ok) - 1) * 100 if ok else 0
            lines.append(f"- 并发 {d['workers']}：吞吐再 +{gain:.0f}%（{d['tps']} tok/s），"
                         f"但 P99 首字飙到 {d['ttft_p99']}ms——「排队税」远贵于吞吐增益")
    lines += [
        f"- **如果要接 10 个用户**：{slots} 个 slot 意味着稳态并发上限就是 {slots}；",
        "  10 个用户会两两共享 slot 轮转，P99 首字延迟进入秒级——要么限流排队、",
        "  要么缩上下文/加机器。Mac 单机的定位是 1~3 人的团队助手，不是线上服务",
    ]
    open(out_md, "w").write("\n".join(lines))
    print(f"压测卡已写入 {out_md}")


if __name__ == "__main__":
    main()
