#!/usr/bin/env python
"""demo_bench.py — 性能基线卡 harness：prefill 与 decode 分离计时。

用法：python demo_bench.py <模型目录清单json> <configs/bench_prompts.yaml> <输出md>
指标定义（与服务端口径一致）：
  TTFT          从发出请求到收到第一个 token 的时间 ≈ prefill + 一次 decode
  decode tok/s  从第二个 token 起的平均产出速度（排除 prefill 干扰）
  峰值内存      该题运行期间 mlx 统计的峰值内存（含 KV cache 增长）
"""
import json
import os
import sys
import time
from datetime import datetime

import mlx.core as mx
import yaml
from mlx_lm import load
from mlx_lm.generate import stream_generate


def peak_mem_gb() -> float:
    try:
        return mx.get_peak_memory() / 2**30
    except AttributeError:  # 兼容旧版 mlx
        return mx.metal.get_peak_memory() / 2**30


def reset_mem() -> None:
    try:
        mx.reset_peak_memory()
    except AttributeError:
        mx.metal.reset_peak_memory()


def bench_model(model_dir: str, prompts: list, max_new: int, warmup: int) -> list:
    model, tok = load(model_dir)
    for _ in range(int(warmup)):  # 空跑排除首次加载抖动
        for _ in stream_generate(model, tok, prompt="hi", max_tokens=8):
            pass
    rows = []
    for p in prompts:
        reset_mem()
        t0 = time.perf_counter()
        first = None
        n = 0
        last = t0
        for _ in stream_generate(model, tok, prompt=p["text"], max_tokens=max_new):
            if first is None:
                first = time.perf_counter()
            n += 1
            last = time.perf_counter()
        ttft_ms = (first - t0) * 1000
        tps = (n - 1) / (last - first) if n > 1 else 0.0
        rows.append({
            "id": p["id"], "label": p["label"],
            "prompt_tokens": len(tok.encode(p["text"])),
            "gen_tokens": n,
            "ttft_ms": ttft_ms,
            "tps": tps,
            "peak_gb": peak_mem_gb(),
        })
    return rows


def main() -> None:
    arg = sys.argv[1]   # 模型清单：JSON 内容或 JSON 文件路径均可
    models = json.loads(arg) if arg.strip().startswith("[") else json.load(open(arg))
    cfg = yaml.safe_load(open(sys.argv[2]))
    out_md = sys.argv[3]
    prompts = cfg["prompts"]
    max_new, warmup = int(cfg["max_new_tokens"]), int(cfg["warmup"])

    all_rows = {}
    for m in models:
        m["dir"] = os.path.expanduser(m["dir"])
        print(f"\n=== {m['name']} ===")
        rows = bench_model(m["dir"], prompts, max_new, warmup)
        all_rows[m["name"]] = rows
        print(f"{'题组':<14}{'ptok':>6}{'TTFT(ms)':>10}{'tok/s':>8}{'峰值GB':>8}")
        for r in rows:
            print(f"{r['label']:<14}{r['prompt_tokens']:>6}{r['ttft_ms']:>10.0f}"
                  f"{r['tps']:>8.1f}{r['peak_gb']:>8.2f}")

    lines = [f"# 性能基线卡（生成于 {datetime.now():%F %T}）",
             "",
             f"- 固定生成 {max_new} tokens/题，预热 {warmup} 次；机器信息见 inference/01_hw_tier/profile.txt",
             "- **TTFT**：首 token 延迟（≈ prefill）；**tok/s**：排除首 token 后的 decode 速度",
             "",
             "## 汇总：3 模型 × 3 指标",
             "",
             "| 模型 | 平均 TTFT (ms) | 平均 decode (tok/s) | 峰值内存 (GB, 长上下文题) |",
             "|---|---|---|---|"]
    for name, rows in all_rows.items():
        avg_ttft = sum(r["ttft_ms"] for r in rows) / len(rows)
        avg_tps = sum(r["tps"] for r in rows) / len(rows)
        ctx_peak = max(r["peak_gb"] for r in rows)
        lines.append(f"| {name} | {avg_ttft:.0f} | {avg_tps:.1f} | {ctx_peak:.2f} |")
    lines += ["", "## 明细", ""]
    for name, rows in all_rows.items():
        lines += [f"### {name}", "",
                  "| 题组 | prompt tokens | TTFT (ms) | decode (tok/s) | 峰值内存 (GB) |",
                  "|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['label']} | {r['prompt_tokens']} | {r['ttft_ms']:.0f} "
                         f"| {r['tps']:.1f} | {r['peak_gb']:.2f} |")
        lines.append("")
    lines += ["## 怎么读这张卡",
              "- TTFT 随 prompt tokens 增长 → prefill 是 TTFT 的主要来源（对照「长上下文」行）",
              "- decode tok/s 对 prompt 长度不敏感、随模型变大而下降 → decode 的瓶颈是内存带宽",
              "- 长上下文题的峰值内存高于短题 → 差值主要是 KV cache（实验 09 展开算细账）",
              "- 后续 05-13 每个优化实验，都回来和这张卡对比"]
    open(out_md, "w").write("\n".join(lines))
    print(f"\n基线卡已写入 {out_md}")


if __name__ == "__main__":
    main()
