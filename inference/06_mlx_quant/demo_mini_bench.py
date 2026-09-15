#!/usr/bin/env python
"""demo_mini_bench.py — 实验 06 的轻量基准：一个模型目录 → 平均 tok/s + 峰值内存。

用法：python demo_mini_bench.py <模型目录> <prompts_json数组> <max_tokens> <warmup>
输出一行 CSV 风格结果，供 demo_summary.py 汇总。
"""
import json
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import stream_generate


def peak_gb() -> float:
    try:
        return mx.get_peak_memory() / 2**30
    except AttributeError:
        return mx.metal.get_peak_memory() / 2**30


def main() -> None:
    model_dir = sys.argv[1]
    prompts = json.loads(sys.argv[2])
    max_new, warmup = int(sys.argv[3]), int(sys.argv[4])

    model, tok = load(model_dir)
    for _ in range(warmup):
        for _ in stream_generate(model, tok, prompt="hi", max_tokens=8):
            pass

    tps_list, peak_list = [], []
    for p in prompts:
        try:
            mx.reset_peak_memory()
        except AttributeError:
            mx.metal.reset_peak_memory()
        t0 = time.perf_counter()
        first = None
        n = 0
        last = t0
        for _ in stream_generate(model, tok, prompt=p, max_tokens=max_new):
            if first is None:
                first = time.perf_counter()
            n += 1
            last = time.perf_counter()
        tps_list.append((n - 1) / (last - first) if n > 1 else 0.0)
        peak_list.append(peak_gb())

    mean_tps = sum(tps_list) / len(tps_list)
    print(f"{model_dir}|{mean_tps:.1f}|{max(peak_list):.2f}")


if __name__ == "__main__":
    main()
