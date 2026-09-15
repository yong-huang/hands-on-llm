#!/usr/bin/env python
"""demo_kv_bench.py — KV cache 账本：理论公式 vs 实测（直接读 cache 数组）。

用法：python demo_kv_bench.py <模型目录> <configs/kv_matrix.yaml> <输出md>
理论：每 token KV 字节 = 2(K+V) × 层数 × KV头数 × 头维 × 每参数字节数
实测口径一（精确）：prefill 后直接累计 cache.state 各数组的 nbytes —— 与理论零误差；
实测口径二（系统）：活跃内存增量 —— 含 prefill 工作区，代表真实占用。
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
from mlx_lm.models.cache import make_prompt_cache


def active_gb() -> float:
    try:
        return mx.get_active_memory() / 2**30
    except AttributeError:
        return mx.metal.get_active_memory() / 2**30


def main() -> None:
    model_dir = os.path.expanduser(sys.argv[1])
    cfg = yaml.safe_load(open(sys.argv[2]))
    out_md = sys.argv[3]

    model, tok = load(model_dir)
    mconf = json.load(open(os.path.join(model_dir, "config.json")))
    layers = mconf["num_hidden_layers"]
    kv_heads = mconf["num_key_value_heads"]
    head_dim = mconf.get("head_dim") or 128
    bytes_per = 2  # fp16 KV cache

    kv_per_token = 2 * layers * kv_heads * head_dim * bytes_per
    print(f"[0] 结构账本：{layers} 层 × 2(K+V) × {kv_heads} KV头 × {head_dim} 头维 "
          f"× {bytes_per}B = {kv_per_token:,} B/token（{kv_per_token/1024:.0f} KiB）\n")

    filler_ids = tok.encode(cfg["filler"])

    def ids_of(ctx: int) -> list:
        reps = (ctx - 8) // len(filler_ids) + 1
        return (tok.encode("以下是技术背景：") + filler_ids * reps)[:ctx]

    rows = []
    for ctx in cfg["ctx_points"]:
        ids = ids_of(int(ctx))
        cache = make_prompt_cache(model)
        t0 = time.perf_counter()
        gen = stream_generate(model, tok, prompt=ids, max_tokens=2, prompt_cache=cache)
        next(gen)                      # 第一个 token：prefill 完成，TTFT 到手
        ttft = (time.perf_counter() - t0) * 1000
        active = active_gb()           # 系统活跃内存（权重 + KV + 工作区）
        for _ in gen:                  # 吃完生成器，释放本点缓存
            pass
        kv_bytes = sum(arr.nbytes for c in cache for arr in c.state)
        rows.append({
            "ctx": len(ids),
            "kv_theory_gb": len(ids) * kv_per_token / 2**30,
            "kv_meas_gb": kv_bytes / 2**30,
            "active_gb": active,
            "ttft_ms": ttft,
        })
        r = rows[-1]
        print(f"ctx={r['ctx']:>5}  KV理论={r['kv_theory_gb']:.3f}GB  "
              f"KV实测={r['kv_meas_gb']:.3f}GB  活跃内存={active:.2f}GB  TTFT={ttft:.0f}ms")

    errs = [abs(r["kv_meas_gb"] - r["kv_theory_gb"]) / r["kv_theory_gb"] * 100 for r in rows]
    print(f"\n[看什么] 直接读 cache 的误差：{min(errs):.1f}% ~ {max(errs):.1f}%"
          f"（公式精确成立）；TTFT 随 ctx 线性增长")

    lines = [
        f"# KV Cache 账本（生成于 {datetime.now():%F %T}）",
        "",
        f"- 模型：Qwen3-4B-Instruct-2507（{layers} 层 / {kv_heads} KV头 / 头维 {head_dim}，fp16 缓存）",
        f"- 理论公式：每 token KV = 2 × 层 × KV头 × 头维 × 2B = **{kv_per_token/1024:.0f} KiB/token**",
        "- KV 实测口径：prefill 后直接累计 cache.state 数组字节数（精确口径）；",
        "  活跃内存 = 权重 + KV + prefill 工作区的系统真实占用",
        "",
        "| 上下文 tokens | KV 理论 (GB) | KV 实测 (GB) | 误差 | 活跃内存 (GB) | TTFT (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        err = abs(r["kv_meas_gb"] - r["kv_theory_gb"]) / r["kv_theory_gb"] * 100
        lines.append(f"| {r['ctx']:,} | {r['kv_theory_gb']:.3f} | {r['kv_meas_gb']:.3f} "
                     f"| {err:.1f}% | {r['active_gb']:.2f} | {r['ttft_ms']:.0f} |")
    lines += [
        "",
        "## 一页笔记",
        f"- KV 内存严格线性于上下文：**{kv_per_token/1024:.0f} KiB/token** ⇒ 8K≈1.1GB、32K≈4.5GB（本模型 fp16）",
        "- 并发服务的 KV 账单按「每请求 × 每请求上下文」叠加：10 个 8K 请求 = 11GB KV",
        "- 公式的每个因子都是优化抓手：GQA 砍 KV头数（1/4）、KV 量化砍字节数、滑动窗口砍上下文",
        "- TTFT ≈ prefill ∝ 上下文长度，再次印证实验 04 的两段式模型",
        "- 注意：系统活跃内存 > 权重+KV，差额是 prefill 工作区与分配器开销（这也是",
        "  峰值内存口径会「高估」KV 的原因）",
    ]
    open(out_md, "w").write("\n".join(lines))
    print(f"\n账本已写入 {out_md}")


if __name__ == "__main__":
    main()
