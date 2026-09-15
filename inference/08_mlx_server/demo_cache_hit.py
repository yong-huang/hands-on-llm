#!/usr/bin/env python
"""demo_cache_hit.py — prompt cache 命中实验：同前缀多问，看 TTFT 断崖下降。

用法：python demo_cache_hit.py <base_url> <configs/server.yaml>
原理：llama-server 的 slot 保留上一次请求的 KV；新请求共享同一 system 前缀时
直接复用，只有新增的问题部分需要 prefill——所以第 1 问全价，后面近乎免费。
"""
import sys
import time

import yaml
from openai import OpenAI
def resolve_model(client):
    """服务端加载的模型名从 /v1/models 拿，别猜「local」——mlx server 会去 HF 解析它。"""
    try:
        return client.models.list().data[0].id
    except Exception:
        return "local"



def ttft_of(client, model_id: str, system: str, question: str) -> tuple:
    t0 = time.perf_counter()
    ttft = None
    n = 0
    stream = client.chat.completions.create(
        model=model_id, temperature=0, max_tokens=120, stream=True,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
    )
    first_text = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            if ttft is None:
                ttft = time.perf_counter() - t0
            if n < 24:
                first_text += delta
            n += 1
    return ttft, n, first_text


def main() -> None:
    base_url, cfg_path = sys.argv[1], sys.argv[2]
    # model_id 必须与服务端加载标识一致：mlx_lm.server 对不上会去 HF 重新拉模型
    model_id = sys.argv[3] if len(sys.argv) > 3 else None
    cfg = yaml.safe_load(open(cfg_path))["cache_experiment"]
    client = OpenAI(base_url=f"{base_url}/v1", api_key="not-needed")
    if model_id is None:
        model_id = client.models.list().data[-1].id
    MODEL_ID = resolve_model(client)
    system = cfg["system_prefix"]

    print("[看什么] 第 1 问 TTFT 是全价 prefill；第 2 问起共享前缀命中缓存，TTFT 断崖下降\n")
    rows = []
    for i, q in enumerate(cfg["questions"], 1):
        ttft, n, text = ttft_of(client, model_id, system, q)
        rows.append((i, q, ttft, n))
        print(f"Q{i} {q}")
        print(f"   TTFT={ttft*1000:6.0f}ms  chunks={n:<4} 回答开头：{text[:40]}...")
    hit = rows[0][2] / rows[1][2] if len(rows) > 1 and rows[1][2] else 0
    print(f"\n结论：Q1 TTFT {rows[0][2]*1000:.0f}ms → Q2 {rows[1][2]*1000:.0f}ms，"
          f"命中后快 {hit:.1f} 倍（前缀 {len(system)} 字符只算一次）")


if __name__ == "__main__":
    main()
