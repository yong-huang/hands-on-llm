#!/usr/bin/env python
"""demo_concurrency.py — 并发 4 连发：同一服务同时接 4 个流式请求。

用法：python demo_concurrency.py <base_url> <configs/serving.yaml> [mlx|llama]
指标：每个请求的 TTFT、全部完成的总墙钟时间。并发排队会在 TTFT 上现形。
"""
import json
import sys
import threading
import time

import yaml
from openai import OpenAI
def resolve_model(client):
    """服务端加载的模型名从 /v1/models 拿，别猜「local」——mlx server 会去 HF 解析它。"""
    try:
        return client.models.list().data[0].id
    except Exception:
        return "local"



def main() -> None:
    base_url, cfg_path, tag = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "")
    model_id = sys.argv[4] if len(sys.argv) > 4 else None
    cfg = yaml.safe_load(open(cfg_path))
    conc = cfg["concurrency"]
    client = OpenAI(base_url=f"{base_url}/v1", api_key="not-needed")
    if model_id is None:
        model_id = client.models.list().data[-1].id
    MODEL_ID = resolve_model(client)

    results = [None] * len(conc["prompts"])
    t0 = time.perf_counter()

    def worker(i: int, prompt: str) -> None:
        t_start = time.perf_counter()
        ttft = None
        n = 0
        try:
            stream = client.chat.completions.create(
                model=model_id, temperature=0, max_tokens=int(conc["max_tokens"]), stream=True,
                messages=[{"role": "user", "content": prompt}],
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    if ttft is None:
                        ttft = time.perf_counter() - t_start
                    n += 1
        except Exception as e:  # 预期可能排队超时/被拒——如实记录
            results[i] = (ttft, n, f"错误: {type(e).__name__}")
            return
        results[i] = (ttft, n, "ok")

    threads = [threading.Thread(target=worker, args=(i, p))
               for i, p in enumerate(conc["prompts"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    print(f"[{tag or 'server'}] 并发 {len(threads)} 路（max_tokens={conc['max_tokens']}）")
    for i, (ttft, n, status) in enumerate(results, 1):
        tt = f"{ttft*1000:.0f}ms" if ttft else "—"
        print(f"  请求{i}: TTFT={tt:<8} chunks={n:<5} {status}")
    print(f"  总墙钟: {wall:.2f}s")
    out_name = f"concurrency_result_{tag or 'default'}.json"
    with open(out_name, "w") as f:
        json.dump({"tag": tag, "wall_s": wall,
                   "ttfts_ms": [r[0] * 1000 if r[0] else None for r in results]}, f)


if __name__ == "__main__":
    main()
