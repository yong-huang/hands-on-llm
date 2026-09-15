#!/usr/bin/env python
"""demo_loadgen.py — 并发压测器：N 个并发位连发流式请求，输出吞吐与 TTFT 分位。

用法：python demo_loadgen.py <base_url> <model_id> <prompts_json> <workers> <reqs_per_worker> <max_tokens>
输出一行 JSON：{"wall_s", "total_tokens", "tps", "ttft_p50", "ttft_p90", "ttft_p99", "errors"}
"""
import json
import math
import sys
import threading
import time

from openai import OpenAI


def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    idx = max(0, math.ceil(p / 100 * len(sorted_vals)) - 1)
    return sorted_vals[idx]


def main() -> None:
    base_url, model_id = sys.argv[1], sys.argv[2]
    prompts = json.loads(sys.argv[3])
    workers_n, reqs, max_tokens = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])

    client = OpenAI(base_url=f"{base_url}/v1", api_key="not-needed")
    results = []
    lock = threading.Lock()

    def worker(wid: int) -> None:
        local = []
        for i in range(reqs):
            prompt = prompts[(wid * reqs + i) % len(prompts)]
            t0 = time.perf_counter()
            ttft = None
            n = 0
            try:
                stream = client.chat.completions.create(
                    model=model_id, temperature=0, max_tokens=max_tokens, stream=True,
                    messages=[{"role": "user", "content": prompt}],
                )
                for chunk in stream:
                    if chunk.choices[0].delta.content:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        n += 1
                local.append((ttft, n))
            except Exception as e:
                local.append((None, 0))
                with lock:
                    print(f"  请求错误: {type(e).__name__}", flush=True)
        with lock:
            results.extend(local)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(w,)) for w in range(workers_n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    ttfts = sorted(r[0] for r in results if r[0] is not None)
    total_tokens = sum(r[1] for r in results)
    out = {
        "workers": workers_n,
        "wall_s": round(wall, 2),
        "total_tokens": total_tokens,
        "tps": round(total_tokens / wall, 1) if wall > 0 else 0,
        "ttft_p50": round(percentile(ttfts, 50) * 1000) if ttfts else None,
        "ttft_p90": round(percentile(ttfts, 90) * 1000) if ttfts else None,
        "ttft_p99": round(percentile(ttfts, 99) * 1000) if ttfts else None,
        "errors": len(results) - len(ttfts),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
