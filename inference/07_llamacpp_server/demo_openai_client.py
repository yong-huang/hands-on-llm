#!/usr/bin/env python
"""demo_openai_client.py — 用官方 openai SDK 接 llama-server 的兼容端点。

用法：python demo_openai_client.py <base_url> [prompt]
看点：本地 llama-server 与云端 OpenAI 共用同一套客户端代码——这就是
「OpenAI 兼容」的价值：换后端不换代码。
"""
import sys

from openai import OpenAI
def resolve_model(client):
    """服务端加载的模型名从 /v1/models 拿，别猜「local」——mlx server 会去 HF 解析它。"""
    try:
        return client.models.list().data[0].id
    except Exception:
        return "local"



def main() -> None:
    base_url, prompt = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else
                                     "用一句话解释：什么是 prefill？")
    client = OpenAI(base_url=f"{base_url}/v1", api_key="not-needed")
    MODEL_ID = resolve_model(client)

    print("[1] 非流式：一次拿全量回答")
    r = client.chat.completions.create(
        model=MODEL_ID,                      # llama-server 忽略模型名，但 SDK 要求必填
        messages=[{"role": "user", "content": prompt}],
        max_tokens=160, temperature=0,
    )
    print(f"    {r.choices[0].message.content.strip()}")
    u = r.usage
    print(f"    usage: prompt={u.prompt_tokens} completion={u.completion_tokens} tokens")

    print("\n[2] 流式：逐 token 接收（TTFT = 首块到达时间）")
    import time
    t0 = time.perf_counter()
    ttft = None
    n = 0
    stream = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=160, temperature=0, stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            if ttft is None:
                ttft = time.perf_counter() - t0
            n += 1
    print(f"    TTFT={ttft*1000:.0f}ms  chunks={n}  total={time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
