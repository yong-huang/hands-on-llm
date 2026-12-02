"""mock_server.py — 节拍可配置的假推理服务：用来标定基准工具、注入性能退化、模拟内存泄漏。

实现 OpenAI 兼容的 /v1/models 与 /v1/chat/completions（流式与非流式）。节拍由请求体里的可选字段控制：
  mock_ttft_ms        首个 token 的延迟（缺省取命令行 --ttft-ms）
  mock_itl_ms         其后每个 token 的间隔（缺省取命令行 --itl-ms）
  mock_extra_delay_ms 在每个间隔上额外叠加的延迟（项目 06 用它注入性能退化）
  mock_status         强制返回的 HTTP 状态码（项目 08 的故障注入用）
启动参数 --leak-mb N：每个请求往进程里留住 N MB（项目 08 的泄漏检出用）。
每个 token 一个 SSE chunk，与 mlx_lm.server 的流式形态一致（它的流式响应同样不带 usage）。
"""
from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

MODEL_ID = "mock-echo"
app = FastAPI()
LEAK: list[bytes] = []                       # 故意持有的全局引用：每请求追加一块，模拟泄漏
STATS = {"requests": 0, "errors": 0}


@app.get("/v1/models")
async def models() -> dict:
    return {"data": [{"id": MODEL_ID, "object": "model"}]}


@app.get("/stats")
async def stats() -> dict:
    return {**STATS, "leaked_mb": round(sum(len(b) for b in LEAK) / 2**20, 1)}


def _chunk(i: int, n: int) -> str:
    delta = {"role": "assistant", "content": f"tok{i} "} if i == 0 else {"content": f"tok{i} "}
    return "data: " + json.dumps({"id": "mock", "object": "chat.completion.chunk", "model": MODEL_ID,
                                  "choices": [{"index": 0, "delta": delta, "finish_reason": "length" if i == n - 1 else None}]},
                                 ensure_ascii=False) + "\n\n"


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    if body.get("mock_status"):
        STATS["errors"] += 1
        return JSONResponse({"error": {"message": "injected", "type": "inject"}}, status_code=int(body["mock_status"]))
    if app.state.leak_mb:
        LEAK.append(b"\0" * int(app.state.leak_mb * 2**20))
    STATS["requests"] += 1
    n = max(1, int(body.get("max_tokens", 16)))
    ttft = float(body.get("mock_ttft_ms", app.state.ttft_ms)) / 1000
    itl = (float(body.get("mock_itl_ms", app.state.itl_ms)) + float(body.get("mock_extra_delay_ms", 0.0))) / 1000

    async def gen():
        await asyncio.sleep(ttft)
        for i in range(n):
            yield _chunk(i, n)
            if i < n - 1:
                await asyncio.sleep(itl)
        yield "data: [DONE]\n\n"

    if body.get("stream"):
        return StreamingResponse(gen(), media_type="text/event-stream")
    await asyncio.sleep(ttft + itl * (n - 1))
    return {"id": "mock", "object": "chat.completion", "model": MODEL_ID,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": " ".join(f"tok{i}" for i in range(n))},
                         "finish_reason": "length"}],
            "usage": {"prompt_tokens": 16, "completion_tokens": n, "total_tokens": 16 + n}}


def _chunk_text(i: int, n: int) -> str:
    return "data: " + json.dumps({"id": "mock", "object": "text_completion", "model": MODEL_ID,
                                  "choices": [{"index": 0, "text": f"tok{i} ", "finish_reason": "length" if i == n - 1 else None}]},
                                 ensure_ascii=False) + "\n\n"


@app.post("/v1/completions")
async def completions(request: Request):
    """原始文本续写接口：与 chat 同一套节拍，流式 chunk 的文本放在 choices[0].text。"""
    body = await request.json()
    if app.state.leak_mb:                        # 驻留与 chat 一致：泄漏检出实验走的就是这个接口
        LEAK.append(b"\0" * int(app.state.leak_mb * 2**20))
    n = max(1, int(body.get("max_tokens", 16)))
    ttft = float(body.get("mock_ttft_ms", app.state.ttft_ms)) / 1000
    itl = (float(body.get("mock_itl_ms", app.state.itl_ms)) + float(body.get("mock_extra_delay_ms", 0.0))) / 1000
    prompt_tokens = max(1, len(str(body.get("prompt", ""))) // 4)

    async def gen():
        await asyncio.sleep(ttft)
        for i in range(n):
            yield _chunk_text(i, n)
            if i < n - 1:
                await asyncio.sleep(itl)
        yield "data: [DONE]\n\n"

    if body.get("stream"):
        return StreamingResponse(gen(), media_type="text/event-stream")
    await asyncio.sleep(ttft + itl * (n - 1))
    return {"id": "mock", "object": "text_completion", "model": MODEL_ID,
            "choices": [{"index": 0, "text": " ".join(f"tok{i}" for i in range(n)), "finish_reason": "length"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--ttft-ms", type=float, default=200.0)
    ap.add_argument("--itl-ms", type=float, default=100.0)
    ap.add_argument("--leak-mb", type=float, default=0.0)
    args = ap.parse_args()
    app.state.ttft_ms, app.state.itl_ms, app.state.leak_mb = args.ttft_ms, args.itl_ms, args.leak_mb
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
