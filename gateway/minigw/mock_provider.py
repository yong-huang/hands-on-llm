"""故障注入 mock 供应商（gateway 实验 05）：OpenAI 兼容的"提线木偶"上游。

设计：固定应答 + 七种可组合的故障开关，POST /config 动态切换（无需重启），
GET /stats 上报计数（验收断言的取证来源）。它让不可靠性变成可编程的——
重试（07）、熔断（08）、混沌演练（11）全部拿它当靶子。

七种故障（/config 的 JSON 字段，全部默认关闭）::

    {"latency_ms": 500}                  # 固定延迟
    {"error_rate": 0.3}                  # 按概率回 500
    {"status_code": 418}                 # 强制状态码
    {"rate_limit_after": 429}            # 429 + Retry-After
    {"trunc_stream": true}               # 流式发一半断开
    {"fail_first_n": 2, "fail_status": 503, "fail_retry_after": 2}
                                         # 本轮前 N 次按指定状态码失败（重试/回退靶子）
    {"slow_stream_interval_ms": 500}     # 流式逐块间隔
    {"malformed_sse": true}              # 流式吐非法行

用法::

    python -m minigw.mock_provider --port 8090
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

FIXED_CONTENT = "mock ok"
_state = {"cfg": {}, "seen": 0, "since_cfg": 0, "injected": 0,
          "inflight_now": 0, "chunks_sent": 0, "req_times": []}
_lock = asyncio.Lock()


def _cfg() -> dict:
    return _state["cfg"]


async def _set_config(cfg: dict) -> None:
    async with _lock:
        _state["cfg"] = cfg
        _state["since_cfg"] = 0  # 限流计数按本轮（每次 /config 清零）


def create_app() -> FastAPI:
    app = FastAPI(title="minigw-mock", version="0.1.0")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "mock": True}

    @app.get("/stats")
    async def stats() -> dict:
        return {"seen": _state["seen"], "injected": _state["injected"],
                "inflight_now": _state["inflight_now"], "chunks_sent": _state["chunks_sent"],
                "req_times": _state["req_times"][-10:], "cfg": _cfg()}

    @app.post("/config")
    async def config(request: Request) -> dict:
        body = await request.json()
        await _set_config(body)
        return {"ok": True, "cfg": _cfg()}

    @app.post("/reset-stats")
    async def reset_stats():
        _state["chunks_sent"] = 0
        return {"ok": True}

    @app.post("/reset")
    async def reset() -> dict:
        await _set_config({})
        _state["seen"] = 0
        _state["since_cfg"] = 0
        _state["injected"] = 0
        return {"ok": True}

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [{"id": "mock-model", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        _state["seen"] += 1
        _state["since_cfg"] += 1
        _state["req_times"].append(time.time())
        cfg = _cfg()
        payload = await request.json()
        stream = bool(payload.get("stream"))

        async def _inject(delay: float) -> None:
            if delay:
                await asyncio.sleep(delay / 1000)

        # ---- 故障：固定延迟（对所有请求生效）--------------------------------
        _state["inflight_now"] += 1
        try:
            await _inject(cfg.get("latency_ms", 0))
        finally:
            _state["inflight_now"] -= 1

        # ---- 故障：按概率 500 ------------------------------------------------
        import random
        if cfg.get("error_rate", 0) and random.random() < cfg["error_rate"]:
            _state["injected"] += 1
            return JSONResponse({"error": {"message": "mock injected error",
                                           "type": "mock_error"}}, status_code=500)

        # ---- 故障：强制状态码 / 429+Retry-After ------------------------------
        if cfg.get("fail_first_n") and _state["since_cfg"] <= cfg["fail_first_n"]:
            _state["injected"] += 1
            _state["req_times"].append(time.time())
            headers = {"Retry-After": str(cfg["fail_retry_after"])} \
                if cfg.get("fail_retry_after") else {}
            return JSONResponse({"error": {"message": "mock first-n failure"}},
                                status_code=cfg.get("fail_status", 503),
                                headers=headers)

        if cfg.get("status_code"):
            _state["injected"] += 1
            return Response(b'{"error":"mock forced"}',
                            status_code=cfg["status_code"],
                            media_type="application/json")
        if cfg.get("rate_limit_after") and _state["since_cfg"] > cfg["rate_limit_after"]:
            _state["injected"] += 1
            return JSONResponse({"error": {"message": "mock rate limited"}},
                                status_code=429,
                                headers={"Retry-After": "2"})

        if not stream:
            if cfg.get("tool_call_mode"):
                tc = [{"id": "call_1", "type": "function",
                       "function": {"name": "get_weather",
                                    "arguments": '{"city": "北京"}'}}]
                return JSONResponse({
                    "id": "chatcmpl-mock-001", "object": "chat.completion",
                    "created": int(time.time()), "model": payload.get("model", "mock"),
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant", "content": "",
                                             "tool_calls": tc},
                                 "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
                })
            return JSONResponse({
                "id": "chatcmpl-mock-001", "object": "chat.completion",
                "created": int(time.time()), "model": payload.get("model", "mock-model"),
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": FIXED_CONTENT},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            })

        # ---- 流式：慢速 / 断流 / 畸形三种故障 --------------------------------
        interval = cfg.get("slow_stream_interval_ms", 0) / 1000

        async def sse():
            _state["injected"] += 1 if (interval or cfg.get("trunc_stream")
                                        or cfg.get("malformed_sse")) else 0
            if cfg.get("tool_call_mode"):
                # 流式 tool_calls：两条增量 + finish
                tc_chunks = [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": '{"ci'}},
                    {"id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": 'ty": "北京"}'}},
                ]
                for tc in tc_chunks:
                    chunk_obj = {"id": "chatcmpl-mock-001", "object": "chat.completion.chunk",
                                 "model": payload.get("model", "mock"),
                                 "choices": [{"index": 0, "delta": {"tool_calls": [tc]},
                                              "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk_obj)}\n\n".encode()
                fin = {"id": "chatcmpl-mock-001", "object": "chat.completion.chunk",
                       "model": payload.get("model", "mock"),
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
                yield f"data: {json.dumps(fin)}\n\n".encode()
                yield b"data: [DONE]\n\n"
                return
            if cfg.get("malformed_sse"):
                for line in ("garbage line one", "another garbage"):
                    yield f"{line}\n\n".encode()
                yield b"data: [DONE]\n\n"
                return
            for i in range(5):
                if cfg.get("trunc_stream") and i >= 2:
                    return  # 只发 2/5 块就断，[DONE] 永不到
                if interval:
                    await asyncio.sleep(interval)
                _state["chunks_sent"] += 1
                piece = {"id": "chatcmpl-mock-001", "object": "chat.completion.chunk",
                         "model": payload.get("model", "mock-model"),
                         "choices": [{"index": 0,
                                      "delta": {"content": FIXED_CONTENT[i]},
                                      "finish_reason": None}]}
                yield f"data: {json.dumps(piece)}\n\n".encode()
            done = {"id": "chatcmpl-mock-001", "object": "chat.completion.chunk",
                    "model": payload.get("model", "mock-model"),
                    "choices": [{"index": 0, "delta": {},
                                 "finish_reason": "stop"}]}
            yield f"data: {json.dumps(done)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="minigw 故障注入 mock 供应商")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port,
                log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
