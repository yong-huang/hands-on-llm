"""实验 15 · OpenAI 兼容 API 服务：AsyncEngine + FastAPI + SSE。

端点：
    GET  /health                就绪探针
    GET  /v1/models             模型列表（OpenAI 兼容）
    POST /v1/chat/completions   对话补全：stream=false 一次性 JSON；
                                stream=true 走 SSE（delta 增量，OpenAI 格式）

诚实边界：采样固定贪心（temperature/top_p 参数被接受但忽略）——确定性
让验收断言（流式拼接 == 一次性输出）可严格成立；采样链接入点在
sampler.py（实验 06），服务化接入属后续工程。

流式增量发射（TextStreamer 同款）：byte-level BPE 的多字节字符可能被
拆在相邻 token 里，全量解码的中间态末尾会出现替换符——hold 住不发，
等下一个 token 拼上后字节完整再发；收尾 flush 全文余下部分。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from .async_engine import AsyncEngine
from .tokenizer import QwenTokenizer


def create_app(model_dir: str, device: str | None = None) -> FastAPI:
    app = FastAPI(title="minivll", version="0.1.0")
    tok: QwenTokenizer | None = None
    engine: AsyncEngine | None = None
    model_id = ""

    @app.on_event("startup")
    async def _startup() -> None:
        nonlocal tok, engine, model_id
        dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        tok = QwenTokenizer(model_dir)
        from .model import load_model
        model, _cfg = load_model(model_dir, dtype=torch.bfloat16, device=dev)
        engine = AsyncEngine(model, max_batch=8)
        await engine.start()
        model_id = Path(model_dir).name

    def _chat_ids(messages: list[dict]) -> list[int]:
        return tok.encode(tok.build_chat_text(
            messages, add_generation_prompt=True, enable_thinking=False))

    @app.get("/health")
    async def health():
        return {"ok": True, "running": len(engine.running)}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [
            {"id": model_id, "object": "model", "owned_by": "minivll"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(body: dict):
        messages = body.get("messages", [])
        stream = body.get("stream", False)
        max_new = int(body.get("max_tokens", 64))
        ids = _chat_ids(messages)
        gen = await engine.submit(ids, max_new=max_new)
        created = int(time.time())
        mid = model_id

        if not stream:
            prompt_len = len(ids)
            while True:
                item = await gen.queue.get()
                if item is None:
                    break
            text = tok.decode(gen.ids)
            return {"id": f"chatcmpl-{gen.rid}", "object": "chat.completion",
                    "created": created, "model": mid,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": gen.stop_reason}],
                    "usage": {"prompt_tokens": prompt_len,
                              "completion_tokens": len(gen.ids), "total_tokens": prompt_len + len(gen.ids)}}

        async def sse():
            emitted = ""                       # 已发文本（稳定前缀，字符安全）
            yield f"data: {json.dumps({'id': f'chatcmpl-{gen.rid}', 'object': 'chat.completion.chunk', 'created': created, 'model': mid, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
            while True:
                item = await gen.queue.get()
                if item is None:
                    break
                # hold 一个 token：只解码「除去最后一个」的稳定前缀——
                # byte-level BPE 的多字节字符可能被拆在相邻 token 里，
                # 全量解码的中间态末尾会出现替换符，导致前缀匹配失败丢字
                stable = tok.decode(gen.ids[:-1])
                if stable.endswith("\ufffd"):
                    continue                   # 末字节不完整：等下一 token 拼上
                if stable.startswith(emitted):
                    delta = stable[len(emitted):]
                    if delta:
                        yield f"data: {json.dumps({'id': f'chatcmpl-{gen.rid}', 'object': 'chat.completion.chunk', 'created': created, 'model': mid, 'choices': [{'index': 0, 'delta': {'content': delta}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
                    emitted = stable
            final = tok.decode(gen.ids)        # 收尾 flush：全文余下一次补齐
            rest = final[len(emitted):] if final.startswith(emitted) else ""
            if rest:
                yield f"data: {json.dumps({'id': f'chatcmpl-{gen.rid}', 'object': 'chat.completion.chunk', 'created': created, 'model': mid, 'choices': [{'index': 0, 'delta': {'content': rest}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'id': f'chatcmpl-{gen.rid}', 'object': 'chat.completion.chunk', 'created': created, 'model': mid, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': gen.stop_reason}]}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="minivll.api_server")
    ap.add_argument("--model", default=str(Path.home() / "models" / "Qwen3-0.6B"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app = create_app(args.model, None)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
