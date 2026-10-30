"""ollama 原生 adapter：/api/chat → 统一 OpenAI schema。

翻译点（探活实测）：
- `message.thinking`（思考模型的思考文本）→ 统一 schema 的 `message.reasoning`；
- `done_reason`（stop/length/...）→ finish_reason；
- usage：eval_count → completion_tokens，prompt_eval_count → prompt_tokens；
- 流式是 NDJSON（每行一个 JSON 对象），不是 SSE——逐行翻译成 OpenAI chunk；
- 错误是裸字符串 `{"error": "model 'x' not found"}`，经统一归一化。
"""
from __future__ import annotations

import json
from typing import AsyncIterator

import httpx

from .base import (GatewayError, Provider, SSE_DONE, UnifiedUsage,
                   chunk, finish_from_native, new_response_id, normalize_upstream_error,
                   sse_bytes, wrap_transport_error)


class OllamaProvider(Provider):
    name = "ollama"

    def _body(self, payload: dict, upstream_model: str, stream: bool) -> dict:
        options = {k: payload[k] for k in ("temperature", "top_p") if k in payload}
        if "max_tokens" in payload:
            options["num_predict"] = payload["max_tokens"]
        return {"model": upstream_model, "messages": payload.get("messages", []),
                "stream": stream, "options": options}

    async def chat(self, payload: dict, upstream_model: str) -> dict:
        rid = new_response_id("ol")
        try:
            resp = await self.client.post("/api/chat",
                                          json=self._body(payload, upstream_model, False))
        except httpx.HTTPError as exc:
            raise wrap_transport_error(self.name, exc) from exc
        if resp.status_code >= 400:
            raise normalize_upstream_error(self.name, resp.status_code, resp.text,
                                           resp.headers.get("retry-after"))
        data = resp.json()
        msg = data.get("message", {})
        return self._unify(
            model_alias=payload.get("model", upstream_model), rid=rid,
            content=msg.get("content", ""),
            reasoning=msg.get("thinking") or None,
            finish=finish_from_native(data.get("done_reason"), self.name),
            usage=UnifiedUsage(
                prompt_tokens=data.get("prompt_eval_count", 0),
                completion_tokens=data.get("eval_count", 0),
                total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            ),
        )

    async def stream(self, payload: dict, upstream_model: str) -> AsyncIterator[bytes]:
        rid = new_response_id("ol")
        alias = payload.get("model", upstream_model)
        try:
            req = self.client.build_request("POST", "/api/chat",
                                            json=self._body(payload, upstream_model, True))
            resp = await self.client.send(req, stream=True)
        except httpx.HTTPError as exc:
            raise wrap_transport_error(self.name, exc) from exc
        if resp.status_code >= 400:
            body = (await resp.aread()).decode(errors="replace")
            await resp.aclose()
            raise normalize_upstream_error(self.name, resp.status_code, body,
                                           up_resp.headers.get("retry-after"))

        async def gen():
            saw_done = False
            try:
                yield sse_bytes(chunk(alias, rid, delta={"role": "assistant"}))
                finish = "stop"
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if not data.get("done"):
                        msg = data.get("message", {})
                        if msg.get("thinking"):
                            yield sse_bytes(chunk(alias, rid, delta={"reasoning": msg["thinking"]}))
                        if msg.get("content"):
                            yield sse_bytes(chunk(alias, rid, delta={"content": msg["content"]}))
                    else:
                        saw_done = True
                        finish = finish_from_native(data.get("done_reason"), self.name)
                        yield sse_bytes(chunk(alias, rid, delta={}, finish=finish))
                        yield SSE_DONE
                        return
                if not saw_done:
                    raise GatewayError(502, "upstream_error", "upstream_truncated",
                                       "upstream stream ended without done=true")
                yield sse_bytes(chunk(alias, rid, delta={}, finish=finish))
                yield SSE_DONE
            finally:
                await resp.aclose()

        return gen()
