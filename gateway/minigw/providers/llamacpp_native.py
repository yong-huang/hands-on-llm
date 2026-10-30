"""llama.cpp 原生 adapter：/completion → 统一 OpenAI schema。

翻译点（探活实测）：
- /completion 吃裸 prompt——chat messages 先手工拼成 Qwen 的 ChatML 模板
  （Instruct-2507 版无 thinking 块，模板就是 `<|im_start|>role\\n...<|im_end|>`）；
- finish：`stop_type`（eos/word/length）→ finish_reason；
- usage：tokens_evaluated → prompt_tokens，tokens_predicted → completion_tokens；
- 流式是 SSE `data: {"content": "...", "stop": bool, ...}`，末块带 stop_type；
- 服务器完全忽略 model 字段（单模型实例），响应里也没有 model/finish/usage——
  全部由 adapter 补齐，model 回填客户端请求的别名。
"""
from __future__ import annotations

import json
from typing import AsyncIterator

import httpx

from minigw.sse import SSEDecoder

from .base import (GatewayError, Provider, SSE_DONE, UnifiedUsage,
                   chunk, finish_from_native, new_response_id, normalize_upstream_error,
                   sse_bytes, wrap_transport_error)


def to_chatml(messages: list[dict]) -> str:
    """最小 ChatML：system/user/assistant 顺序拼接，结尾开一个 assistant 口。"""
    parts: list[str] = []
    for m in messages:
        role, content = m.get("role", "user"), m.get("content", "")
        if role not in ("system", "user", "assistant"):
            raise GatewayError(400, "invalid_request_error", "invalid_request",
                               f"unsupported role for ChatML: {role}")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class LlamaCppProvider(Provider):
    name = "llamacpp"

    def _body(self, payload: dict, upstream_model: str, stream: bool) -> dict:
        body = {"prompt": to_chatml(payload.get("messages", [])),
                "n_predict": payload.get("max_tokens", 256),
                "stream": stream}
        if "temperature" in payload:
            body["temperature"] = payload["temperature"]
        if "top_p" in payload:
            body["top_p"] = payload["top_p"]
        return body

    async def chat(self, payload: dict, upstream_model: str) -> dict:
        rid = new_response_id("lc")
        try:
            resp = await self.client.post("/completion",
                                          json=self._body(payload, upstream_model, False))
        except httpx.HTTPError as exc:
            raise wrap_transport_error(self.name, exc) from exc
        if resp.status_code >= 400:
            raise normalize_upstream_error(self.name, resp.status_code, resp.text,
                                           resp.headers.get("retry-after"))
        data = resp.json()
        return self._unify(
            model_alias=payload.get("model", upstream_model), rid=rid,
            content=data.get("content", ""),
            finish=finish_from_native(data.get("stop_type"), self.name),
            usage=UnifiedUsage(
                prompt_tokens=data.get("tokens_evaluated", 0),
                completion_tokens=data.get("tokens_predicted", 0),
                total_tokens=data.get("tokens_evaluated", 0) + data.get("tokens_predicted", 0),
            ),
        )

    async def stream(self, payload: dict, upstream_model: str) -> AsyncIterator[bytes]:
        rid = new_response_id("lc")
        alias = payload.get("model", upstream_model)
        try:
            req = self.client.build_request("POST", "/completion",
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
            dec = SSEDecoder()
            saw_stop = False
            try:
                yield sse_bytes(chunk(alias, rid, delta={"role": "assistant"}))
                async for raw in resp.aiter_bytes():
                    for ev in dec.feed(raw):
                        if ev["data"] == "[DONE]":  # llama.cpp 新版有 [DONE]，旧版没有
                            yield SSE_DONE
                            return
                        data = json.loads(ev["data"])
                        if data.get("stop"):
                            saw_stop = True
                            finish = finish_from_native(data.get("stop_type"), self.name)
                            yield sse_bytes(chunk(alias, rid, delta={}, finish=finish))
                            yield SSE_DONE
                            return
                        if data.get("content"):
                            yield sse_bytes(chunk(alias, rid, delta={"content": data["content"]}))
                for ev in dec.flush():
                    data = json.loads(ev["data"])
                    if data.get("stop"):
                        saw_stop = True
                        finish = finish_from_native(data.get("stop_type"), self.name)
                        yield sse_bytes(chunk(alias, rid, delta={}, finish=finish))
                if not saw_stop:
                    raise GatewayError(502, "upstream_error", "upstream_truncated",
                                       "upstream stream ended without stop event")
                yield SSE_DONE
            finally:
                await resp.aclose()

        return gen()
