"""OpenAI 兼容 adapter（mlx_lm.server）：薄适配而非重造。

探活实测的兼容度与坑：
- /v1/chat/completions 非流式是标准 OpenAI 形状（choices/finish_reason/usage 全齐）；
- `model` 字段会被当 HF repo 解析——传短名就试图联网下载（401），必须传
  完整本地路径（由路由层的 models 映射完成）；
- 流式先吐 `: keepalive N/8` 注释行再吐事件——SSE 合法，但 minigw 统一
  重发（注释是逐跳行为，不该穿网）；每 chunk 的 model 字段是服务器内部路径，
  翻译时统一回填客户端请求的别名；
- 错误是字符串形式 `{"error": "<str>"}`，走统一归一化。
"""
from __future__ import annotations

import json
from typing import AsyncIterator

import httpx

from minigw.sse import SSEDecoder

from .base import (GatewayError, Provider, SSE_DONE, UnifiedChatResponse,
                   chunk, new_response_id, normalize_upstream_error,
                   sse_bytes, wrap_transport_error)


class OpenAICompatProvider(Provider):
    name = "openai_compat"

    def _body(self, payload: dict, upstream_model: str, stream: bool) -> dict:
        return {**payload, "model": upstream_model, "stream": stream}

    async def chat(self, payload: dict, upstream_model: str) -> dict:
        alias = payload.get("model", upstream_model)
        try:
            resp = await self.client.post("/v1/chat/completions",
                                          json=self._body(payload, upstream_model, False))
        except httpx.HTTPError as exc:
            raise wrap_transport_error(self.name, exc) from exc
        if resp.status_code >= 400:
            raise normalize_upstream_error(self.name, resp.status_code, resp.text,
                                           resp.headers.get("retry-after"))
        data = resp.json()
        data["model"] = alias  # 不向客户端泄露服务器内部路径
        result = UnifiedChatResponse.model_validate(data).model_dump()
        # tool_calls 不在 UnifiedMessage schema 内——手动透传
        for ch in result.get("choices", []):
            orig_tc = data.get("choices", [{}])[ch.get("index", 0)].get("message", {}).get("tool_calls")
            if orig_tc:
                ch["message"]["tool_calls"] = orig_tc
        return result

    async def stream(self, payload: dict, upstream_model: str) -> AsyncIterator[bytes]:
        rid = new_response_id("ml")
        alias = payload.get("model", upstream_model)
        try:
            req = self.client.build_request(
                "POST", "/v1/chat/completions",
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
            saw_done = False
            try:
                seen_role = False
                async for raw in resp.aiter_bytes():
                    for ev in dec.feed(raw):
                        if ev["data"] == "[DONE]":
                            saw_done = True
                            yield SSE_DONE
                            return
                        data = json.loads(ev["data"])
                        data["model"] = alias
                        choice = (data.get("choices") or [{}])[0]
                        delta = choice.get("delta") or {}
                        if not seen_role and delta.get("role"):
                            seen_role = True
                            yield sse_bytes(chunk(alias, rid, delta={"role": delta["role"]}))
                        if delta.get("reasoning"):
                            yield sse_bytes(chunk(alias, rid, delta={"reasoning": delta["reasoning"]}))
                        if delta.get("tool_calls"):
                            yield sse_bytes(chunk(alias, rid, delta={"tool_calls": delta["tool_calls"]}))
                        if delta.get("content"):
                            yield sse_bytes(chunk(alias, rid, delta={"content": delta["content"]}))
                        if choice.get("finish_reason"):
                            yield sse_bytes(chunk(alias, rid, delta={},
                                                  finish=choice["finish_reason"]))
                            yield SSE_DONE
                            return
                if not saw_done:
                    # 终止标记契约：流结束却没有 [DONE] = 上游半途而废，
                    # 必须以截断错误收场而不是伪装正常（实验 07 幂等边界的依据）
                    raise GatewayError(502, "upstream_error", "upstream_truncated",
                                       "upstream stream ended without [DONE]")
                yield SSE_DONE
            finally:
                await resp.aclose()

        return gen()
