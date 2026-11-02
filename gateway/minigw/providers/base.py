"""统一 Provider 契约：schema、错误归一化、抽象接口（gateway 实验 02）。

客户端永远只说 OpenAI 格式；每个 adapter 把自家上游的原生格式翻译成统一
schema，把自家上游的错误翻译成统一 error 信封。翻译表（探活实测于 2026-10-28）：

| 上游 | 端点 | finish 来源 | usage 来源 | 错误形状 |
|:---|:---|:---|:---|:---|
| ollama 原生 | POST /api/chat | done_reason | eval_count / prompt_eval_count | `{"error": "<str>"}` 裸字符串 |
| llama.cpp 原生 | POST /completion | stop_type | tokens_predicted / tokens_evaluated | `{"error": {"message": ...}}` |
| mlx_lm.server | POST /v1/chat/completions | 原生 OpenAI | 原生 OpenAI | `{"error": "<str>"}`，model 传短名会去 HF 下载报 401 |
"""
from __future__ import annotations

import abc
import json
import time
import uuid
from typing import AsyncIterator, Literal

import httpx
from pydantic import BaseModel, Field


# ---- 统一响应 schema（验收 ① 的 pydantic 校验对象）--------------------------

class UnifiedMessage(BaseModel):
    role: str = "assistant"
    content: str = ""
    reasoning: str | None = None  # 思考模型的思考文本（ollama thinking → 这里）
    tool_calls: list | None = None  # OpenAI tool_calls（实验 26 透传）


class UnifiedChoice(BaseModel):
    index: int = 0
    message: UnifiedMessage
    finish_reason: Literal["stop", "length", "tool_calls"]


class UnifiedUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class UnifiedChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str  # 统一回客户端请求的别名，不泄露上游内部命名
    choices: list[UnifiedChoice] = Field(min_length=1)
    usage: UnifiedUsage | None = None


class UnifiedError(BaseModel):
    """统一 error 信封：所有上游错误的最终形状。"""

    message: str
    type: str
    code: str


# ---- 统一错误 --------------------------------------------------------------

class GatewayError(Exception):
    def __init__(self, status: int, etype: str, code: str, message: str,
                 upstream_status: int | None = None):
        super().__init__(message)
        self.status = status              # 给客户端的状态码
        self.etype = etype
        self.code = code
        self.message = message
        self.upstream_status = upstream_status  # 上游原始状态码（重试分类依据）

    def envelope(self) -> dict:
        return {"error": UnifiedError(message=self.message, type=self.etype,
                                      code=self.code).model_dump()}


def _extract_message(body: str) -> str:
    """上游错误体五花八门：{"error": "<str>"} / {"error": {"message": ...}} / 纯文本。"""
    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return body[:300] or "(empty body)"
    if isinstance(parsed, dict) and "error" in parsed:
        err = parsed["error"]
        if isinstance(err, dict):
            return str(err.get("message", err))[:300]
        return str(err)[:300]
    return body[:300]


def normalize_upstream_error(provider: str, status: int, body: str,
                             retry_after: str | None = None) -> GatewayError:
    """HTTP 状态映射：404→404 模型不存在；4xx 语义保留；5xx/其他→502 网关背锅。
    retry_after（上游要求等待的秒数）随错误带回，供实验 07 的重试分类使用。"""
    msg = _extract_message(body)
    if status == 404:
        err = GatewayError(404, "invalid_request_error", "model_not_found", msg,
                           upstream_status=status)
    elif status in (400, 422):
        err = GatewayError(400, "invalid_request_error", "invalid_request", msg,
                           upstream_status=status)
    elif status == 429:
        err = GatewayError(429, "rate_limit_error", "upstream_rate_limited", msg,
                           upstream_status=status)
    else:
        err = GatewayError(502, "upstream_error", f"{provider}_error", msg,
                           upstream_status=status)
    err.retry_after = retry_after
    return err


def wrap_transport_error(provider: str, exc: Exception) -> GatewayError:
    if isinstance(exc, httpx.ConnectError):
        return GatewayError(502, "upstream_error", "upstream_connect_error",
                            f"{provider} unreachable: {exc}")
    if isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError)):
        return GatewayError(502, "upstream_error", "upstream_truncated",
                            f"{provider} closed mid-response: {exc}")
    return GatewayError(502, "upstream_error", f"{provider}_error",
                        f"{type(exc).__name__}: {exc}")


# ---- 公共小件 --------------------------------------------------------------

def new_response_id(prefix: str) -> str:
    return f"chatcmpl-{prefix}-{uuid.uuid4().hex[:8]}"


def now_ts() -> int:
    return int(time.time())


def sse_bytes(obj: dict) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()


SSE_DONE = b"data: [DONE]\n\n"


def chunk(model: str, rid: str, delta: dict | None = None,
          finish: str | None = None) -> dict:
    """OpenAI 流式 chunk 的统一形状。"""
    return {"id": rid, "object": "chat.completion.chunk", "created": now_ts(),
            "model": model,
            "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def finish_from_native(native: str | None, provider: str) -> str:
    """finish_reason 映射表：ollama done_reason / llama.cpp stop_type → OpenAI。"""
    table = {"stop": "stop", "eos": "stop", "word": "stop",
             "length": "length", "limit": "length"}  # limit 是 llama.cpp 的预算耗尽
    if native in table:
        return table[native]
    raise GatewayError(502, "upstream_error", f"{provider}_protocol",
                       f"unknown finish signal: {native!r}")


# ---- 抽象接口 ---------------------------------------------------------------

class Provider(abc.ABC):
    """一个上游 = 一个 adapter。客户端视角只见统一 schema。"""

    name: str = "provider"

    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        # trust_env=False：httpx 会读环境代理变量乃至 macOS 系统代理（scutil）——
        # 本地网关连 loopback 上游被系统代理截走时，死端口不会 ConnectError
        # 而是收到代理代答的 502，故障语义被吞掉（实验 02 实测坑）
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            trust_env=False,
        )

    async def aclose(self) -> None:
        await self.client.aclose()

    @abc.abstractmethod
    async def chat(self, payload: dict, upstream_model: str) -> dict:
        """非流式：返回统一 OpenAI schema dict（经 UnifiedChatResponse 校验）。"""

    @abc.abstractmethod
    def stream(self, payload: dict, upstream_model: str) -> AsyncIterator[bytes]:
        """流式：产出已经是 OpenAI chunk 格式的 SSE 字节，以 data: [DONE] 收尾。"""

    def _unify(self, model_alias: str, rid: str, content: str, finish: str,
               reasoning: str | None = None,
               usage: UnifiedUsage | None = None) -> dict:
        return UnifiedChatResponse(
            id=rid, created=now_ts(), model=model_alias,
            choices=[UnifiedChoice(message=UnifiedMessage(
                content=content, reasoning=reasoning), finish_reason=finish)],
            usage=usage,
        ).model_dump()
