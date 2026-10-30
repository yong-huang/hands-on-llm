"""韧性层（gateway 实验 07）：三层超时、重试分类、退避与跨部署回退。

重试的幂等边界（本模块的核心不变量）：
- 非流式：响应未到达客户端前，失败可以重试——同一部署或回退到下一部署；
- 流式：首个字节「提交」给客户端之前，重试照常；提交之后上游断流，
  绝不重试（客户端已收到不完整的前缀），改为发一个 error 收尾事件 + [DONE]，
  让客户端明确知道流断了，而不是静默截断。

延迟策略：指数退避（base × 2^n）+ jitter，若上游带 Retry-After 则取两者较大值
——上游说等多久就等多久，退避只兜底。
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .providers.base import GatewayError

# 可重试的上游状态码：5xx 与 429；其余 4xx 是客户端的错，重试无意义
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
# 传输层可重试的 code（adapter 归一化的 GatewayError）
RETRYABLE_CODES = {"upstream_connect_error", "upstream_truncated", "llamacpp_error",
                   "ollama_error", "openai_compat_error"}


@dataclass
class RetryPolicy:
    max_attempts: int = 3          # 总尝试次数上限（含首次），每部署独立计
    base_ms: int = 100             # 指数退避基数
    max_ms: int = 2000             # 单次退避上限
    jitter_ms: int = 100           # 抖动上限，防惊群
    first_byte_ms: int = 30_000    # 流式首字节超时（三层超时的中间层）


def backoff_delay(policy: RetryPolicy, attempt: int, retry_after: str | None) -> float:
    """退避秒数：max(Retry-After, 指数退避 + jitter)。attempt 从 0 计。"""
    expo = min(policy.base_ms * (2 ** attempt), policy.max_ms) / 1000
    jitter = random.uniform(0, policy.jitter_ms / 1000)
    base = expo + jitter
    if retry_after:
        try:
            base = max(base, float(retry_after))
        except ValueError:
            pass
    return base


def classify(err: GatewayError) -> tuple[bool, float, str | None]:
    """(是否可重试, 建议等待秒数, Retry-After 原文)。"""
    retry_after = getattr(err, "retry_after", None)
    if err.upstream_status == 429:
        return True, backoff_delay(RETRY_POLICY_DEFAULT, 0, retry_after), retry_after
    if err.upstream_status in RETRYABLE_STATUS:
        return True, backoff_delay(RETRY_POLICY_DEFAULT, 0, retry_after), retry_after
    if err.code in RETRYABLE_CODES:
        return True, backoff_delay(RETRY_POLICY_DEFAULT, 0, retry_after), retry_after
    return False, 0.0, retry_after


RETRY_POLICY_DEFAULT = RetryPolicy()


async def with_resilience(
    deployments: list,
    make_attempt: Callable[[Any], Awaitable[Any]],
    policy: RetryPolicy,
    transport_errors: set[str] = RETRYABLE_CODES,
) -> tuple[Any, str | None, int]:
    """按部署顺序 × 重试次数执行 make_attempt(dep)。

    返回 (结果, fallback_from 部署别名或 None, 实际尝试次数)。
    make_attempt 内部抛 GatewayError：可重试则重试同部署，耗尽后换下一部署；
    全部失败抛最后一个 GatewayError。非流式的幂等边界天然成立（响应未出网关）。
    """
    last_err: GatewayError | None = None
    total_attempts = 0
    for idx, dep in enumerate(deployments):
        for attempt in range(policy.max_attempts):
            total_attempts += 1
            try:
                value = await make_attempt(dep)
                # 语义：从谁回退（首个失败的部署），不是回退到谁
                fallback = deployments[0].alias if idx > 0 else None
                return value, fallback, total_attempts
            except GatewayError as err:
                last_err = err
                retryable, delay, _ = classify(err)
                if not retryable:
                    break  # 客户端的错，重试无意义——直接换部署
                if attempt < policy.max_attempts - 1:
                    await asyncio.sleep(delay)
    raise last_err  # type: ignore[misc]


async def commit_stream(gen, policy: RetryPolicy) -> tuple[Any, Any]:
    """拉取流式首块作为「提交」边界；提交前的失败留给上层重试。

    返回 (首块, 余量异步迭代器)。首字节超时（三层超时的中间层）在此生效。
    """
    first = await asyncio.wait_for(gen.__anext__(), policy.first_byte_ms / 1000)
    return first, gen
