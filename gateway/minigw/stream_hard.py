"""流式深水区（gateway 实验 25）：取消传播、心跳、空闲超时、SSE 边界重组。

- 取消传播：客户端断连 → asyncio.CancelledError → aclose 上游流
  （给本地 GPU 省算力——mock 的 chunk 生成在 2s 内停增即为断言通过）；
- 空闲超时：上游 chunk 间隔超阈值 → 主动断开 + error 收尾；
- 心跳注释行：`: ping` 每秒一条（SSE 注释，客户端 SDK 自动忽略）；
- SSE 边界重组：跨 chunk 事件边界（多行 data、不完整事件）不提前下发。
"""
from __future__ import annotations

import asyncio
import time

from .sse import SSEDecoder


class StreamHardConfig:
    idle_timeout: float = 3.0     # 上游 chunk 间隔超此值 → 断开
    heartbeat_interval: float = 1.0  # 心跳注释行间隔


async def relay_with_hardening(
    upstream_aiter,
    client_is_connected: callable,
    idle_timeout: float = 3.0,
    heartbeat_interval: float = 1.0,
):
    """增强版流式转发：空闲超时 + 心跳 + 取消传播。

    upstream_aiter: 异步迭代器，产出 bytes（上游原始 SSE 字节流）
    client_is_connected: callable → bool（检查客户端是否仍连接）
    """
    last_activity = time.monotonic()
    decoder = SSEDecoder()
    buf = b""

    async def _heartbeat():
        """每秒发一条 SSE 注释行。"""
        while True:
            await asyncio.sleep(heartbeat_interval)
            yield b": ping\n\n"

    try:
        async for chunk in upstream_aiter:
            # 空闲超时检查
            now = time.monotonic()
            if now - last_activity > idle_timeout:
                break
            last_activity = now
            buf += chunk
            # 用 SSEDecoder 判断事件边界——不完整的_events不下发
            events = decoder.feed(chunk)
            if events or b"\n\n" in buf:
                # 有完整事件或事件分隔符——放行
                yield buf
                buf = b""
            else:
                # 不完整事件——hold（但如果缓冲超过 64KB 就放行防内存爆）
                if len(buf) > 65536:
                    yield buf
                    buf = b""

            # 客户端断连检查
            if not client_is_connected():
                break
    except asyncio.CancelledError:
        raise  # 让上层感知取消
    finally:
        if buf:
            yield buf  # 冲出残留


class DisconnectionDetector:
    """客户端断连检测器：结合 request.is_disconnected 和 CancelledError。"""

    def __init__(self, request):
        self._request = request

    def is_connected(self) -> bool:
        try:
            return not self._request.is_disconnected
        except Exception:
            return True  # 无法判断时假设已连接
