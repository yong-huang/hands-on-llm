"""localhttp.py — 回环 HTTP 客户端：一律 trust_env=False（直连）。

httpx 默认读系统代理设置，在 macOS 上连「例外列表」都不看：打到 127.0.0.1 的请求也会被送进系统代理
（本机是 127.0.0.1:7890），多一跳；并发高时代理偶尔回 502，流式的每个 chunk 也多一层转发。
基准 / 长稳 / 兼容性实验里所有回环请求都必须走这里，不要直接用 httpx.get / httpx.post。
"""
from __future__ import annotations

import httpx


def client(timeout: float = 60.0) -> httpx.Client:
    return httpx.Client(trust_env=False, timeout=timeout)


def async_client(timeout: float = 600.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(trust_env=False, timeout=timeout)


def get(url: str, timeout: float = 10.0) -> httpx.Response:
    with client(timeout) as c:
        return c.get(url)


def post(url: str, timeout: float = 60.0, **kw) -> httpx.Response:
    with client(timeout) as c:
        return c.post(url, **kw)
