"""精确缓存（gateway 实验 14）：确定性请求的响应级缓存。

缓存键：model + messages + max_tokens 的规范化 JSON 哈希。只有 temperature==0
（确定性输出）的请求可缓存——temp>0 的两次调用本该不同，缓存它们是语义错误
（除非显式 x-force-cache，调试用）。

命中行为：
- 非流式命中：直接回缓存的 JSON；
- 流式命中：把缓存的响应包装成合成 SSE 流（伪流式回放）——客户端拿到的仍是
  合法的 OpenAI chunk 流（role → content → finish → [DONE]）。

TTL 过期即 miss（惰性删除：读到过期的顺手清掉）。缓存层在限流之后、上游之前
——429 的请求不该消耗缓存写入，命中也不该再被限流（命中是零成本响应）。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time


def normalize_key(payload: dict) -> str | None:
    """确定性请求 → 缓存键；非确定性（temp>0）→ None（不缓存）。"""
    if payload.get("temperature", 1) not in (0, None):
        return None
    canonical = json.dumps(
        {"model": payload.get("model"),
         "messages": payload.get("messages", []),
         "max_tokens": payload.get("max_tokens")},
        sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


class ExactCache:
    def __init__(self, ttl: float = 300.0, max_items: int = 1024):
        self.ttl = ttl
        self.max_items = max_items
        self._store: dict[str, tuple[float, dict]] = {}
        self._lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0

    async def get(self, key: str) -> dict | None:
        async with self._lock:
            item = self._store.get(key)
            if item is None:
                self.misses += 1
                return None
            expires_at, resp = item
            if time.monotonic() > expires_at:
                del self._store[key]  # 惰性过期
                self.misses += 1
                return None
            self.hits += 1
            return json.loads(json.dumps(resp))  # 深拷贝，防调用方改缓存

    async def put(self, key: str, response: dict) -> None:
        async with self._lock:
            if len(self._store) >= self.max_items:
                # 简单续期淘汰：清掉最早过期的 1/4（LRU 的粗近似，量级正确即可）
                oldest = sorted(self._store.items(), key=lambda kv: kv[1][0])
                for k, _ in oldest[: self.max_items // 4]:
                    del self._store[k]
            self._store[key] = (time.monotonic() + self.ttl,
                                json.loads(json.dumps(response)))

    def snapshot(self) -> dict:
        return {"items": len(self._store), "hits": self.hits, "misses": self.misses}


def synth_stream_from_response(response: dict, model: str) -> bytes:
    """缓存命中时的伪流式回放：完整响应包成一条合法的 OpenAI chunk 流。"""
    choice = response["choices"][0]
    content = choice["message"].get("content", "")
    finish = choice.get("finish_reason", "stop")
    rid = response.get("id", "chatcmpl-cache")
    created = response.get("created", int(time.time()))
    out = []

    def chunk(delta: dict, fin: str | None) -> bytes:
        return (json.dumps({"id": rid, "object": "chat.completion.chunk",
                            "created": created, "model": model,
                            "choices": [{"index": 0, "delta": delta,
                                         "finish_reason": fin}]},
                           ensure_ascii=False) + "\n\n").encode()

    out.append(b"data: " + chunk({"role": "assistant"}, None))
    if content:
        out.append(b"data: " + chunk({"content": content}, None))
    out.append(b"data: " + chunk({}, finish))
    out.append(b"data: [DONE]\n\n")
    return b"".join(out)
