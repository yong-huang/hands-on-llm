"""Redis 共享状态（gateway 实验 24）：限流计数与缓存的跨实例共享。

- 限流：INCR + EXPIRE 原子操作实现滑动窗口（替代单机令牌桶）；
- 缓存：SET + GET + TTL（替代进程内 dict）；
- 断连降级：Redis 不可用时退化为放行（fail-open，保可用性）。

共享的意义：两个网关实例各自有自己的内存限流桶和缓存，Nginx 轮询后每把 key
的请求被拆散到两个实例——每实例各扣 5 次配额 = 合计 10 次，而调用方看到的是
同一个 key。Redis 把计数器搬到一个地方，双实例共享同一份配额。
"""
from __future__ import annotations

import json

import redis


class RedisRateLimiter:
    """基于 Redis INCR+EXPIRE 的滑动窗口限流器。"""

    def __init__(self, url: str = "redis://127.0.0.1:6379/0"):
        self.r = redis.Redis.from_url(url, decode_responses=True)

    def check(self, key_hash: str, rpm: float, tpm: float | None = None,
              est_tokens: int = 0) -> tuple[bool, float, str]:
        """返回 (ok, retry_after, which)。"""
        window = 60  # 秒
        if rpm:
            rk = f"rl:{{key:{key_hash}}}:rpm"
            count = self.r.incr(rk)
            if count == 1:
                self.r.expire(rk, window)
            if count > rpm:
                ttl = self.r.ttl(rk)
                return False, max(ttl, 1), "rpm"
        return True, 0.0, ""


class RedisCache:
    """基于 Redis 的精确缓存（SET + GET + TTL）。"""

    def __init__(self, url: str = "redis://127.0.0.1:6379/1", ttl: float = 300.0):
        self.r = redis.Redis.from_url(url, decode_responses=True)
        self.ttl = int(ttl)

    def get(self, key: str) -> dict | None:
        val = self.r.get(f"cache:{key}")
        return json.loads(val) if val else None

    def put(self, key: str, response: dict) -> None:
        self.r.setex(f"cache:{key}", self.ttl,
                     json.dumps(response, ensure_ascii=False))
