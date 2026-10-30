"""限流（gateway 实验 09）：RPM/TPM 双维令牌桶，per key 维度。

令牌桶语义：桶容量 = 配额值，按 refill_per_sec 匀速回填；突发允许一次打满桶，
桶空即 429（Retry-After = 等下一枚令牌的秒数）。RPM 桶每请求消耗 1 枚，
TPM 桶在发上游之前按预估值消耗——预估超容量直接拒绝（上游零调用）。

维度：每 key 一对桶（RPM+TPM），模型维度暂不拆分（注册表展开会让桶数爆炸；
per key×model 的分维度留给需要时的扩展，注解即契约）。单进程内存实现，
多实例共享迁 Redis（实验 24）。

Token 预估器：len/3 的字符启发式（中英混排的粗口径）——限流只需要「量级正确」，
不是计费（实验 12 换 Qwen 真分词器，届时账本以 usage 为准）。
"""
from __future__ import annotations

import math
import time


class TokenBucket:
    def __init__(self, capacity: float, refill_per_sec: float):
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)  # 初始满桶：允许瞬时突发
        self.last = time.monotonic()

    def try_consume(self, n: float = 1.0) -> tuple[bool, float]:
        """尝试取 n 枚令牌；(成功?, 失败时应等待的秒数)。"""
        now = time.monotonic()
        self.tokens = min(self.capacity,
                          self.tokens + (now - self.last) * self.refill_per_sec)
        self.last = now
        if self.tokens >= n:
            self.tokens -= n
            return True, 0.0
        deficit = n - self.tokens
        return False, deficit / self.refill_per_sec if self.refill_per_sec > 0 else math.inf


class RateLimiter:
    """per-key 双桶。limits 来自 keys.db 的 (rpm, tpm) 字段，None = 不限。"""

    def __init__(self) -> None:
        self._buckets: dict[tuple[str, str], TokenBucket] = {}

    def _bucket(self, key_hash: str, kind: str, limit: float) -> TokenBucket:
        bk = self._buckets.get((key_hash, kind))
        if bk is None or bk.capacity != limit:
            refill = limit / 60.0  # RPM/TPM 都是「每分钟」配额
            bk = TokenBucket(limit, refill)
            self._buckets[(key_hash, kind)] = bk
        return bk

    def check(self, key_hash: str, est_tokens: float,
              rpm: float | None, tpm: float | None) -> tuple[bool, float, str]:
        """依次消耗 TPM（先贵后贱）与 RPM；返回 (ok, retry_after, which)。"""
        if tpm:
            ok, wait = self._bucket(key_hash, "tpm", tpm).try_consume(max(est_tokens, 1.0))
            if not ok:
                return False, wait, "tpm"
        if rpm:
            ok, wait = self._bucket(key_hash, "rpm", rpm).try_consume(1.0)
            if not ok:
                # TPM 已扣的令牌退回去？不退——失败请求也花掉了预估成本，语义见 README Q3
                return False, wait, "rpm"
        return True, 0.0, ""


def estimate_tokens(messages: list[dict]) -> int:
    """字符启发式：每 3 字符 ≈ 1 token（中英混排粗口径，量级正确即可）。"""
    total = 0
    for m in messages:
        content = m.get("content", "")
        total += max(1, math.ceil(len(content) / 3))
    return total
