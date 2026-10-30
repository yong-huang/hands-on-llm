"""三态熔断器（gateway 实验 08）：closed → open → half-open → closed。

每部署一个独立熔断器（按 alias 分账）。状态机：
- closed：滑动窗口（按请求数）内错误率 ≥ 阈值 → open（记录开启时刻）；
- open：所有请求快速失败（不触上游），open_seconds 到期 → half_open；
- half_open：只放行 1 个探测请求（并发下其余照常快速失败）；探测成功 →
  closed 并清零窗口，探测失败 → 回到 open 重新计时。

asyncio.Lock 保护全部状态迁移——检查与转移必须是原子的，否则并发下会有
多个探测同时溜进 half_open（验收 ③ 的「探测恰为 1」就是这条纪律的断言）。
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class BreakerState:
    name: str = "closed"
    window: deque = field(default_factory=deque)   # (timestamp, success) 环形窗口
    opened_at: float = 0.0
    probing: bool = False                           # half_open 的探测占用位
    last_transition: float = field(default_factory=time.time)


class CircuitBreaker:
    def __init__(self, window: int = 20, error_threshold: float = 0.5,
                 open_seconds: float = 5.0):
        self.window_size = window
        self.error_threshold = error_threshold
        self.open_seconds = open_seconds
        self._breakers: dict[str, BreakerState] = {}
        self._lock = asyncio.Lock()

    def _get(self, alias: str) -> BreakerState:
        return self._breakers.setdefault(alias, BreakerState())

    def _error_rate(self, st: BreakerState) -> float:
        if not st.window:
            return 0.0
        failures = sum(1 for _, ok in st.window if not ok)
        return failures / len(st.window)

    async def allows(self, alias: str) -> bool:
        """请求准入判定；同时完成 open → half_open 的到期迁移（原子）。"""
        async with self._lock:
            st = self._get(alias)
            now = time.time()
            if st.name == "open" and now - st.opened_at >= self.open_seconds:
                st.name = "half_open"
                st.probing = False
                st.last_transition = now
            if st.name == "open":
                return False
            if st.name == "half_open":
                if st.probing:
                    return False  # 探测位已被占用，其余请求快速失败
                st.probing = True
                return True
            return True  # closed

    async def record(self, alias: str, success: bool) -> None:
        """请求完成后的结果记账（成功/失败以 5xx 与传输错误为界）。"""
        async with self._lock:
            st = self._get(alias)
            now = time.time()
            if st.name == "half_open":
                st.probing = False
                if success:
                    st.name = "closed"
                    st.window.clear()
                    st.last_transition = now
                else:
                    st.name = "open"
                    st.opened_at = now
                    st.last_transition = now
                return
            if st.name != "closed":
                return
            st.window.append((now, success))
            while len(st.window) > self.window_size:
                st.window.popleft()
            if len(st.window) == self.window_size \
                    and self._error_rate(st) >= self.error_threshold:
                st.name = "open"
                st.opened_at = now
                st.last_transition = now

    def snapshot(self) -> dict:
        return {alias: {"state": st.name, "error_rate": round(self._error_rate(st), 2),
                        "probing": st.probing}
                for alias, st in self._breakers.items()}
