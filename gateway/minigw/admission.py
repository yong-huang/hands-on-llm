"""并发控制与优先级排队（gateway 实验 10）：部署级信号量 + PriorityQueue 准入。

两层结构：
- 每部署一个 asyncio.Semaphore（容量 = 并发上限）：请求持票进入，完成后归还；
  上游的并发位（llama-server 的 slot、mlx 的单流）从此不被打爆；
- 网关级 PriorityQueue：上游忙时请求在网关内排队（而非堆在上游）——优先级
  来自请求头 x-priority（high/normal/low），aging（等得越久优先级渐增）防饿死。

背压两模式：queue（排队等待，配 queue_timeout）与 fail（立即 503 + Retry-After）。
与 engine 线调度器（实验 13）的层次差异：那边管「批里是谁」，这边管「谁能到门前」。
"""
from __future__ import annotations

import asyncio
import itertools
import time

PRIORITY_BASE = {"high": 0, "normal": 1000, "low": 2000}
AGING_RATE = 100.0          # 每等待 1 秒，优先级序号前移 100（normal 约 10s 追平 high）
QUEUE_TIMEOUT_DEFAULT = 30.0


class AdmissionError(Exception):
    def __init__(self, retry_after: float):
        super().__init__("queue full")
        self.retry_after = retry_after


class AdmissionGate:
    """per-deployment 信号量 + 网关级优先级队列（异步上下文管理器协议）。"""

    def __init__(self, concurrency: int = 2, queue_mode: str = "queue",
                 queue_size: int = 64, queue_timeout: float = QUEUE_TIMEOUT_DEFAULT,
                 aging_rate: float = AGING_RATE):
        self.concurrency = concurrency
        self.queue_mode = queue_mode          # queue | fail
        self.queue_size = queue_size
        self.queue_timeout = queue_timeout
        self.aging_rate = aging_rate
        self._arrival = itertools.count()
        self._sems: dict[str, asyncio.Semaphore] = {}
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)
        self._wake: dict[str, asyncio.Event] = {}

    def _sem(self, alias: str) -> asyncio.Semaphore:
        return self._sems.setdefault(alias, asyncio.Semaphore(self.concurrency))

    async def acquire(self, alias: str, priority: str) -> float:
        """拿到部署的并发票；忙则排队（带 aging），返回排队秒数。

        fail 模式或队列满：抛 AdmissionError(retry_after)。
        """
        t0 = time.monotonic()
        sem = self._sem(alias)
        # 快路径要求队列也空：否则后来者会插到已排队者前面（aging 失效）
        if sem._value > 0 and self._queue.empty():
            await sem.acquire()
            return 0.0
        if self.queue_mode == "fail":
            raise AdmissionError(retry_after=1.0)

        # 排队：优先级序号 = 基准 - aging（钳 0）；数值小者先出队。
        # arrival 序号是 tie-break 的关键：stable sort 记不住「原始到达顺序」——
        # 衰减期间 low 会被 sort 沉到队尾，seq 归 0 的 tie 若无 arrival 破平，
        # low 永远排在同为 0 的 high 之后（实验 10 实测的饿死根因）。
        base = PRIORITY_BASE.get(priority, 1000)
        entry = {"seq": base, "event": asyncio.Event(),
                 "arrival": next(self._arrival)}
        try:
            self._queue.put_nowait(entry)
        except asyncio.QueueFull:
            raise AdmissionError(retry_after=2.0) from None

        deadline = t0 + self.queue_timeout
        while True:
            waited = time.monotonic() - t0
            # aging 的语义：序号向最优优先级（0）收敛并钳在 0——high 恒 0，
            # low 衰减穿 0 后即反超一切「新到」的请求；同优先级保持先来先服务。
            # 若全员同速率无下限，相对顺序永不变，aging 只是徒劳的绝对值游戏。
            entry["seq"] = max(0, base - waited * self.aging_rate)
            if entry["event"].is_set():
                await sem.acquire()
                return waited
            if time.monotonic() > deadline:
                # 超时前把自己从队列里摘掉（懒摘除：出队时跳过已放弃的条目）
                entry["abandoned"] = True
                raise AdmissionError(retry_after=1.0)
            try:
                await asyncio.wait_for(entry["event"].wait(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

    async def release(self, alias: str) -> None:
        """归还并发票，并唤醒队列头部的下一个请求（跳过已放弃条目）。"""
        self._sem(alias).release()
        while not self._queue.empty():
            entry = self._queue.get_nowait()
            if entry.get("abandoned"):
                continue
            # 出队瞬间重算序号（aging 生效），取最小者放行——重插其余
            batch = [entry]
            while not self._queue.empty():
                batch.append(self._queue.get_nowait())
            batch.sort(key=lambda e: (e["seq"], e["arrival"]))
            winner = batch[0]
            for e in batch[1:]:
                self._queue.put_nowait(e)
            if not winner.get("abandoned"):
                winner["event"].set()
            return
