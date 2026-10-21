"""实验 15 · AsyncEngine：异步引擎——调度器（13）+ 批前向（14）的服务化封装。

一个后台任务（engine loop）驱动连续批处理：
    waiting 队列 →（批量 prefill）→ running 集合 →（批量 decode）→ 完成
每个请求一条 asyncio.Queue：引擎每产出一个 token id 就推一条，HTTP 层
（实验 15 的 api_server）从队列读出、增量反解码、以 SSE 推给客户端。

阻塞说明（诚实边界）：MPS 前向是阻塞调用，engine loop 里每次 forward 后
`await asyncio.sleep(0)` 让出事件循环——HTTP 连接的接受与 SSE 推送在两次
forward 之间进行，单进程内足够本实验的并发规模。
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import torch

from .cache import KVCache
from .model import Model
from .model_runner import ModelRunner


@dataclass
class Generation:
    """一个进行中的生成：请求 + 它的队列 + 状态。"""

    rid: int
    prompt_ids: list[int]
    max_new: int
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    ids: list[int] = field(default_factory=list)
    cache: KVCache | None = None
    finished: bool = False
    stop_reason: str = ""

    def first_run(self) -> bool:
        return self.cache is None


class AsyncEngine:
    """连续批处理异步引擎：submit → stream（token id 流）。"""

    def __init__(self, model: Model, max_batch: int = 8,
                 eos_ids: tuple[int, ...] = (151645, 151643)) -> None:
        self.model = model
        self.runner = ModelRunner(model)
        self.max_batch = max_batch
        self.eos = set(eos_ids)
        self.waiting: list[Generation] = []
        self.running: list[Generation] = []
        self.wakeup = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._stop = False
        self.rid_counter = 0
        self.n_batches = 0                      # 计数：prefill / decode 各执行次数

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop = True
        self.wakeup.set()
        if self._task:
            await self._task

    async def submit(self, prompt_ids: list[int], max_new: int = 64) -> Generation:
        gen = Generation(rid=self.rid_counter, prompt_ids=list(prompt_ids),
                         max_new=max_new)
        self.rid_counter += 1
        self.waiting.append(gen)
        self.wakeup.set()
        return gen

    @torch.no_grad()
    async def _loop(self) -> None:
        try:
            await self._loop_body()
        except Exception:
            import traceback
            traceback.print_exc()
            raise

    async def _loop_body(self) -> None:
        while not self._stop:
            if not self.waiting and not self.running:
                self.wakeup.clear()
                await self.wakeup.wait()
                continue
            # 1) 批量准入：waiting 里的全部（≤ max_batch 余量）一次 varlen prefill
            while self.waiting and len(self.running) < self.max_batch:
                batch = self.waiting[: self.max_batch - len(self.running)]
                self.waiting = self.waiting[len(batch):]
                prompts = [g.prompt_ids for g in batch]
                outs, caches, firsts = self.runner.prefill_batch(prompts)
                for g, cache, lg in zip(batch, caches, outs):
                    g.cache = cache
                    self.running.append(g)
                    nxt = int(lg.argmax())
                    self._emit(g, nxt)
                self.n_batches += 1
                await asyncio.sleep(0)
            # 2) 批量 decode：所有 running 各前进一步
            if self.running:
                tokens = [g.ids[-1] for g in self.running]
                lg, caches = self.runner.decode_batch_logits(tokens, [g.cache for g in self.running])
                for b, g in enumerate(self.running):
                    g.cache = caches[b]
                finished_now = []
                for b, g in enumerate(self.running):
                    nxt = int(lg[0, b].argmax())
                    if nxt in self.eos or len(g.ids) - len(g.prompt_ids) >= g.max_new:
                        g.finished = True
                        g.stop_reason = "eos" if nxt in self.eos else "max_new"
                        finished_now.append(g)
                    else:
                        self._emit(g, nxt)
                for g in finished_now:
                    self.running.remove(g)
                    g.queue.put_nowait(None)
                self.n_batches += 1
                await asyncio.sleep(0)

    def _emit(self, g: Generation, token: int) -> None:
        g.ids.append(token)
        g.queue.put_nowait(token)
        if token in self.eos:
            g.finished = True
            g.stop_reason = "eos"
            g.queue.put_nowait(None)

    async def stream(self, prompt_ids: list[int], max_new: int = 64):
        """提交并异步迭代 token id 流（None 结束）。"""
        g = await self.submit(prompt_ids, max_new)
        while True:
            item = await g.queue.get()
            if item is None:
                break
            yield item
