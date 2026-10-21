"""实验 13 · Continuous Batch Scheduler：连续批处理的调度器（教学版）。

连续批处理（continuous batching）与静态批（凑满一批一起算、最慢者拖累全体）
的区别：请求**随时进随时出**——每一步都由调度器决定「谁被准入 prefill、
谁在 decode、谁被抢占」。vLLM 的调度器每步做三类决策，本篇逐一实现：

    准入（admission）  waiting 队首（FCFS）若前缀块够用则入跑，建分页缓存
    解码（decode）     所有 running 各前进一步；生成完释放全部块
    抢占（preemption） 块池水位过低且队首等待超阈值 → 押后最年轻的 running
                       （释放其块，丢弃已生成 token，回 waiting 等重算 recompute）

调度器对模型只假设一个接口：`forward(tokens, cache) → (logits, cache)`
——真模型（实验 05-12 的 minivll）与 MockModel（实验 13 的调度模拟）
可以互换；调度的正确性（无死锁/无饿死/时间线）与模型无关。

公平策略（防饿死）：准入永远 FCFS（最老优先），因此最老请求只需等
「块池腾出它的前缀空间」；块池紧张时押后最年轻者腾块——最老者等待
时间有界（验收 ① 的饿死断言）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .block_manager import BlockManager, PagedKVCache

WAITING, RUNNING, FINISHED = "waiting", "running", "finished"


@dataclass
class Request:
    """一个生成请求的生命周期记录（等待/抢占/完成全部留痕）。"""

    rid: int
    prompt: list[int]
    max_new: int
    arrival: int                            # 逻辑步（到达时刻）
    state: str = WAITING
    generated: list[int] = field(default_factory=list)
    cache: PagedKVCache | None = None
    first_run_step: int | None = None       # 首次被准入（等待结束）
    finish_step: int | None = None
    preemptions: int = 0

    @property
    def wait_steps(self) -> int | None:
        return None if self.first_run_step is None else self.first_run_step - self.arrival

    @property
    def prompt_blocks(self) -> int:
        return -(-len(self.prompt) // 16)   # ceil（与 PagedKVCache 对账用）


@dataclass
class ScheduleReport:
    n_requests: int = 0
    finished: int = 0
    steps: int = 0
    preemptions: int = 0
    max_wait_steps: int = 0
    timeline: list[tuple[int, int, int, int]] = field(default_factory=list)
    # timeline 条目 = (步, running 数, waiting 数, 空闲块数)


class ContinuousBatcher:
    """连续批处理调度器：FCFS 准入 + 水位抢占 + recompute 恢复。"""

    def __init__(self, model, pool_blocks: int, cache_spec: tuple = (4, 8, 128),
                 cache_dtype: torch.dtype = torch.float32,
                 cache_device: str | torch.device = "cpu",
                 max_running: int = 32, preempt_free_below: int = 4,
                 starvation_steps: int = 600) -> None:
        """
        cache_spec: (n_layers, n_kv_heads, head_dim)——调度器据此自建缓存工厂。
        preempt_free_below: 空闲块低于此水位且有 waiting 时触发抢占。
        starvation_steps: 队首等待超过此步数 → 强制抢到能准入为止（防饿死）。
        """
        self.model = model
        self.cache_spec = cache_spec
        self.cache_dtype, self.cache_device = cache_dtype, cache_device
        self.manager = BlockManager(pool_blocks)

        def cache_factory() -> PagedKVCache:
            n_layers, n_kv, hd = cache_spec
            return PagedKVCache(n_layers, self.manager, n_kv, hd,
                                dtype=self.cache_dtype, device=self.cache_device)
        self.cache_factory = cache_factory
        self.max_running = max_running
        self.preempt_free_below = preempt_free_below
        self.starvation_steps = starvation_steps
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.preemptions = 0
        self.timeline: list[tuple[int, int, int, int]] = []
        self.now = 0

    def submit(self, prompt: list[int], max_new: int, arrival: int | None = None) -> Request:
        arrival = self.now if arrival is None else arrival
        req = Request(rid=len(self.waiting) + len(self.running) + len(self.finished) + 1,
                      prompt=list(prompt), max_new=max_new, arrival=arrival)
        self.waiting.append(req)
        return req

    # ---- 准入与抢占 ----------------------------------------------------------
    def _admit(self) -> None:
        """FCFS 准入：队首请求的前缀块够用且未达 max_running → 入跑。

        同批多准入时用 reserved 累计预留——准入检查必须看「扣除本批已
        准入者之后的余量」，否则两个一起进来会把池挤爆（首跑 bug）。"""
        self.waiting.sort(key=lambda r: (r.arrival, r.rid))
        reserved = 0
        while self.waiting and len(self.running) + len(self._admitted_now) < self.max_running:
            head = self.waiting[0]
            need = head.prompt_blocks
            free_after_reserve = self.manager.n_free - reserved
            waited = self.now - head.arrival
            forced = waited > self.starvation_steps
            if free_after_reserve < need and not (forced and len(self.running) > 1):
                break
            while free_after_reserve - reserved < need and len(self.running) > 1:
                self._preempt_youngest()
                free_after_reserve = self.manager.n_free - reserved
            if self.manager.n_free - reserved < need:
                break
            head = self.waiting.pop(0)
            head.state = RUNNING
            head.first_run_step = self.now
            self._admitted_now.append(head)
            reserved += need

    def _preempt_youngest(self) -> None:
        """押后最年轻的 running：释放块、丢弃已生成 token（recompute 重来）。"""
        if not self.running:
            return
        victim = max(self.running, key=lambda r: (r.arrival, r.rid))
        self.running.remove(victim)
        victim.cache.reset()                     # 块全部归还（引用计数归零回收）
        victim.cache = None
        victim.generated = []                    # recompute：已生成 token 丢弃
        victim.state = WAITING
        victim.preemptions += 1
        self.preemptions += 1
        self.waiting.append(victim)

    # ---- 主循环 ---------------------------------------------------------------
    def run(self, max_steps: int = 20_000) -> ScheduleReport:
        """推进到全部完成或步数耗尽。返回 ScheduleReport。"""
        t0 = time.perf_counter()
        steps = 0
        while self.waiting or self.running:
            steps += 1
            self.now += 1
            if steps > max_steps:
                break                            # 死锁防护：如实按未完成汇报
            self._admitted_now: list[Request] = []
            self._admit()
            # prefill：本步新准入者各算一次整段 prompt（建缓存）
            pending = list(self._admitted_now)
            self._admitted_now = []
            while pending:
                req = pending.pop(0)
                req.cache = self.cache_factory()
                try:
                    logits, req.cache = self.model.forward(req.prompt, req.cache)
                except MemoryError:
                    # 预留不足的最后防线：整缓存归还（半写状态必须整体丢弃），
                    # 请求回队首，本批未 prefill 的全部退回——下步重试
                    req.cache.reset()
                    req.cache = None
                    req.state = WAITING
                    for r in reversed([req] + pending):
                        r.state = WAITING
                        r.cache = None
                        self.waiting.insert(0, r)
                    pending = []
                    break
                self.running.append(req)
                nxt = int(logits[0, -1].argmax())
                req.generated.append(nxt)
                req.state = RUNNING
            # decode：所有 running 各前进一步（生成完的当场释放；块耗尽者押后）
            still = []
            for req in self.running:
                if len(req.generated) >= req.max_new:
                    req.state = FINISHED
                    req.finish_step = self.now
                    req.cache.reset()
                    self.finished.append(req)
                    continue
                try:
                    logits, req.cache = self.model.forward([req.generated[-1]], req.cache)
                except MemoryError:          # 块池耗尽：押后自己，等重算
                    req.cache.reset()
                    req.cache = None
                    req.generated = []
                    req.state = WAITING
                    req.preemptions += 1
                    self.preemptions += 1
                    self.waiting.append(req)
                    continue                 # 不进 still——本步被押后
                req.generated.append(int(logits[0, -1].argmax()))
                still.append(req)
            self.running = still
            self.timeline.append((self.now, len(self.running), len(self.waiting),
                                  self.manager.n_free))
        report = ScheduleReport(n_requests=len(self.finished) + len(self.waiting) + len(self.running),
                                finished=len(self.finished), steps=steps,
                                preemptions=self.preemptions,
                                max_wait_steps=max((r.wait_steps or 0) for r in self.finished) if self.finished else 0,
                                timeline=self.timeline)
        report.elapsed_s = time.perf_counter() - t0
        self.report = report
        return report
