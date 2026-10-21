"""实验 08 · Prefix KV 复用：相同前缀的第二次请求，只算新增部分。

依据是因果注意力的代数事实：token i 的 K/V 只依赖 token ≤ i——所以一段
公共前缀（长 system prompt）的 KV 算过一次就永远有效，后续请求直接继承，
只前向计算各自新增的后缀。这是 vLLM automatic prefix caching 的朴素版
（token 级精确匹配；跨请求的块级共享与 CoW 是实验 12 的事，这里不提前做）。

工作方式（单槽位，最近一条前缀）：
    pc = PrefixCache(model)
    logits, cache = pc.prefill(ids_a)   # 首请求：全量前向，存储其 KV
    logits, cache = pc.prefill(ids_b)   # 次请求：命中 common(a,b)，只算后缀
    pc.report()                         # 命中率 / 复用 token 数

收敛规则：每次请求后，stored 收缩到「旧前缀与新请求的公共前缀」——请求 A
(SYS+qA) 之后来 B (SYS+qB)，A 不是 B 的前缀，但它们的公共部分 SYS 的 KV
依然有效（因果性保证），stored 自动收敛到 SYS，B 的下一次同类请求继续命中。
"""
from __future__ import annotations

import time

import torch

from .cache import KVCache
from .model import Model


class PrefixCache:
    """单槽位前缀缓存：存一条 token 前缀 + 它的逐层 KV。"""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.prefix_ids: list[int] | None = None
        self.pairs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.n_requests = 0
        self.n_hits = 0
        self.reused_tokens = 0          # 累计省掉的 prefill token 数

    # ---- 查询与存储 --------------------------------------------------------
    def lookup(self, ids: list[int]) -> int:
        """返回可复用的前缀长度（0 = 未命中）。"""
        if not self.prefix_ids:
            return 0
        n = 0
        for a, b in zip(self.prefix_ids, ids):
            if a != b:
                break
            n += 1
        # 命中也不能整个吃掉：至少要留 1 个 token 给本次前向（否则没有 logits）
        return min(n, max(len(ids) - 1, 0))

    def observe(self, ids: list[int]) -> None:
        """请求结束后调用：stored 收缩到与本次 prompt 的公共前缀。"""
        if self.prefix_ids is None:
            return
        n = self._common_len(self.prefix_ids, ids)
        self._truncate(n)

    @staticmethod
    def _common_len(a: list[int], b: list[int]) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def _truncate(self, n: int) -> None:
        self.prefix_ids = self.prefix_ids[:n]
        if n == 0:
            self.pairs = None
            return
        self.pairs = [(k[:, :, :n], v[:, :, :n]) for k, v in self.pairs]

    # ---- 主路径 ------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, ids: list[int]):
        """带前缀复用的 prefill。返回 (logits, working_cache, info)。"""
        self.n_requests += 1
        hit = self.lookup(ids)
        if hit > 0 and self.pairs is not None:
            working = KVCache(len(self.model.layers))
            for i, (k, v) in enumerate(self.pairs):
                # 切片必须 contiguous：MPS 上对非连续 view 做 cat 会走慢路径
                # （实测 17-token 余段前向被拖到 181ms）
                working.update(i, k[:, :, :hit].contiguous(), v[:, :, :hit].contiguous())
            t0 = time.perf_counter()
            logits, working = self.model.forward(ids[hit:], working)
            prefill_s = time.perf_counter() - t0
            self.n_hits += 1
            self.reused_tokens += hit
        else:
            hit = 0
            working = KVCache(len(self.model.layers))
            t0 = time.perf_counter()
            logits, working = self.model.forward(ids, working)
            prefill_s = time.perf_counter() - t0
        # 存储本次 KV（decode 追加会 cat 出新张量，不会污染这里的引用）
        self.prefix_ids = list(ids)
        self.pairs = [working.get(i) for i in range(len(self.model.layers))]
        # 收敛到与自身一致（全量保存）；真正的收缩发生在下一次 observe(新请求)
        info = {"hit": hit, "prefill_s": prefill_s,
                "computed": len(ids) - hit}
        return logits, working, info

    def report(self) -> dict:
        return {"requests": self.n_requests, "hits": self.n_hits,
                "reused_tokens": self.reused_tokens,
                "stored_prefix": len(self.prefix_ids) if self.prefix_ids else 0}


@torch.no_grad()
def greedy_with_prefix(model: Model, pc: PrefixCache, ids: list[int],
                       max_new_tokens: int = 60, im_end_ids: set[int] | None = None
                       ) -> tuple[list[int], dict]:
    """前缀复用版贪心生成：prefill 走 pc，decode 与实验 07 同款。"""
    logits, cache, info = pc.prefill(ids)
    pc.observe(ids)
    stops = im_end_ids or set()
    out: list[int] = []
    nxt = int(logits[0, -1].argmax())
    for _ in range(max_new_tokens):
        if nxt in stops:
            break
        out.append(nxt)
        logits, cache = model.forward([nxt], cache)
        nxt = int(logits[0, -1].argmax())
    info["tokens"] = len(out)
    return out, info
