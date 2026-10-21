"""实验 07 · 生成循环：prefill/decode 分离计时 + 无缓存对照路径。

「生成一个回答」的完整账本：
    TTFT  （Time To First Token，首 token 延迟）= prefill 整段 prompt 的时间
    TPOT  （Time Per Output Token）= 每个 decode 步的平均耗时
    吞吐  = 1/TPOT（单请求视角）

generate_cached() 是引擎的正路（KV cache 增量，实验 04 性质兑现）；
generate_nocache() 是对照路（每步把全序列重算一遍，O(n²) 总量）——
两者同贪心参数必须逐 token 一致（验收②），耗时差就是缓存的收益（验收①）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .cache import KVCache
from .model import Model, _chat_text


@dataclass
class GenStats:
    tokens: list[int] = field(default_factory=list)
    prefill_s: float = 0.0        # prefill 耗时 = TTFT 的主要成分
    decode_s: float = 0.0         # decode 循环总耗时
    prompt_len: int = 0
    stopped_on: str = ""          # eos / max_tokens

    @property
    def ttft_s(self) -> float:
        return self.prefill_s

    @property
    def tpot_ms(self) -> float:
        return self.decode_s / max(len(self.tokens), 1) * 1e3

    @property
    def tok_per_s(self) -> float:
        return len(self.tokens) / self.decode_s if self.decode_s else 0.0


def _prepare(model: Model, tokenizer, prompt, messages, enable_thinking):
    if messages is None:
        messages = [{"role": "user", "content": prompt or "你好"}]
    return tokenizer.encode(_chat_text(messages, enable_thinking)), \
        {tokenizer.im_end_id, 151643}


def _pick(row: torch.Tensor, sampler, min_left: bool, stops: set[int]):
    """选 token：采样链（实验 06）或贪心；min_new 阶段禁用停止符（HF 同款）。"""
    if min_left:
        row = row.clone()
        for s in stops:
            row[s] = -torch.inf
    return sampler.step(row) if sampler is not None else int(row.argmax())


@torch.no_grad()
def generate_cached(model: Model, tokenizer, prompt: str | None = None,
                    messages: list[dict] | None = None, max_new_tokens: int = 100,
                    enable_thinking: bool = False, min_new_tokens: int = 0,
                    sampler=None) -> GenStats:
    """正路：prefill 一次建缓存，之后每步只算新 token。"""
    ids, stops = _prepare(model, tokenizer, prompt, messages, enable_thinking)
    st = GenStats(prompt_len=len(ids))
    cache = KVCache(len(model.layers))

    t0 = time.perf_counter()
    logits, cache = model.forward(ids, cache)
    if logits.is_mps:
        torch.mps.synchronize()
    st.prefill_s = time.perf_counter() - t0
    if sampler is not None:
        sampler.observe(ids)

    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        nxt = _pick(logits[0, -1], sampler, len(st.tokens) < min_new_tokens, stops)
        if nxt in stops:
            st.stopped_on = "eos"
            break
        st.tokens.append(nxt)
        if sampler is not None:
            sampler.observe([nxt])
        logits, cache = model.forward([nxt], cache)
    if logits.is_mps:
        torch.mps.synchronize()
    st.decode_s = time.perf_counter() - t0
    if not st.stopped_on:
        st.stopped_on = "max_tokens"
    return st


@torch.no_grad()
def generate_nocache(model: Model, tokenizer, prompt: str | None = None,
                     messages: list[dict] | None = None, max_new_tokens: int = 100,
                     enable_thinking: bool = False, min_new_tokens: int = 0,
                     sampler=None) -> GenStats:
    """对照路：每步重算全部历史（无 KV cache 的世界，总量 O(n²)）。

    贪心/同采样参数下输出必须与 cached 版逐 token 一致（实验 04 的增量
    性质保证），耗时差即缓存收益。
    """
    ids, stops = _prepare(model, tokenizer, prompt, messages, enable_thinking)
    st = GenStats(prompt_len=len(ids))
    seq = list(ids)
    t0 = time.perf_counter()
    logits, _ = model.forward(ids)                     # 首步与 cached 等价
    if logits.is_mps:
        torch.mps.synchronize()
    st.prefill_s = time.perf_counter() - t0
    if sampler is not None:
        sampler.observe(ids)

    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        nxt = _pick(logits[0, -1], sampler, len(st.tokens) < min_new_tokens, stops)
        if nxt in stops:
            st.stopped_on = "eos"
            break
        st.tokens.append(nxt)
        if sampler is not None:
            sampler.observe([nxt])
        seq.append(nxt)
        logits, _ = model.forward(seq)                 # 全量重算：这就是没有缓存的世界
    if logits.is_mps:
        torch.mps.synchronize()
    st.decode_s = time.perf_counter() - t0
    if not st.stopped_on:
        st.stopped_on = "max_tokens"
    return st
