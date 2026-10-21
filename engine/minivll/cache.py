"""实验 07 · KV Cache v1：朴素追加式逐层缓存。

实验 04 钉死的两条性质在此变成性能：旧 K/V 不因新 token 而变（缓存合法）、
新 token 拼上去就能算（增量正确）。v1 的「朴素」指内存策略——每层一对
[1, n_kv, seq, head_dim] 张量，新 token 直接 cat（实验 11 的 PagedAttention
会换掉这个策略，接口保持不变）。

内存账本（Qwen3-0.6B，bf16）：每 token = 28 层 × 2(k/v) × 8 头 × 128 维 × 2B
= 112 KB（KVCache.n_bytes 实测）。2K 上下文 ≈ 224 MB——这是 inference 线实验 09 那本账的手写版。
"""
from __future__ import annotations

import torch


class KVCache:
    """n_layers 层、每层一对 (k, v) 的追加式缓存。

    用法（配合 Model.forward）：
        cache = KVCache(model.cfg["num_hidden_layers"])
        logits, cache = model.forward(tokens, cache)   # prefill 建缓存
        logits, cache = model.forward([nxt], cache)    # decode 增量追加
    """

    def __init__(self, n_layers: int) -> None:
        self.pairs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layers

    def update(self, idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """第 idx 层写入本步的**全量** K/V（与历史的拼接已在 Attention 内完成，
        这里只负责存储——若再 cat 一次，缓存每步翻倍、内容重复，输出即错）。"""
        self.pairs[idx] = (k, v)

    def get(self, idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return self.pairs[idx] if self.pairs[idx] is not None else (None, None)

    @property
    def seq_len(self) -> int:
        """已缓存长度（任一层的 seq 维；28 层同步增长，看第 0 层即可）。"""
        return 0 if self.pairs[0] is None else self.pairs[0][0].shape[2]

    @property
    def n_bytes(self) -> int:
        return sum(k.nbytes + v.nbytes for k, v in self.pairs if k is not None)

    def reset(self) -> None:
        self.pairs = [None] * len(self.pairs)
