"""实验 14 · ModelRunner：padding-free varlen 批前向。

把 B 个请求的「下一步」拼成**一次**前向。可行性的根据：Transformer 的
逐行算子（RMSNorm、SwiGLU、投影、lm_head）对每行独立——行与行拼在一起
数学上不变；唯一「跨界」的算子是注意力，用**块对角掩码**解决：

    把 B 条序列的 K 沿序列维拼接，query 行 i 只允许看自己那段的 key
    （其余位置 -inf）——softmax 按行归一化，别段的 -inf 权重恰为零，
    结果与逐条前向数值等价（fp32 差异 ~1e-6，来自 GEMM 形状）。

decode 步（每序列 1 个新 token）：query 拼 B 行、key 只用各自的缓存历史
（新 token 的 K 不需要参与自身注意力）；prefill（B 条不同长度的整段）：
段内因果 + 段间互不可见。两条路径共用一个 `_varlen_forward`。

与调度器（实验 13）的关系：ContinuousBatcher 决定「批里是谁」，
ModelRunner 负责「把批算出来」——实验 15 的 AsyncEngine 把两者接在一起。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .cache import KVCache
from .model import Model


class ModelRunner:
    """批量前向运行器：同模型、多请求、一次 forward。"""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.embed = model.embed
        self.layers = model.layers
        self.final_norm = model.final_norm
        self.rope = model.rope
        self.device = model.embed.device
        self.dtype = model.embed.dtype

    @staticmethod
    def _cu_seqlens(counts: list[int]) -> list[int]:
        cu = [0]
        for c in counts:
            cu.append(cu[-1] + c)
        return cu

    def _prefill_mask(self, counts: list[int], dtype: torch.dtype,
                      device: torch.device) -> torch.Tensor:
        """段间 -inf、段内因果的加性掩码 [Σn, Σn]。"""
        total = sum(counts)
        mask = torch.full((total, total), torch.finfo(dtype).min, dtype=dtype, device=device)
        start = 0
        for c in counts:
            mask[start:start + c, start:start + c] = torch.triu(
                torch.full((c, c), torch.finfo(dtype).min, dtype=dtype, device=device), 1)
            start += c
        return mask

    def _decode_mask(self, lens: list[int], dtype: torch.dtype,
                     device: torch.device) -> torch.Tensor:
        """decode 步掩码 [B, ΣL+B]：query 行 b 看自己缓存的 L_b 个 key + 自己的新 key。

        因果注意力包含自身——新 token 的 K 必须在 keys 里（漏掉它，输出就错，
        首跑教训：argmax 全变 0）。"""
        total = sum(lens) + len(lens)                   # 历史 + 各自新 key
        mask = torch.full((len(lens), total), torch.finfo(dtype).min, dtype=dtype, device=device)
        start = 0
        for b, ln in enumerate(lens):
            mask[b, start:start + ln] = 0               # 自己的历史
            mask[b, total - len(lens) + b] = 0          # 自己的新 key
            start += ln
        return mask

    @torch.no_grad()
    def _varlen_forward(self, x: torch.Tensor, caches: list[KVCache],
                        pos: torch.Tensor, counts: list[int],
                        attn_mask: torch.Tensor,
                        cached_kv: list[tuple[torch.Tensor, torch.Tensor]] | None):
        """拼接序列的 28 层前向。返回 (logits [1, Σn, vocab], caches)。"""
        model = self.model
        cu = self._cu_seqlens(counts)
        for i, layer in enumerate(self.layers):
            h = layer.input_norm(x)
            nh, nkv, hd = layer.attn.n_heads, layer.attn.n_kv, layer.attn.head_dim
            q = layer.attn.q_norm(F.linear(h, layer.attn.wq).view(1, -1, nh, hd)).transpose(1, 2)
            k = layer.attn.k_norm(F.linear(h, layer.attn.wk).view(1, -1, nkv, hd)).transpose(1, 2)
            v = F.linear(h, layer.attn.wv).view(1, -1, nkv, hd).transpose(1, 2)
            q = self.rope.apply_rotary_4d(q, pos)
            k = self.rope.apply_rotary_4d(k, pos)
            for b, cache in enumerate(caches):          # 段内 K/V 落各自的缓存
                if cached_kv is not None:
                    # KVCache.update 是替换语义（收全量）：decode 的全量 = 历史 + 新段
                    kc, vc = cached_kv[i][b]
                    kf = torch.cat((kc, k[:, :, cu[b]:cu[b + 1]]), dim=2)
                    vf = torch.cat((vc, v[:, :, cu[b]:cu[b + 1]]), dim=2)
                    cache.update(i, kf, vf)
                else:
                    cache.update(i, k[:, :, cu[b]:cu[b + 1]], v[:, :, cu[b]:cu[b + 1]])
            if cached_kv is not None:                   # decode：历史 + 各自新 key
                new_k = [k[:, :, cu[b]:cu[b + 1]] for b in range(len(caches))]
                new_v = [v[:, :, cu[b]:cu[b + 1]] for b in range(len(caches))]
                kcat = torch.cat([kv[0] for kv in cached_kv[i]] + new_k, dim=2)
                vcat = torch.cat([kv[1] for kv in cached_kv[i]] + new_v, dim=2)
            else:                                       # prefill：key 是批内新 token
                kcat, vcat = k, v
            krep = layer.attn.repeat_kv(kcat, layer.attn.n_rep)   # GQA：16Q 共享 8KV
            vrep = layer.attn.repeat_kv(vcat, layer.attn.n_rep)
            scores = torch.matmul(q, krep.transpose(-2, -1)) * layer.attn.scaling + attn_mask
            probs = torch.softmax(scores.to(torch.float32), dim=-1).to(v.dtype)
            out = torch.matmul(probs, vrep)
            out = out.transpose(1, 2).reshape(1, -1, nh * hd)
            x = x + F.linear(out, layer.attn.wo)
            x = x + layer.mlp(layer.post_norm(x))
        return F.linear(self.final_norm(x), self.embed), caches

    @torch.no_grad()
    def prefill_batch(self, ids_list: list[list[int]], max_new_hint: int = 0
                      ) -> tuple[list[torch.Tensor], list[KVCache], list[int]]:
        """B 条不同长度 prompt 的一次 varlen 前向（空缓存起步）。

        返回 (每序列 last-token logits, 各自缓存, 各序列首 token)。
        """
        device = self.device
        counts = [len(x) for x in ids_list]
        tokens = torch.tensor([t for x in ids_list for t in x],
                              dtype=torch.long, device=device)[None]
        x = self.embed[tokens]
        caches = [KVCache(len(self.layers)) for _ in ids_list]
        pos = torch.cat([torch.arange(n, device=device) for n in counts])
        mask = self._prefill_mask(counts, x.dtype, device)
        logits, caches = self._varlen_forward(x, caches, pos, counts, mask, None)
        cu = self._cu_seqlens(counts)
        outs = [logits[0, e - 1] for e in cu[1:]]           # 每序列最后一行
        first = [int(o.argmax()) for o in outs]
        return outs, caches, first

    @torch.no_grad()
    def decode_batch_logits(self, tokens: list[int],
                            caches: list[KVCache]) -> tuple[torch.Tensor, list[KVCache]]:
        """批量 decode 一步，返回 (logits [1, B, vocab], caches)——lab 与
        AsyncEngine 的采样都在这行 logits 上做。"""
        device = self.device
        lens = [c.seq_len for c in caches]
        x = self.embed[torch.tensor(tokens, dtype=torch.long, device=device)][None]
        pos = torch.tensor(lens, device=device)
        mask = self._decode_mask(lens, x.dtype, device)
        B = len(caches)
        # cached_kv[layer][b] = 第 b 个请求在第 layer 层的 (k, v) 历史
        cached_kv = [[caches[b].get(i) for b in range(B)]
                     for i in range(len(self.layers))]
        return self._varlen_forward(x, caches, pos, [1] * len(caches),
                                    mask, cached_kv)

    @torch.no_grad()
    def decode_batch(self, tokens: list[int], caches: list[KVCache]) -> list[int]:
        """批量 decode 一步：B 个新 token 的一次前向，返回 B 个 next token。"""
        logits, caches = self.decode_batch_logits(tokens, caches)
        return [int(logits[0, b].argmax()) for b in range(len(caches))]
