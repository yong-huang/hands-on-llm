"""实验 04 · GQA Attention（朴素全矩阵版）：Qwen3 注意力子层的手写实现。

纯 torch、零 transformers。组装顺序与张量形状都与 HF 同构（「同形同序」纪律，
实验 05 的 bf16 逐位对齐依赖它——不同形状的 matmul 会走不同内核，累积顺序
不同，fp32 下无损、bf16 下就会差出几个 ulp）：

    x[1,seq,h] → F.linear 投影 → view/transpose 分头 [1,nh,seq,hd]
      → QK-Norm（RoPE 之前）→ RoPE → GQA repeat（16Q/8KV）
      → matmul scores + 因果 mask → softmax(fp32) → matmul 加权 v
      → transpose/reshape → F.linear o_proj

「朴素」：scores 是完整的 [qlen, klen] 矩阵，不分块、不做 IO 优化（实验 09）。
KV 缓存布局与 HF 一致：[1, n_kv, seq, head_dim]，沿 seq（dim 2）拼接；
缓存管理（分页/共享）是实验 11-12 的事，这里只保证拼接语义正确（实验 04 验收③）。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .layers import RMSNorm, RoPE


class Attention:
    """Qwen3 GQA 注意力（naive 全矩阵，HF 同形同序）。"""

    def __init__(self, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
                 wo: torch.Tensor, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
                 n_heads: int, n_kv_heads: int, rope: RoPE,
                 eps: float = 1e-6) -> None:
        assert n_heads % n_kv_heads == 0, "GQA 要求 Q 头数是 KV 头数的整数倍"
        self.wq, self.wk, self.wv, self.wo = wq, wk, wv, wo  # [out, in] 的 Linear 布局
        self.q_norm = RMSNorm(q_norm_w, eps)
        self.k_norm = RMSNorm(k_norm_w, eps)
        self.n_heads, self.n_kv = n_heads, n_kv_heads
        self.head_dim = rope.head_dim
        self.n_rep = n_heads // n_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.rope = rope

    def project(self, x3: torch.Tensor, position_ids: torch.Tensor):
        """x3 [1, seq, hidden] → q/k [1, nh, seq, hd]（已归一+旋转）、v [1, nkv, seq, hd]。"""
        b, seq = x3.shape[0], x3.shape[1]
        q = self.q_norm(F.linear(x3, self.wq).view(b, seq, self.n_heads, self.head_dim))
        k = self.k_norm(F.linear(x3, self.wk).view(b, seq, self.n_kv, self.head_dim))
        v = F.linear(x3, self.wv).view(b, seq, self.n_kv, self.head_dim)
        q, k = q.transpose(1, 2), k.transpose(1, 2)     # [b, heads, seq, hd]
        v = v.transpose(1, 2)
        q = self.rope.apply_rotary_4d(q, position_ids)
        k = self.rope.apply_rotary_4d(k, position_ids)
        return q, k, v

    @staticmethod
    def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """[b, nkv, seq, hd] → [b, nkv*n_rep, seq, hd]：相邻 Q 头共享同一 KV 头
        （[k0,k0,k1,k1,…]），与 HF 的 expand+reshape 语义一致。"""
        if n_rep == 1:
            return x
        return x.repeat_interleave(n_rep, dim=1)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor,
                k_past: torch.Tensor | None = None,
                v_past: torch.Tensor | None = None):
        """x 为 [seq, hidden]（对外 seq-first）或 [1, seq, hidden]。

        返回 (out 与输入同秩, k_total, v_total)，缓存 [1, n_kv, seq, hd]。
        """
        seq_first = x.dim() == 2
        x3 = x[None] if seq_first else x
        q, k, v = self.project(x3, position_ids)
        k_total = k if k_past is None else torch.cat((k_past, k), dim=2)
        v_total = v if v_past is None else torch.cat((v_past, v), dim=2)
        q_len, k_len = q.shape[2], k_total.shape[2]

        kR = self.repeat_kv(k_total, self.n_rep)        # [1, nh, klen, hd]
        vR = self.repeat_kv(v_total, self.n_rep)
        scores = torch.matmul(q, kR.transpose(-2, -1)) * self.scaling
        if q_len > 1:
            # causal 4D 加性 mask（HF 同款）：新块第 i 行只看全局位置 <= past+i
            past = 0 if k_past is None else k_past.shape[2]
            idx = torch.arange(past, past + q_len, device=q.device)[:, None]
            keys = torch.arange(k_len, device=q.device)[None, :]
            mask = torch.where(keys <= idx, 0.0, torch.finfo(torch.float32).min)
            scores = scores + mask[None, None]          # [1,1,qlen,klen] 广播
        # softmax 固定 fp32（精度纪律），输出按 v 的 dtype 收
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(v.dtype)
        out = torch.matmul(probs, vR)                   # [1, nh, qlen, hd]
        out = out.transpose(1, 2).reshape(x3.shape[0], q_len, -1)
        out = F.linear(out, self.wo)
        return (out[0] if seq_first else out), k_total, v_total

    __call__ = forward
