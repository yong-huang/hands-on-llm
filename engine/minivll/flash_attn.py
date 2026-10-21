"""实验 09 · 分块 Attention（FlashAttention 思想，教学版）。

问题：朴素注意力的 scores 是完整的 [头数, seq, seq] 矩阵——8K 上下文、
16 头、fp32 就是 4.3 GB，softmax 再造一份同大的。FlashAttention 的洞察：
softmax 按「行」归一化，而行可以分块增量算——用「运行最大值 + 重标定系数」
把已累积的部分修正到新块的最大值上（online softmax），任何时刻只物化
一个块大小的分数（这里 [1024, 1024] ≈ 4 MB），峰值内存降一个量级。

两个实现，数学上恒等（fp32 下差异 ~1e-7 量级，来自求和顺序）：

    naive_attention(q, k, v)          全矩阵参照（对照与计时的「慢基准」）
    flash_attention_blockwise(...)    online-softmax 分块版（本篇主角）

输入均为 [n_heads, seq, head_dim]，fp32；返回同形状输出。
「教学版」的诚实边界：纯 PyTorch 分块循环，不追求比 Apple 优化过的
SDPA 快（实验 09 计时表会如实展示差距），目标是把「为什么省内存」
写成看得见的代码。
"""
from __future__ import annotations

import torch


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    scale: float | None = None) -> torch.Tensor:
    """朴素全矩阵注意力（内存基准）：scores 整块物化。"""
    scale = scale if scale is not None else q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale          # [nh, seq, seq] 巨物
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


def flash_attention_blockwise(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                              block_q: int = 1024, block_k: int = 1024,
                              scale: float | None = None) -> torch.Tensor:
    """online-softmax 分块注意力（FlashAttention 的核心循环）。

    外层扫 query 块，内层扫 key/value 块；每个 q 块维护三个运行量：
      m  已见 key 块的最大分数（用于指数防溢出）
      l  已见块的 exp 分数行和（分母）
      acc 已见块的加权 v 累积（分子）
    新块的 max 更大时，旧行和/累积整体乘 exp(m_old − m_new) 重标定——
    这一步就是「online」的含义：归一化推迟到最后，中途只保相对正确。
    """
    scale = scale if scale is not None else q.shape[-1] ** -0.5
    n_h, seq, hd = q.shape
    out = torch.empty_like(q)
    exp = torch.exp
    for qs in range(0, seq, block_q):
        qe = min(qs + block_q, seq)
        q_blk = q[:, qs:qe]                                        # [nh, br, hd]
        br = qe - qs
        m = torch.full((n_h, br), float("-inf"), device=q.device, dtype=q.dtype)
        l = torch.zeros((n_h, br), device=q.device, dtype=q.dtype)
        acc = torch.zeros((n_h, br, hd), device=q.device, dtype=q.dtype)
        for ks in range(0, seq, block_k):
            ke = min(ks + block_k, seq)
            s = torch.matmul(q_blk, k[:, ks:ke].transpose(-2, -1)) * scale
            m_blk = s.amax(dim=-1)                                 # 本块行最大
            m_new = torch.maximum(m, m_blk)
            alpha = exp(m - m_new)                                 # 旧累积的重标定系数
            p = exp(s - m_new[..., None])                          # 本块未归一化权重
            l = l * alpha + p.sum(dim=-1)
            acc = acc * alpha[..., None] + torch.matmul(p, v[:, ks:ke])
            m = m_new
        out[:, qs:qe] = acc / l[..., None]
    return out
