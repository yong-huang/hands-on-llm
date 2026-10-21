"""实验 03 · 算子三件套：RMSNorm / RoPE / SwiGLU（Qwen3 的全部非注意力算子）。

纯 torch 实现，零 transformers 依赖——「标准答案」只出现在实验的对照脚本里。
三类算子覆盖了 Qwen3 每一层里除 attention 外的全部计算：

    RMSNorm   归一化：输入/输出各一次（input_norm / post_norm），
              也是 QK-Norm（对 q/k 每个头做 RMSNorm）的复用件
    RoPE      位置编码：把绝对位置变成 q/k 向量的旋转，prefill 与 decode 两条路径
    SwiGLU    前馈门控：down( silu(gate(x)) * up(x) )，三层投影

精度纪律（实验 01 容差卡的落地）：RMSNorm 内部固定 fp32 计算——
mean(x²) 在 bf16 下会丢方差，这是全系列与 HF 对齐的第一条约定。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class RMSNorm:
    """Root Mean Square 归一化：y = x / sqrt(mean(x²) + eps) * weight。

    与 LayerNorm 的差别：不减均值、不除标准差，只除「均方根」——少一次
    统计量计算，效果相当，是 Llama 族把 LayerNorm 换成它的原因。
    """

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        self.weight = weight
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        # fp32 内部计算：小维度的平方和在半精度下方差直接丢掉
        x32 = x.to(torch.float32)
        inv = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * inv).to(dtype) * self.weight.to(dtype)

    __call__ = forward


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """把最后一维切成两半并交叉取负：[x1, x2] → [-x2, x1]（neox 约定）。"""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RoPE:
    """旋转位置编码（Rotary Position Embedding）。

    心智模型：把 head_dim 维向量看成 head_dim/2 个复数，位置 p 对每个复数
    乘一个角度为 p·θᵢ 的旋转（θᵢ = theta^(-2i/head_dim)）。q·k 的内积因此
    只依赖相对位置——「位置差」被编码进注意力分数。

    两条调用路径共用同一张 cos/sin 表：
      apply_prefill(x, position_ids)  x: [seq, n_heads, head_dim]，一次进整段
      apply_decode(x, position)       x: [1, n_heads, head_dim]，单步 + 位置标量
    """

    def __init__(self, head_dim: int, theta: float = 1_000_000.0) -> None:
        self.head_dim = head_dim
        # inv_freq 共 head_dim/2 个：0, 2, 4, ... 维共用一个频率
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))

    def cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: [seq] → cos/sin 各 [seq, head_dim]（频率维复制拼接）。"""
        inv_freq = self.inv_freq.to(positions.device)   # 表在 CPU、位置可能在 MPS
        freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]       # [seq, dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)                                # [seq, dim]
        return emb.cos(), emb.sin()

    def apply_prefill(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """3D seq-first 布局 x [seq, heads, head_dim]，一次进整段。"""
        cos, sin = self.cos_sin(position_ids)
        return self._rotate(x, cos[:, None, :], sin[:, None, :])

    def apply_rotary_4d(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """HF 布局 x [b, heads, seq, head_dim]（attention 同形同序路径用）。"""
        cos, sin = self.cos_sin(position_ids)
        return self._rotate(x, cos[None, None], sin[None, None])

    def apply_decode(self, x: torch.Tensor, position: int) -> torch.Tensor:
        # 单步与整段走同一张表：pos 标量包成长度 1 的 positions
        return self.apply_prefill(x, torch.tensor([position], dtype=torch.long))

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # cos/sin 先按输入 dtype 收（HF 同款）：bf16 下旋转就在 bf16 里做，
        # 逐位对齐依赖这一点；fp32 输入不受影响
        return (x * cos.to(x.dtype) + rotate_half(x) * sin.to(x.dtype)).to(x.dtype)


class SwiGLU:
    """门控前馈：down( silu(gate(x)) ⊙ up(x) )。

    silu(z) = z · sigmoid(z)（自门控：负半轴平滑压到 0 附近）。
    ⊙ 是逐元素乘——gate 决定「放多少」，up 决定「放什么」，down 投影回原维。
    输入 2D/3D 均可（F.linear 与 HF 同款路径）。
    """

    def __init__(self, gate_w: torch.Tensor, up_w: torch.Tensor,
                 down_w: torch.Tensor) -> None:
        # HF 存储为 Linear 权重 [out, in]，用 F.linear(x, W)（≡ x @ W.T，同内核）
        self.gate_w, self.up_w, self.down_w = gate_w, up_w, down_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, self.gate_w))
                        * F.linear(x, self.up_w), self.down_w)

    __call__ = forward
