"""实验 10 · Weight-only 量化：int8 per-channel 与 int4 group-wise（RTN）。

RTN（Round-To-Nearest，四舍五入到最近量化格点）是最朴素的量化路线：
不校准数据集、不重训，只按行/按组统计绝对值最大值定标——教学版的标准选择
（inference 线实验 05/06 用的 k-quants/AWQ 属于更精细的工业路线，本篇先
把「量化是什么」写成看得见的代码）。

两种粒度：
    int8  per-channel 对称：每行（输出通道）一个 scale，q = round(w/s) ∈ [-127,127]
    int4  group-wise 对称：沿输入维每 128 列一组一个 scale，q ∈ [-8,7]，
          两 nibble 打包进一个 uint8（体积再减半）

Weight-only 的含义：只量化权重、激活保持 bf16——前向时反量化回高精度再
矩阵乘。代价是「反量化即时算」有额外开销（速度实测见实验报告，未必更快；
省的是**磁盘与静态内存**）。1D 张量（RMSNorm 的 weight 向量）不量化。
"""
from __future__ import annotations

import torch
from safetensors.torch import save_file

GROUP = 128          # int4 的组大小（沿输入维）
INT4_GROUP_BYTES = 2  # 每组一个 fp16 scale


# ---- 量化 ------------------------------------------------------------------
def quantize_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[out, in] → (int8 权重, fp16 scale [out, 1])，对称 per-channel。"""
    wf = w.float()
    scale = wf.abs().amax(dim=1, keepdim=True) / 127.0
    scale = scale.clamp_min(1e-12)
    q = torch.round(wf / scale).clamp_(-127, 127).to(torch.int8)
    return q, scale.half()


def quantize_int4(w: torch.Tensor, group: int = GROUP
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """[out, in] → (uint8 打包 nibble, fp16 scale [out, in/group])。

    q = round(w/s) clamp 到 [-8,7]，存 nibble = q+8 ∈ [0,15]；
    偶数列放低 4 位、奇数列放高 4 位。
    """
    wf = w.float()
    out_f, in_f = wf.shape
    assert in_f % group == 0, f"输入维 {in_f} 不是 {group} 的倍数"
    g = wf.view(out_f, in_f // group, group)
    scale = g.abs().amax(dim=-1, keepdim=True) / 7.0            # [-8,7] 用 7 保对称
    scale = scale.clamp_min(1e-12)
    q = torch.round(g / scale).clamp_(-8, 7).to(torch.int8)     # [out, in/g, g]
    q = (q + 8).to(torch.uint8)                                 # [0,15]
    lo, hi = q[:, :, 0::2], q[:, :, 1::2]
    packed = (lo | (hi << 4)).view(out_f, in_f // 2)            # 两列拼一字节
    return packed.contiguous(), scale.squeeze(-1).half()


# ---- 反量化 ----------------------------------------------------------------
def dequant_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.float()


def dequant_int4(packed: torch.Tensor, scale: torch.Tensor,
                 group: int = GROUP) -> torch.Tensor:
    out_f = packed.shape[0]
    in_f = packed.shape[1] * 2
    lo, hi = packed & 0x0F, packed >> 4
    q = torch.stack((lo, hi), dim=-1).view(out_f, in_f // group, group).to(torch.int8)
    q = q - 8                                                   # nibble → [-8,7]
    return (q.float() * scale.float()[..., None]).view(out_f, in_f)


# ---- 整模型导出 / 加载 -------------------------------------------------------
def _quantize_entry(name: str, w: torch.Tensor, mode: str) -> dict[str, torch.Tensor]:
    """单个权重的量化条目；1D 张量（norm 向量）原样保留 bf16。"""
    if w.dim() == 1:
        return {name: w.half()}
    if mode == "int8":
        q, s = quantize_int8(w)
        return {f"{name}.q": q, f"{name}.s": s}
    if mode == "int4":
        qp, qs = quantize_int4(w)
        return {f"{name}.qp": qp, f"{name}.qs": qs}
    raise ValueError(mode)


def export_quantized(weights: dict[str, torch.Tensor], mode: str, path: str) -> None:
    """把 minivll 命名的权重字典量化导出为 safetensors。"""
    payload: dict[str, torch.Tensor] = {}
    for name, w in weights.items():
        payload.update(_quantize_entry(name, w, mode))
    save_file(payload, path)


def load_quantized_weights(path: str, dtype: torch.dtype = torch.bfloat16
                           ) -> dict[str, torch.Tensor]:
    """读量化 safetensors，反量化回 minivll 命名的权重字典（可直供 Model）。"""
    from safetensors.torch import load_file
    raw = load_file(path)
    out: dict[str, torch.Tensor] = {}
    for name, t in raw.items():
        if name.endswith(".q"):
            base = name[:-2]
            out[base] = dequant_int8(t, raw[f"{base}.s"]).to(dtype)
        elif name.endswith(".qp"):
            base = name[:-3]
            out[base] = dequant_int4(t, raw[f"{base}.qs"]).to(dtype)
        elif name.endswith(".s") or name.endswith(".qs"):
            continue                                            # scale 已被消费
        else:
            out[name] = t.to(dtype)                             # 1D norm 等
    return out
