#!/usr/bin/env python
"""demo_profiler.py — 用 torch.profiler 解剖一个 Transformer Block 的前向传播。

用法：python demo_profiler.py <configs/profiler.yaml> <输出目录>
输出：Chrome trace（可拖入 chrome://tracing / Perfetto 可视化）
     + 热点算子表（按 GPU/CPU 总耗时排序）→ 结果卡。
Nsight Systems 是 NVIDIA 专属；Apple Silicon 上 torch.profiler + MPS 是
官方支持的等价路径。
"""
import os
import sys

import torch
import torch.nn as nn
import yaml
from torch.profiler import ProfilerActivity, profile


class TransformerBlock(nn.Module):
    """标准 pre-LN Transformer Block：自注意力 + FFN"""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Linear(ff_dim, d_model)
        )

    def forward(self, x):
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x


def main() -> None:
    cfg = yaml.safe_load(open(sys.argv[1]))
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    d = int(cfg["d_model"])
    block = TransformerBlock(d, int(cfg["n_heads"]), int(cfg["ff_dim"])).to("mps")
    x = torch.randn(1, int(cfg["seq_len"]), d, device="mps")
    steps = int(cfg["steps"])

    # 预热（首次 MPS kernel 编译不进采样窗口）
    for _ in range(3):
        block(x)
    torch.mps.synchronize()

    print("[1] 采样 Transformer Block 前向 ×", steps)
    # torch 尚无 ProfilerActivity.MPS 枚举：CPU activity 下 MPS 算子同样被记录
    activities = [ProfilerActivity.CPU]
    if hasattr(ProfilerActivity, "MPS"):
        activities.append(ProfilerActivity.MPS)
    with profile(
        activities=activities,
        record_shapes=False,
    ) as prof:
        for _ in range(steps):
            block(x)
        torch.mps.synchronize()

    # Chrome trace：拖入 chrome://tracing 或 https://ui.perfetto.dev
    trace_path = os.path.join(out_dir, f"{cfg['trace_name']}.json")
    prof.export_chrome_trace(trace_path)
    print(f"[2] Chrome trace → {trace_path}")

    # 热点表：按 CUDA/MPS 耗时排序，取前 K
    print(f"\n[3] 热点算子表（按设备耗时排序，Top {cfg['top_k']}）")
    print(prof.key_averages().table(
        sort_by="self_device_time_total",
        row_limit=int(cfg["top_k"]),
    ))

    ka = prof.key_averages()
    device_time = sum(e.self_device_time_total for e in ka)
    cpu_time = sum(e.self_cpu_time_total for e in ka)
    metric = "设备耗时" if device_time > 0 else "CPU 耗时"
    sort_key = (lambda e: e.self_device_time_total) if device_time > 0 \
        else (lambda e: e.self_cpu_time_total)
    lines = [
        f"# Transformer Block 性能剖析（生成于 {datetime_now()}）",
        "",
        f"- 配置：d_model={d}, heads={cfg['n_heads']}, ff={cfg['ff_dim']}, "
        f"seq={cfg['seq_len']}, 前向 {steps} 次（MPS 后端）",
        f"- 设备侧总耗时 {device_time/1e3:.2f} ms ｜ CPU 侧总耗时 {cpu_time/1e3:.2f} ms"
        f"（本表按{'设备' if device_time > 0 else 'CPU'}耗时排序）",
        f"- Chrome trace：`{trace_path}`（拖入 chrome://tracing 或 ui.perfetto.dev 查看）",
        "",
        "## 解读要点",
        "- 大矩阵乘（aten::mm / addmm）占设备耗时大头——它们就是 GEMM（实验 04）",
        "- LayerNorm/GELU 是访存密集型：快不快看带宽（实验 01 的账本）",
        "- CPU 侧时间不可忽略时，说明瓶颈在调度而非计算——生产服务的常见真相",
        "",
        "## 热点算子（Top 8）",
        "",
        "| 算子 | 设备耗时 (μs) | 调用次数 |",
        "|---|---|---|",
    ]
    top = sorted(ka, key=sort_key, reverse=True)[:8]
    for e in top:
        t = (e.self_device_time_total or 0) or e.self_cpu_time_total
        if t > 0:
            md_row = f"| {e.key[:48]} | {t:.1f} | {e.count} |"
            lines.append(md_row)

    open(os.path.join(out_dir, "profiler_card.md"), "w").write("\n".join(lines))
    print("剖析卡已写入 profiler_card.md")


def datetime_now():
    from datetime import datetime
    return datetime.now().strftime("%F %T")


if __name__ == "__main__":
    main()
