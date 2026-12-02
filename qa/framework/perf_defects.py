"""perf_defects.py — 带植入性能缺陷的小型推理循环：8 层 Transformer block + KV cache 的逐 token 解码（torch MPS）。

每个缺陷都是推理栈里真实常见的性能 bug 类型，用 QA_PDEF 环境变量或参数切换：
  extra_sync      每个算子后面都调一次 torch.mps.synchronize()——多余的同步点，CPU 没法跑在 GPU 前面
  rebuild_graph   每一步都把权重从 CPU 重新搬到 GPU——权重没有常驻显存（每步重建计算图 / 重新物化）
  cpu_roundtrip   每层输出都 .item() 检查 NaN——调试代码留在生产路径里，每层一次 GPU→CPU 往返
  slow_attention  注意力按头用 Python 循环逐个算——16 个小 kernel 代替 2 个批量化的大 kernel
计时口径：prefill 128 个 token 后连续解码 steps 步，首尾各同步一次，取每步平均毫秒。
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

DEFECTS = ("extra_sync", "rebuild_graph", "cpu_roundtrip", "slow_attention")
DESC = {
    "extra_sync": "每个算子后多余一次 synchronize",
    "rebuild_graph": "每步把权重从 CPU 重新搬到 GPU",
    "cpu_roundtrip": "每层输出 .item() 检查 NaN（GPU→CPU 往返）",
    "slow_attention": "注意力按头 Python 循环（16 个小 kernel）",
}


def make_weights(layers: int = 8, d: int = 1024, device: str = "mps", seed: int = 0) -> tuple[dict, dict]:
    g = torch.Generator().manual_seed(seed)
    cpu = {}
    for i in range(layers):
        for name in ("wq", "wk", "wv", "wo", "w1", "w2"):
            cpu[f"L{i}.{name}"] = (torch.randn(d, d, generator=g) * 0.03).float()
        cpu[f"L{i}.ln1"], cpu[f"L{i}.ln2"] = torch.ones(d), torch.ones(d)
    return {k: v.to(device) for k, v in cpu.items()}, cpu


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, defect: str | None) -> torch.Tensor:
    """q [1, n, d]，k / v [1, T, d]（含缓存）。解码时 n = 1，一个查询看全部 T 个键。"""
    b, n, d = q.shape
    hd = d // heads
    if defect == "slow_attention":
        out = []
        for h in range(heads):
            sl = slice(h * hd, (h + 1) * hd)
            scores = (q[..., sl] @ k[..., sl].transpose(-2, -1)) / hd ** 0.5
            out.append(torch.softmax(scores, -1) @ v[..., sl])
        return torch.cat(out, -1)
    qh = q.view(b, n, heads, hd).transpose(1, 2)
    kh = k.view(b, -1, heads, hd).transpose(1, 2)
    vh = v.view(b, -1, heads, hd).transpose(1, 2)
    return F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(b, n, d)


def run(defect: str | None, steps: int = 48, layers: int = 8, d: int = 1024, heads: int = 16, prompt: int = 128,
        device: str = "mps", return_trace_hook=None) -> dict:
    """跑一遍 prefill + 解码，返回每步毫秒与 prefill 毫秒。return_trace_hook(ms_per_step) 可选回调。"""
    if defect not in (None, *DEFECTS):
        raise ValueError(f"未知缺陷：{defect}")
    w, cpu = make_weights(layers, d, device)
    max_seq = prompt + steps
    k_cache = [torch.zeros(1, max_seq, d, device=device) for _ in range(layers)]
    v_cache = [torch.zeros(1, max_seq, d, device=device) for _ in range(layers)]
    sync = defect == "extra_sync"

    def op(t: torch.Tensor) -> torch.Tensor:
        if sync:
            torch.mps.synchronize()
        return t

    def layer(i: int, x: torch.Tensor, t0: int, t1: int) -> torch.Tensor:
        p = f"L{i}."
        if defect == "rebuild_graph":                 # 每步重新物化权重（CPU → GPU）
            lw = {name: cpu[p + name].to(device) for name in ("wq", "wk", "wv", "wo", "w1", "w2", "ln1", "ln2")}
        else:
            lw = {name: w[p + name] for name in ("wq", "wk", "wv", "wo", "w1", "w2", "ln1", "ln2")}
        h = op(F.rms_norm(x, (d,), lw["ln1"]))
        q, k, v = op(h @ lw["wq"]), op(h @ lw["wk"]), op(h @ lw["wv"])
        k_cache[i][:, t0:t1] = k
        v_cache[i][:, t0:t1] = v
        a = op(_attention(q, k_cache[i][:, :t1], v_cache[i][:, :t1], heads, defect))
        x = op(x + op(a @ lw["wo"]))
        h2 = op(F.rms_norm(x, (d,), lw["ln2"]))
        gate = op(F.silu(op(h2 @ lw["w1"])))
        y = op(x + op(gate * op(h2 @ lw["w2"])))
        if defect == "cpu_roundtrip":                 # 调试代码留在生产路径：每层一次 GPU→CPU 往返
            if bool(torch.isnan(y).any().item()):
                raise RuntimeError("NaN")
        return y

    g = torch.Generator().manual_seed(1)
    x = (torch.randn(1, prompt, d, generator=g) * 0.5).to(device)
    if device == "mps":
        torch.mps.synchronize()
    t = time.perf_counter()
    for i in range(layers):
        x = layer(i, x, 0, prompt)
    if device == "mps":
        torch.mps.synchronize()
    prefill_ms = (time.perf_counter() - t) * 1e3
    step_times = []
    for s in range(steps):
        t = time.perf_counter()
        xi = x[:, -1:, :]
        for i in range(layers):
            xi = layer(i, xi, prompt + s, prompt + s + 1)
        if device == "mps":
            torch.mps.synchronize()
        step_times.append((time.perf_counter() - t) * 1e3)
    return {"defect": defect, "prefill_ms": prefill_ms, "step_ms": sum(step_times) / len(step_times),
            "step_ms_min": min(step_times), "steps": steps}


def profile(defect: str | None, path: str, **kw) -> None:
    """用 torch.profiler 采一遍（CPU 侧算子事件），导出 Chrome Trace。"""
    from torch.profiler import ProfilerActivity, profile as tprofile
    with tprofile(activities=[ProfilerActivity.CPU]) as prof:
        run(defect, **kw)
        if kw.get("device", "mps") == "mps":
            torch.mps.synchronize()
    prof.export_chrome_trace(path)
