"""layer_probe.py — 模型级精度定位：逐层对拍 → 二分找首发散层 → 层内按子模块对拍找首发散点。

被测实现（minivll）与参考实现（HF transformers）都跑 CPU fp32，同一份输入：
  Tracer       把 minivll 的前向拆成子模块逐步调用，记录每个子模块的输出
  GoldenTracer  给 HF 模型挂 forward hook，记录同语义位置的输出
两边按相同的 key 对拍（embed / L{i}.input_norm / L{i}.attn / L{i}.post_norm / L{i}.mlp / L{i} / final_norm），
第一个超阈值的 key 就是「首发散点」。层间用二分（假设发散一旦发生会向后传播），层内按执行顺序线性扫。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

SUBMODULES = ("input_norm", "attn", "post_norm", "mlp")       # 一层内的执行顺序
_HF_NAMES = {"input_norm": "input_layernorm", "attn": "self_attn",
             "post_norm": "post_attention_layernorm", "mlp": "mlp"}


class LowPrecision:
    """缺陷注入用包装：让一个子模块的权重与激活都以 bf16 计算（模拟「某一层被降精度加载」），输出还原成 fp32。"""

    def __init__(self, module, dtype: torch.dtype = torch.bfloat16) -> None:
        self.module, self.dtype = module, dtype

    def __call__(self, *args, **kwargs):
        saved = {k: v for k, v in vars(self.module).items() if torch.is_tensor(v) and v.is_floating_point()}
        try:
            for k, v in saved.items():                         # 权重降精度
                setattr(self.module, k, v.to(self.dtype))
            args = [a.to(self.dtype) if torch.is_tensor(a) and a.is_floating_point() else a for a in args]
            out = self.module(*args, **kwargs)
        finally:
            for k, v in saved.items():                         # 无论成败都还原，不污染后续用例
                setattr(self.module, k, v)
        cast = lambda o: o.to(torch.float32) if torch.is_tensor(o) and o.is_floating_point() else o   # noqa: E731
        return tuple(cast(o) for o in out) if isinstance(out, tuple) else cast(out)


class Tracer:
    """逐子模块调用 minivll 的前向，记录输出。与 Model.forward / DecoderLayer.forward 逐行对应，
    并在首次运行时断言「拆开跑的 logits 与直接 forward 的 logits 逐位相同」，证明拆分没有引入偏差。"""

    def __init__(self, model) -> None:
        self.m = model
        self._verified = False
        self.inputs: dict[str, torch.Tensor] = {}       # 每个子模块的输入（根因确认探针要用）

    @torch.no_grad()
    def run(self, tokens: list[int]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        m, ids = self.m, torch.tensor(tokens, dtype=torch.long)
        pos = torch.arange(len(ids))
        x = m.embed[ids][None]
        tr = {"embed": x[0]}
        self.inputs, self.trace = {}, tr
        for i, layer in enumerate(m.layers):
            self.inputs[f"L{i}.input_norm"] = x[0]
            h = layer.input_norm(x)
            tr[f"L{i}.input_norm"] = h[0]
            self.inputs[f"L{i}.attn"] = h[0]
            a, _, _ = layer.attn(h, pos, None, None)
            tr[f"L{i}.attn"] = a[0]
            x = x + a
            self.inputs[f"L{i}.post_norm"] = x[0]
            pn = layer.post_norm(x)
            tr[f"L{i}.post_norm"] = pn[0]
            self.inputs[f"L{i}.mlp"] = pn[0]
            mp = layer.mlp(pn)
            tr[f"L{i}.mlp"] = mp[0]
            x = x + mp
            tr[f"L{i}"] = x[0]
        fn = m.final_norm(x)
        tr["final_norm"] = fn[0]
        logits = F.linear(fn, m.embed)[0]
        if not self._verified:
            direct, _ = m.forward(tokens, None)
            assert torch.equal(logits, direct[0]), "Tracer 拆分后的前向与 Model.forward 不逐位一致"
            self._verified = True
        return logits, tr


class GoldenTracer:
    """给 HF 模型挂 forward hook，记录与 Tracer 同语义位置的输出。"""

    def __init__(self, hf) -> None:
        self.hf, self.cap, self.handles = hf, {}, []
        base = hf.model
        self._hook(base.embed_tokens, "embed")
        self._hook(base.norm, "final_norm")
        for i, layer in enumerate(base.layers):
            self._hook(layer, f"L{i}")
            for key, hf_name in _HF_NAMES.items():
                self._hook(getattr(layer, hf_name), f"L{i}.{key}")

    def _hook(self, module, key: str) -> None:
        def fn(_mod, _inp, out):
            self.cap[key] = (out[0] if isinstance(out, tuple) else out).detach()[0]
        self.handles.append(module.register_forward_hook(fn))

    @torch.no_grad()
    def run(self, tokens: list[int]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self.cap = {}
        out = self.hf(input_ids=torch.tensor(tokens)[None], use_cache=False)
        return out.logits[0], self.cap

    def close(self) -> None:
        for h in self.handles:
            h.remove()


@dataclass(frozen=True)
class Diff:
    key: str
    rel_l2: float
    max_abs: float

    @property
    def layer(self) -> int | None:
        return int(self.key[1:].split(".")[0]) if self.key.startswith("L") else None


def compare_traces(tr: dict, golden: dict) -> list[Diff]:
    """按执行顺序逐 key 对拍：相对 L2 误差与最大绝对误差。"""
    out = []
    for key, a in tr.items():
        b = golden[key]
        d = (a.double() - b.double()).norm()
        out.append(Diff(key, float(d / b.double().norm().clamp_min(1e-30)), float((a - b).abs().max())))
    return out


def locate(diffs: list[Diff], threshold: float) -> dict:
    """返回首发散点。层间二分（记录探测过的层号），层内线性扫；再用一次线性扫描核对二分结果。"""
    layers = [d for d in diffs if d.layer is not None and "." not in d.key]
    def bad(d: Diff) -> bool:
        return d.rel_l2 > threshold
    lo, hi, probed = 0, len(layers), []
    if not bad(layers[-1]):                                   # 最后一层都没发散：发散点只可能在收尾
        tail = [d for d in diffs if d.layer is None or "." in d.key][-1]
        return dict(layer=None, submodule=None, key=tail.key if bad(tail) else None, probed=probed, rel_l2=tail.rel_l2)
    while lo < hi:                                            # 找第一个发散的层
        mid = (lo + hi) // 2
        probed.append(mid)
        if bad(layers[mid]):
            hi = mid
        else:
            lo = mid + 1
    first = lo
    linear = next((i for i, d in enumerate(layers) if bad(d)), None)
    assert linear == first, f"二分结果 L{first} 与线性扫描 L{linear} 不一致：发散没有单调向后传播"
    inside = [d for d in diffs if d.layer == first and "." in d.key]   # 层内：input_norm → attn → post_norm → mlp
    sub = next((d for d in inside if bad(d)), layers[first])
    return dict(layer=first, submodule=sub.key.split(".")[1] if "." in sub.key else "output",
                key=sub.key, probed=probed, rel_l2=sub.rel_l2, max_abs=sub.max_abs)
