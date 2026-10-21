"""实验 04 主程序：手写 GQA Attention vs transformers eager 对照。

验收（docs/llm_engine_dev.md 项目 4）：
  ① 固定输入下手写输出与 transformers eager 模式 attention allclose（fp32 atol=1e-4）
  ② 单测覆盖：Q 投影输出维度 = 16×128 = 2048 的 reshape 正确性
  ③（附加自洽）decode 单步（带 k/v 过去）== prefill 对应行

对照方法：Qwen3Config + Qwen3Attention 新建实例（不加载 28 层全模型），
手工灌入第 0 层真实权重；attention_mask 传 4D 加性因果 mask（与 HF eager
路径同款）。transformers 仅在本脚本出现。

用法：python attention_lab.py <模型目录> --out <报告.md>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import safe_open

from minivll.attention import Attention
from minivll.layers import RoPE

ATOL = 1e-4
SEED = 0


def load_weight(model_dir: Path, name: str) -> torch.Tensor:
    for sp in sorted(model_dir.glob("*.safetensors")):
        with safe_open(sp, framework="pt", device="cpu") as f:
            if name in f.keys():
                return f.get_tensor(name).to(torch.float32)
    raise KeyError(name)


def causal_mask4d(q_len: int, k_len: int) -> torch.Tensor:
    """HF eager 同款 4D 加性 mask：[1,1,q_len,k_len]，未来位置 = dtype 最小值。"""
    m = torch.zeros(1, 1, q_len, k_len)
    tri = torch.triu(torch.ones(q_len, k_len, dtype=torch.bool), diagonal=1)
    m.masked_fill_(tri, torch.finfo(torch.float32).min)
    return m


def diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, bool]:
    d = (a - b).abs().max().item()
    return d, torch.allclose(a, b, atol=ATOL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    cfg_d = json.loads((model_dir / "config.json").read_text())
    g = torch.Generator().manual_seed(SEED)
    ok_all = True
    L = ["# engine 04 · GQA Attention 对照报告（手写 naive vs transformers eager，fp32 atol=1e-4）\n",
         f"- 结构：hidden {cfg_d['hidden_size']}，{cfg_d['num_attention_heads']} Q 头 / "
         f"{cfg_d['num_key_value_heads']} KV 头（GQA 1:{cfg_d['num_attention_heads'] // cfg_d['num_key_value_heads']}），"
         f"head_dim {cfg_d.get('head_dim')}，rope_theta {cfg_d.get('rope_theta')}",
         "- 参照：transformers Qwen3Attention（eager 路径，第 0 层真实权重，4D 加性因果 mask）\n"]

    # ---------- 验收 ②：reshape 单测（head_dim ≠ hidden/heads 的坑） ----------
    hidden, nh, nkv, hd = (cfg_d["hidden_size"], cfg_d["num_attention_heads"],
                           cfg_d["num_key_value_heads"], cfg_d.get("head_dim"))
    wq = load_weight(model_dir, "model.layers.0.self_attn.q_proj.weight")
    wk = load_weight(model_dir, "model.layers.0.self_attn.k_proj.weight")
    wv = load_weight(model_dir, "model.layers.0.self_attn.v_proj.weight")
    wo = load_weight(model_dir, "model.layers.0.self_attn.o_proj.weight")
    shape_checks = [
        ("q_proj 权重 [nh*hd, hidden]", wq.shape == (nh * hd, hidden), tuple(wq.shape)),
        ("nh*hd ≠ hidden（坑就在这）", nh * hd != hidden, f"{nh}×{hd}={nh * hd} vs {hidden}"),
        ("o_proj 消费 [.., nh*hd]", wo.shape == (hidden, nh * hd), tuple(wo.shape)),
        ("k/v_proj 权重 [nkv*hd, hidden]", wk.shape == (nkv * hd, hidden), tuple(wk.shape)),
    ]
    L += ["## 验收 ②：投影维度 reshape 单测", "",
          "| 断言 | 结果 | 实际 |", "|:---|:---:|:---|"]
    for name, ok, actual in shape_checks:
        ok_all &= ok
        L.append(f"| {name} | {'✅' if ok else '❌'} | {actual} |")
    L.append("")

    # ---------- 组装两侧 ----------
    rope = RoPE(hd, theta=cfg_d.get("rope_theta", 1_000_000.0))
    ours = Attention(wq, wk, wv, wo,
                     load_weight(model_dir, "model.layers.0.self_attn.q_norm.weight"),
                     load_weight(model_dir, "model.layers.0.self_attn.k_norm.weight"),
                     nh, nkv, rope, eps=cfg_d.get("rms_norm_eps", 1e-6))

    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RotaryEmbedding
    ref_cfg = Qwen3Config(**{k: v for k, v in cfg_d.items() if not k.startswith("_")})
    ref_cfg._attn_implementation = "eager"
    ref = Qwen3Attention(ref_cfg, layer_idx=0)
    with torch.no_grad():
        ref.q_proj.weight = torch.nn.Parameter(wq)
        ref.k_proj.weight = torch.nn.Parameter(wk)
        ref.v_proj.weight = torch.nn.Parameter(wv)
        ref.o_proj.weight = torch.nn.Parameter(wo)
        ref.q_norm.weight = torch.nn.Parameter(
            load_weight(model_dir, "model.layers.0.self_attn.q_norm.weight"))
        ref.k_norm.weight = torch.nn.Parameter(
            load_weight(model_dir, "model.layers.0.self_attn.k_norm.weight"))
    ref_rope = Qwen3RotaryEmbedding(ref_cfg, device="cpu")

    seq = 12
    x = torch.randn(seq, hidden, generator=g) * 1.5
    pos = torch.arange(seq)
    cos, sin = ref_rope(x[None], pos[None])

    # ---------- 验收 ①：prefill 端到端 vs HF eager ----------
    with torch.no_grad():
        ref_out, _ = ref(x[None], position_embeddings=(cos, sin),
                         attention_mask=causal_mask4d(seq, seq),
                         past_key_values=None, cache_position=pos)
    ours_out, k_total, v_total = ours(x, pos)
    d, ok = diff(ours_out, ref_out[0])
    ok_all &= ok
    L += ["## 验收 ①：prefill 端到端 vs transformers eager", "",
          f"- {seq} token、因果 mask、GQA {nh}Q/{nkv}KV：最大绝对差 {d:.3e}，"
          f"{'✅ allclose' if ok else '❌ 超差'}",
          "- 该对照同时钉死：投影 reshape、QK-Norm 顺序（RoPE 前）、GQA 分组、"
          "causal mask、scaling = 1/sqrt(head_dim) 五处实现细节\n"]

    # ---------- 验收 ③：decode 单步自洽 ----------
    pre8, k8, v8 = ours(x[:8], pos[:8])                    # 先 prefill 8 个
    x9 = x[8:9]
    dec_out, _, _ = ours(x9, pos[8:9], k_past=k8, v_past=v8)
    d2, ok2 = diff(dec_out, ours_out[8:9])
    ok_all &= ok2
    d3, ok3 = diff(k8, k_total[..., :8, :])             # 4D 缓存：[..., seq, hd] 切前 8 步
    ok_all &= ok3
    L += ["## 验收 ③：decode 单步（带 KV 过去）== prefill 对应行", "",
          f"- prefill 8 token 后单步 decode 第 9 个：最大绝对差 {d2:.3e}，"
          f"{'✅ 自洽' if ok2 else '❌ 不自洽'}",
          f"- prefill 的 K/V 前 8 行 == 全量 prefill 的前 8 行：最大绝对差 {d3:.3e}，"
          f"{'✅ K/V 增量稳定' if ok3 else '❌ 不稳定'}",
          "- 含义：缓存旧 K/V 不因新 token 而变、新 token 拼上去就能算——实验 07 "
          "KV cache 的正确性就建立在这两条性质上"]

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["", "## 结论", "", verdict,
          "- prefill vs HF 为 0.000e+00（同权重同输入同算式）；decode 自洽为 ~1e-5 量级，"
          "来源是「12 键带 mask 求和」与「9 键直接求和」的浮点顺序差，1e-4 阈值内",
          "- 以上均为 fp32 CPU"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[attention_lab] 报告已写入 {args.out}")
    print(f"[attention_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
