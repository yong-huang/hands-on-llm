"""实验 03 主程序：算子三件套 vs transformers 逐算子对照。

验收（docs/llm_engine_dev.md 项目 3）：
  ① 三个算子加载 HF 同名权重后，输出与 transformers 对应模块 allclose（fp32 atol=1e-5）
  ② RoPE 的 prefill（2D 位置）与 decode（单步）两种调用形状结果一致

对照方法：fp32 加载 Qwen3-0.6B（只取第 0 层相关模块 + rotary_emb），
同一输入分别喂手写算子与 HF 模块，记录最大绝对差并断言 allclose。
transformers 仅在本脚本出现（对照框架），引擎本体 layers.py 不依赖它。

用法：python ops_trio_lab.py <模型目录> --out <报告.md>
退出码 0 = 全部断言通过。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import safe_open

from minivll.layers import RMSNorm, RoPE, SwiGLU

ATOL = 1e-5
SEED = 0


def load_weight(model_dir: Path, name: str) -> torch.Tensor:
    """按名从 safetensors 分片里取单个权重（fp32 升精度）。"""
    for sp in sorted(model_dir.glob("*.safetensors")):
        with safe_open(sp, framework="pt", device="cpu") as f:
            if name in f.keys():
                return f.get_tensor(name).to(torch.float32)
    raise KeyError(name)


def read_config(model_dir: Path) -> dict:
    return json.loads((model_dir / "config.json").read_text())


def make_inputs(shape: tuple[int, ...], n: int = 1) -> list[torch.Tensor]:
    """确定性输入：固定种子的 fp32 randn，稍加放大避免全在 0 附近。"""
    g = torch.Generator().manual_seed(SEED)
    return [torch.randn(*shape, generator=g) * 1.5 for _ in range(n)]


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, bool]:
    d = (a - b).abs().max().item()
    return d, torch.allclose(a, b, atol=ATOL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    cfg = read_config(model_dir)
    ok_all = True
    L = ["# engine 03 · 算子三件套对照报告（手写 vs transformers，fp32 atol=1e-5）\n",
         f"- 底座：Qwen3-{cfg.get('hidden_size')}h×{cfg['num_hidden_layers']}L，"
         f"head_dim={cfg.get('head_dim')}，rope_theta={cfg.get('rope_theta')}，"
         f"rms_norm_eps={cfg.get('rms_norm_eps')}",
         f"- 对照对象：transformers 加载的 Qwen3 第 0 层模块与 rotary_emb（fp32，CPU）\n"]

    # ================= 验收 ①：RMSNorm =================
    g = torch.Generator().manual_seed(SEED)
    x1 = torch.randn(4, 32, cfg["hidden_size"], generator=g) * 1.5   # prefill 形状
    x2 = torch.randn(8, cfg["hidden_size"], generator=g) * 1.5       # 任意形状
    w = load_weight(model_dir, "model.layers.0.input_layernorm.weight")
    ours = RMSNorm(w, eps=cfg.get("rms_norm_eps", 1e-6))

    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    ref = Qwen3RMSNorm(cfg["hidden_size"], eps=cfg.get("rms_norm_eps", 1e-6))
    ref.weight = torch.nn.Parameter(w)

    rows = []
    for tag, x in (("prefill [4,32,h]", x1), ("任意 [8,h]", x2)):
        d, ok = diff_stats(ours(x), ref(x))
        ok_all &= ok
        rows.append(f"| RMSNorm {tag} | {d:.3e} | {'✅' if ok else '❌'} |")

    # QK-Norm 复用件：head_dim 维的 RMSNorm（Qwen3 特有）
    qk_w = load_weight(model_dir, "model.layers.0.self_attn.q_norm.weight")
    ours_qk = RMSNorm(qk_w, eps=cfg.get("rms_norm_eps", 1e-6))
    ref_qk = Qwen3RMSNorm(cfg.get("head_dim"), eps=cfg.get("rms_norm_eps", 1e-6))
    ref_qk.weight = torch.nn.Parameter(qk_w)
    xq = torch.randn(2, 16, cfg.get("head_dim"), generator=g) * 1.5   # [b, heads, head_dim]
    d, ok = diff_stats(ours_qk(xq), ref_qk(xq))
    ok_all &= ok
    rows.append(f"| QK-Norm（q_norm，head_dim 维）| {d:.3e} | {'✅' if ok else '❌'} |")

    L += ["## 验收 ①a：RMSNorm / QK-Norm", "",
          "| 用例 | 最大绝对差 | allclose |", "|:---|---:|:---:|", *rows, ""]

    # ================= 验收 ①：SwiGLU =================
    gate = load_weight(model_dir, "model.layers.0.mlp.gate_proj.weight")
    up = load_weight(model_dir, "model.layers.0.mlp.up_proj.weight")
    down = load_weight(model_dir, "model.layers.0.mlp.down_proj.weight")
    ours_mlp = SwiGLU(gate, up, down)

    from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    ref_cfg = Qwen3Config(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    ref_mlp = Qwen3MLP(ref_cfg)  # 内部按 config.hidden_act=silu 组装 gate/up/down
    ref_mlp.gate_proj.weight = torch.nn.Parameter(gate)
    ref_mlp.up_proj.weight = torch.nn.Parameter(up)
    ref_mlp.down_proj.weight = torch.nn.Parameter(down)

    xm = make_inputs((4, 32, cfg["hidden_size"]), 1)[0]
    d, ok = diff_stats(ours_mlp(xm), ref_mlp(xm))
    ok_all &= ok
    L += ["## 验收 ①b：SwiGLU", "",
          "| 用例 | 最大绝对差 | allclose |", "|:---|---:|:---:|",
          f"| MLP [4,32,{cfg['intermediate_size']}→h] | {d:.3e} | {'✅' if ok else '❌'} |", ""]

    # ================= 验收 ① + ②：RoPE =================
    head_dim = cfg.get("head_dim")
    rope = RoPE(head_dim, theta=cfg.get("rope_theta", 1_000_000.0))
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    ref_rope = Qwen3RotaryEmbedding(ref_cfg, device="cpu")

    seq, heads = 16, cfg["num_attention_heads"]
    xq = torch.randn(seq, heads, head_dim, generator=g) * 1.5
    positions = torch.arange(seq)

    # 对照 transformers：其 forward 返回 cos/sin（position_ids 需 [batch, seq]），
    # 旋转式与 HF 内部同式：x*cos + rotate_half(x)*sin
    cos_ref, sin_ref = ref_rope(xq, positions[None, :])
    cos_ref = cos_ref[0][:, None, :].to(torch.float32)   # [1, seq, dim] → [seq, 1, dim]
    sin_ref = sin_ref[0][:, None, :].to(torch.float32)
    x1_, x2_ = xq[..., :head_dim // 2], xq[..., head_dim // 2:]
    ref_out = (xq * cos_ref) + torch.cat((-x2_, x1_), dim=-1) * sin_ref
    ours_out = rope.apply_prefill(xq, positions)
    d, ok = diff_stats(ours_out, ref_out)
    ok_all &= ok
    L += ["## 验收 ①c：RoPE（prefill 路径 vs transformers 旋转式）", "",
          f"- 16 位置 × {heads} 头 × head_dim {head_dim}：最大绝对差 {d:.3e}，"
          f"{'✅ allclose' if ok else '❌ 超差'}", ""]

    # 验收 ②：decode 单步 == prefill 对应位置（自洽性，这才是「两种形状结果一致」）
    dec_out = torch.stack([rope.apply_decode(xq[t:t + 1], int(positions[t]))[0]
                           for t in range(seq)])
    d2, ok2 = diff_stats(dec_out, ours_out)
    ok_all &= ok2
    L += ["## 验收 ②：RoPE decode 单步 vs prefill 逐位", "",
          f"- 16 个位置逐个单步旋转后与 prefill 输出对比：最大绝对差 {d2:.3e}，"
          f"{'✅ 完全一致' if ok2 else '❌ 不一致'}",
          "- 含义：解码时拿着「当前绝对位置」查同一张 cos/sin 表，结果与整段 prefill "
          "逐位对齐——KV cache 增量更新（实验 07）的正确性前提", ""]

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在超差"
    L += ["## 结论", "", verdict,
          "（容差依据：实验 01 精度卡；本对照全部在 fp32 CPU 上进行，"
          "1e-5 是「实现正确」级别的阈值）"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[ops_trio_lab] 报告已写入 {args.out}")
    print(f"[ops_trio_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
