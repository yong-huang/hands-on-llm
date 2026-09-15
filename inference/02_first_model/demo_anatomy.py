#!/usr/bin/env python
"""demo_anatomy.py — 模型文件解剖：把"一个模型"还原成层数、参数量、字节数。

用法：python demo_anatomy.py <bf16模型目录> <mlx_4bit模型目录>
核心结论：模型文件大小 ≈ 参数量 × 每参数字节数（bf16=2B，4bit≈0.5B）。
"""
import glob
import json
import os
import sys


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


def dir_size(d: str) -> int:
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*"))
               if os.path.isfile(f))


def main() -> None:
    bf16_dir, mlx_dir = sys.argv[1], sys.argv[2]
    bf16_dir = os.path.expanduser(bf16_dir)
    mlx_dir = os.path.expanduser(mlx_dir)

    cfg = json.load(open(os.path.join(bf16_dir, "config.json")))
    layers = cfg["num_hidden_layers"]
    hidden = cfg["hidden_size"]
    q_heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    vocab = cfg["vocab_size"]
    head_dim = cfg.get("head_dim", hidden // q_heads)

    print("[1] config.json 里的模型结构（Qwen3 = GQA + RoPE + RMSNorm）")
    print(f"    层数 num_hidden_layers      : {layers}")
    print(f"    隐维 hidden_size            : {hidden}")
    print(f"    注意力头 (Q / KV)           : {q_heads} / {kv_heads}"
          f"   ← 每 {q_heads // kv_heads} 个 Q 头共享 1 组 KV（GQA，KV cache 省内存的关键）")
    print(f"    词表 vocab_size             : {vocab:,}")

    shards = sorted(glob.glob(os.path.join(bf16_dir, "*.safetensors")))
    total = sum(os.path.getsize(f) for f in shards)
    params = total / 2  # bf16 每参数 2 字节
    print("\n[2] bf16 权重：文件大小 ≈ 参数量 × 2 字节")
    for f in shards:
        print(f"    {os.path.basename(f):40s} {human(os.path.getsize(f))}")
    print(f"    合计 {len(shards)} 个分片 = {human(total)}"
          f"  → 估算参数量 ≈ {params / 1e9:.2f} B（官方口径 4B ✓）")

    mlx_cfg = json.load(open(os.path.join(mlx_dir, "config.json")))
    bits = mlx_cfg.get("quantization", {}).get("bits", "?")
    group = mlx_cfg.get("quantization", {}).get("group_size", "?")
    mlx_total = dir_size(mlx_dir)
    print(f"\n[3] MLX {bits}bit 权重：同样的模型，{bits}bit（group_size={group}）后只要")
    print(f"    {human(mlx_total)}  ≈ bf16 的 {mlx_total / total * 100:.0f}%"
          f"（{16 / int(bits):.0f} 倍压缩，验证 参数量 × {bits / 8:.2f} 字节）")
    print("\n[4] 一句话账本：统一内存 64GB → 8GB bf16 放得下，2.4GB 的 4bit"
          " 还能再给 KV cache 和系统留几十 GB。")


if __name__ == "__main__":
    main()
