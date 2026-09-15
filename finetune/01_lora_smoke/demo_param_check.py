#!/usr/bin/env python
"""demo_param_check.py — LoRA 参数量：纸面手算 vs adapter 实测，逐项对账。

用法：python demo_param_check.py <模型目录> <adapters目录> <r>
手算公式：每个被适配的线性层 W(out×in) 挂两条低秩矩阵
  A(r×in) + B(out×r)  →  参数量 = r × (in + out)
mlx_lm 对 Qwen3 的每个 decoder 层适配 7 个线性层：
  q_proj / k_proj / v_proj / o_proj / gate_proj / up_proj / down_proj
"""
import json
import os
import struct
import sys


def safetensors_param_count(path: str) -> int:
    """手读 safetensors 头：前 8 字节是头长度(LE u64)，头是 JSON 张量表。"""
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    total = 0
    tensors = 0
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        shape = meta.get("shape", [])
        n = 1
        for s in shape:
            n *= s
        total += n
        tensors += 1
    return total, tensors


def main() -> None:
    model_dir, adapter_dir = sys.argv[1], sys.argv[2]
    r = int(sys.argv[3])
    cfg = json.load(open(os.path.join(model_dir, "config.json")))

    hidden = cfg["hidden_size"]
    q_out = cfg["num_attention_heads"] * cfg.get("head_dim", hidden // cfg["num_attention_heads"])
    kv_out = cfg["num_key_value_heads"] * cfg.get("head_dim", hidden // cfg["num_attention_heads"])
    inter = cfg["intermediate_size"]
    layers = cfg["num_hidden_layers"]

    print(f"[1] 模型结构（config.json）：hidden={hidden} q_out={q_out} "
          f"kv_out={kv_out} intermediate={inter} layers={layers}")
    per_layer = {
        "q_proj": r * (hidden + q_out),
        "k_proj": r * (hidden + kv_out),
        "v_proj": r * (hidden + kv_out),
        "o_proj": r * (q_out + hidden),
        "gate_proj": r * (hidden + inter),
        "up_proj": r * (hidden + inter),
        "down_proj": r * (inter + hidden),
    }
    hand = sum(per_layer.values()) * layers
    print("\n[2] 手算（每层 7 个线性层 × 全部层）：")
    for k, v in per_layer.items():
        print(f"    {k:<10} r×(in+out) = {v:,}")
    print(f"    每层小计 {sum(per_layer.values()):,} × {layers} 层 = {hand:,} 参数")

    adapter_file = os.path.join(adapter_dir, "adapters.safetensors")
    measured, tensors = safetensors_param_count(adapter_file)
    print(f"\n[3] 实测（{adapter_file}）：{tensors} 个张量，共 {measured:,} 参数")

    diff = abs(measured - hand) / hand * 100
    print(f"\n[4] 对账：手算 {hand:,} vs 实测 {measured:,} → 误差 {diff:.2f}% "
          f"{'✓ 一致' if diff < 1 else '✗ 不一致，检查口径'}")
    total_model = 0
    for f in glob_model_shards(model_dir):
        import struct as st
        with open(f, "rb") as fh:
            (hlen,) = st.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(hlen))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            n = 1
            for dim in meta.get("shape", []):
                n *= dim
            total_model += n
    print(f"[5] LoRA 占全模型比例：{measured:,} / {total_model:,} ≈ {measured/total_model*100:.2f}%"
          f"（这就是「只训 0.x% 参数」的直观含义）")


def glob_model_shards(model_dir):
    return [os.path.join(model_dir, f) for f in sorted(os.listdir(model_dir))
            if f.endswith(".safetensors")]


if __name__ == "__main__":
    main()
