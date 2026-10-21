# engine 01 · Qwen3 权重对账报告（header 只读，零张量加载）

- 模型目录：`/Users/hyhit/models/Qwen3-0.6B`
- 分片：1 个（model.safetensors）
- 结构：28 层 × hidden 1024，16 Q 头 / 8 KV 头（GQA），head_dim 128，SwiGLU 中间维 3072，词表 151,936，tie_word_embeddings=True
- 权重总数：311 个张量，参数量 751,632,384（0.75B），dtype 分布 {'BF16': 311}，落盘 1.40 GB
- **tied embedding 的冗余坑**：config 声明 lm_head 与 embed_tokens 共享，但这个 checkpoint 仍把 `lm_head.weight` 冗余落盘了一份（多占 297 MB）。对账按「形状一致即放行」处理，实验 05 加载时仍以 embed_tokens 为准

## 角色汇总（名字已映射到 minivll 目标模块）

| 角色 | 数量 | 张量 | minivll 目标模块（示例） |
|:---|---:|:---|:---|
| embedding | 1 | `model.embed_tokens.weight` shape (151936, 1024) | `embed_tokens.weight` |
| 注意力 QKV 投影 | 84 | `0.self_attn.k_proj.weight` shape (1024, 1024) | `layers.N.attn.{q,k,v}_proj.weight` |
| 注意力输出投影 | 28 | `0.self_attn.o_proj.weight` shape (1024, 2048) | `layers.N.attn.o_proj.weight` |
| QK-Norm | 56 | `0.self_attn.k_norm.weight` shape (128,) | `layers.N.attn.q_norm.weight` |
| SwiGLU | 84 | `0.mlp.down_proj.weight` shape (1024, 3072) | `layers.N.mlp.gate_proj.weight` |
| 层内 RMSNorm | 56 | `0.input_layernorm.weight` shape (1024,) | `layers.N.input_norm.weight` |
| 终层 RMSNorm | 1 | `model.norm.weight` shape (1024,) | `norm.weight` |
| lm_head | 1 | `lm_head.weight` shape (151936, 1024) | `lm_head.weight` |

## 逐层清单示例（第 0 层，共 28 层同构）

| HF 权重名 | minivll 目标名 | 形状 | dtype |
|:---|:---|:---|:---|
| `model.layers.0.input_layernorm.weight` | `layers.0.input_norm.weight` | (1024,) | BF16 |
| `model.layers.0.mlp.down_proj.weight` | `layers.0.mlp.down_proj.weight` | (1024, 3072) | BF16 |
| `model.layers.0.mlp.gate_proj.weight` | `layers.0.mlp.gate_proj.weight` | (3072, 1024) | BF16 |
| `model.layers.0.mlp.up_proj.weight` | `layers.0.mlp.up_proj.weight` | (3072, 1024) | BF16 |
| `model.layers.0.post_attention_layernorm.weight` | `layers.0.post_norm.weight` | (1024,) | BF16 |
| `model.layers.0.self_attn.k_norm.weight` | `layers.0.attn.k_norm.weight` | (128,) | BF16 |
| `model.layers.0.self_attn.k_proj.weight` | `layers.0.attn.k_proj.weight` | (1024, 1024) | BF16 |
| `model.layers.0.self_attn.o_proj.weight` | `layers.0.attn.o_proj.weight` | (1024, 2048) | BF16 |
| `model.layers.0.self_attn.q_norm.weight` | `layers.0.attn.q_norm.weight` | (128,) | BF16 |
| `model.layers.0.self_attn.q_proj.weight` | `layers.0.attn.q_proj.weight` | (2048, 1024) | BF16 |
| `model.layers.0.self_attn.v_proj.weight` | `layers.0.attn.v_proj.weight` | (1024, 1024) | BF16 |

## 对账结论

**diff = 0**：期望 310 个权重，缺失 0、多出 0、形状不符 0，另知悉 1 个已知冗余（tied 却照存）。
