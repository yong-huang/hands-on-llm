# engine 04 · GQA Attention 对照报告（手写 naive vs transformers eager，fp32 atol=1e-4）

- 结构：hidden 1024，16 Q 头 / 8 KV 头（GQA 1:2），head_dim 128，rope_theta 1000000
- 参照：transformers Qwen3Attention（eager 路径，第 0 层真实权重，4D 加性因果 mask）

## 验收 ②：投影维度 reshape 单测

| 断言 | 结果 | 实际 |
|:---|:---:|:---|
| q_proj 权重 [nh*hd, hidden] | ✅ | (2048, 1024) |
| nh*hd ≠ hidden（坑就在这） | ✅ | 16×128=2048 vs 1024 |
| o_proj 消费 [.., nh*hd] | ✅ | (1024, 2048) |
| k/v_proj 权重 [nkv*hd, hidden] | ✅ | (1024, 1024) |

## 验收 ①：prefill 端到端 vs transformers eager

- 12 token、因果 mask、GQA 16Q/8KV：最大绝对差 0.000e+00，✅ allclose
- 该对照同时钉死：投影 reshape、QK-Norm 顺序（RoPE 前）、GQA 分组、causal mask、scaling = 1/sqrt(head_dim) 五处实现细节

## 验收 ③：decode 单步（带 KV 过去）== prefill 对应行

- prefill 8 token 后单步 decode 第 9 个：最大绝对差 9.537e-06，✅ 自洽
- prefill 的 K/V 前 8 行 == 全量 prefill 的前 8 行：最大绝对差 0.000e+00，✅ K/V 增量稳定
- 含义：缓存旧 K/V 不因新 token 而变、新 token 拼上去就能算——实验 07 KV cache 的正确性就建立在这两条性质上

## 结论

✅ 全部断言通过
- prefill vs HF 为 0.000e+00（同权重同输入同算式）；decode 自洽为 ~1e-5 量级，来源是「12 键带 mask 求和」与「9 键直接求和」的浮点顺序差，1e-4 阈值内
- 以上均为 fp32 CPU
