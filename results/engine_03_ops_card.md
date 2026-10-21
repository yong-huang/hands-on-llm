# engine 03 · 算子三件套对照报告（手写 vs transformers，fp32 atol=1e-5）

- 底座：Qwen3-1024h×28L，head_dim=128，rope_theta=1000000，rms_norm_eps=1e-06
- 对照对象：transformers 加载的 Qwen3 第 0 层模块与 rotary_emb（fp32，CPU）

## 验收 ①a：RMSNorm / QK-Norm

| 用例 | 最大绝对差 | allclose |
|:---|---:|:---:|
| RMSNorm prefill [4,32,h] | 0.000e+00 | ✅ |
| RMSNorm 任意 [8,h] | 0.000e+00 | ✅ |
| QK-Norm（q_norm，head_dim 维）| 0.000e+00 | ✅ |

## 验收 ①b：SwiGLU

| 用例 | 最大绝对差 | allclose |
|:---|---:|:---:|
| MLP [4,32,3072→h] | 0.000e+00 | ✅ |

## 验收 ①c：RoPE（prefill 路径 vs transformers 旋转式）

- 16 位置 × 16 头 × head_dim 128：最大绝对差 0.000e+00，✅ allclose

## 验收 ②：RoPE decode 单步 vs prefill 逐位

- 16 个位置逐个单步旋转后与 prefill 输出对比：最大绝对差 0.000e+00，✅ 完全一致
- 含义：解码时拿着「当前绝对位置」查同一张 cos/sin 表，结果与整段 prefill 逐位对齐——KV cache 增量更新（实验 07）的正确性前提

## 结论

✅ 全部断言通过
（容差依据：实验 01 精度卡；本对照全部在 fp32 CPU 上进行，1e-5 是「实现正确」级别的阈值）
