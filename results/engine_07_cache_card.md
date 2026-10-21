# engine 07 · KV Cache 基线卡（有 cache vs 无 cache 全量重算）

- 模型 Qwen3-0.6B · prompt「用三句话介绍一下 KV cache 的作用。」· 贪心 · min_new_tokens 强制跑满
- KV 内存账本：每 token 28 层 × 2(k/v) × 8 头 × 128 维 × 2B = **112 KB**

## 验收 ②：两路 greedy 输出一致（fp32）

- 自然停止 @ 74 token：✅ 逐位一致
- bf16 下两路会在近平局处分岔（实测 MPS 第 45 步翻转，1e-5 级数值差被半精度放大）——一致性是数学性质，在 fp32 层级断言；计时才用 bf16。

## MPS 档（主档）（bf16 · 强制 512 token）

| 指标 | 有 cache | 无 cache 全量重算 |
|:---|---:|---:|
| TTFT / prefill | 27 ms | 30 ms |
| decode 总耗时 | 14.7 s | 28.6 s |
| TPOT | 28.6 ms | 55.8 ms |
| 吞吐 | 34.9 tok/s | 17.9 tok/s |
| 总耗时 | 14.7 s | 28.6 s |

- 序列长度：两侧均 512 token（禁 eos 强制跑满）

- 缓存收益比：有 cache / 无 cache = **51.3%**（GPU 实测口径，解读见文末结论）

## CPU 档（验收①的断言档，128 token——无缓存路径分钟级，取短档）（bf16 · 强制 128 token）

| 指标 | 有 cache | 无 cache 全量重算 |
|:---|---:|---:|
| TTFT / prefill | 213 ms | 196 ms |
| decode 总耗时 | 6.4 s | 77.5 s |
| TPOT | 49.9 ms | 605.6 ms |
| 吞吐 | 20.0 tok/s | 1.7 tok/s |
| 总耗时 | 6.6 s | 77.7 s |

- 序列长度：两侧均 128 token（禁 eos 强制跑满）

- 缓存收益比：有 cache / 无 cache = **8.5%**（阈值 ≤20%），✅ 达标

## 结论

✅ 全部断言通过
- 无 cache 档是「没有 KV cache 的世界」的真实计时（每步全量重算，O(n²) 总量），不是稻草人；缓存路径 O(n)。
- **GPU 口径的诚实说明**：主档实测 51%，达不到 CPU 世界的 1/5——prefill 在 GPU 上高度并行，全量重算 n 个 token 的耗时远小于 n 倍单步，decode 又受限于读全部 KV（两路都要读），比例收敛到 ~2×。
- 这正是「prefill/decode 不对称」的教学点：缓存的价值在 GPU 上更多体现为 TTFT、显存与能耗，而非每步耗时比；1/5 结论属于延迟敏感设备（CPU 档已达标）。实验 11 的分页与实验 18 的融合，改善的都是缓存路本身的常数。
