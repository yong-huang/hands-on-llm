# 推理实验档案 · 数据附录（收集于 2026-09-15 11:35:13）

全部结论可在 results/ 原卡复核；本附录只保留表格主体。

## 性能基线卡（`results/baseline_card.md`）

| 模型 | 平均 TTFT (ms) | 平均 decode (tok/s) | 峰值内存 (GB, 长上下文题) |
|---|---|---|---|
| Qwen3-0.6B-4bit | 88 | 467.0 | 0.81 |
| Qwen3-1.7B-4bit | 90 | 225.6 | 1.52 |
| Qwen3-4B-Instruct-2507-4bit | 122 | 107.7 | 2.76 |

## GGUF 量化三角卡（`results/gguf_quant_card.md`）

| 档位 | 体积 | prefill (t/s) | decode (t/s) | 困惑度 | 定位 |
|---|---|---|---|---|---|
| Q4_K_M | 2.3G | 2657.63 | 90.96 | 18.21 | 社区甜点：k-quant 中等块 + 重要张量用 6bit，质量/体积平衡点 |
| Q5_K_M | 2.7G | 2541.40 | 80.25 | 17.63 | 比 Q4_K_M 多约 0.4GB，困惑度更低，速度几乎不损失 |
| Q8_0 | 4.0G | 2710.87 | 58.06 | 17.75 | 8bit 简单缩放：近无损参考档，测质量上限用 |

## MLX vs GGUF 对比卡（`results/mlx_gguf_card.md`）

| 格式/档位 | 体积 | 生成速度 | 峰值内存 | 说明 |
|---|---|---|---|---|
| MLX-4bit(社区) | 2.1G | 107.0 tok/s | 2.17 GB | 4bit/8bit affine, group 64 |
| MLX-4bit(自转) | 2.1G | 106.9 tok/s | 2.17 GB | 4bit/8bit affine, group 64 |
| MLX-8bit(自转) | 4.0G | 60.4 tok/s | 4.04 GB | 4bit/8bit affine, group 64 |
| GGUF-Q4_K_M | 2.3G | 91.11 t/s | — | k-quant，跨平台生态 |
| GGUF-Q8_0 | 4.0G | 57.61 t/s | — | k-quant，跨平台生态 |

## 并发压测卡（`results/concurrency_card.md`）

| 并发 | 吞吐 (tok/s) | TTFT P50 (ms) | P90 (ms) | P99 (ms) | 错误 |
|---|---|---|---|---|---|
| 1 | 79.8 | 59 | 184 | 184 | 0 |
| 2 | 125.7 | 80 | 210 | 210 | 0 |
| 4 | 189.4 | 137 | 268 | 268 | 0 |
| 8 | 187.4 | 2514 | 2637 | 2642 | 0 |

## KV Cache 账本（`results/kv_cache_card.md`）

| 上下文 tokens | KV 理论 (GB) | KV 实测 (GB) | 误差 | 活跃内存 (GB) | TTFT (ms) |
|---|---|---|---|---|---|
| 510 | 0.070 | 0.070 | 0.4% | 2.18 | 252 |
| 1,024 | 0.141 | 0.141 | 0.2% | 2.38 | 377 |
| 2,048 | 0.281 | 0.282 | 0.1% | 2.60 | 678 |
| 4,096 | 0.562 | 0.563 | 0.0% | 2.91 | 1363 |
| 8,192 | 1.125 | 1.125 | 0.0% | 3.32 | 3000 |

## 本机三框架一句话定位（实测口径）

- **llama.cpp**（GGUF）：服务化、跨平台分发、agent 后端。decode Q4_K_M 91 t/s（实验 05/06 llama-bench）。
- **MLX-LM**（safetensors(affine 量化)）：本机脚本内嵌、实验原型、Python 生态。decode 4bit 107 t/s（实验 06，本机最快）。
- **ollama**（GGUF（llama.cpp 壳））：个人桌面助手、快速换模型。decode 4B 91 t/s（实验 02 --verbose）。
- **vLLM**（safetensors(AWQ/GPTQ/FP8)）：Linux + GPU 的线上高吞吐服务。PagedAttention 显存分页、continuous batching、prefix hashing；吞吐导向
- **SGLang**（safetensors）：复杂调度与结构化输出场景的 GPU 服务。RadixAttention 前缀树缓存、结构化输出快；复杂调度导向