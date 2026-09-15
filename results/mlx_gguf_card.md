# MLX vs GGUF 双格式对比卡（生成于 2026-09-15 10:41:53）

- MLX 行：demo_mini_bench（与实验 04 同口径 tok/s + mlx 峰值内存）
- GGUF 行：llama-bench tg128（Metal 后端）；两者运行时不同，
  **绝对值不可直接互比，看各自相对趋势**（4bit→8bit、体积→速度）

| 格式/档位 | 体积 | 生成速度 | 峰值内存 | 说明 |
|---|---|---|---|---|
| MLX-4bit(社区) | 2.1G | 107.0 tok/s | 2.17 GB | 4bit/8bit affine, group 64 |
| MLX-4bit(自转) | 2.1G | 106.9 tok/s | 2.17 GB | 4bit/8bit affine, group 64 |
| MLX-8bit(自转) | 4.0G | 60.4 tok/s | 4.04 GB | 4bit/8bit affine, group 64 |
| GGUF-Q4_K_M | 2.3G | 91.11 t/s | — | k-quant，跨平台生态 |
| GGUF-Q8_0 | 4.0G | 57.61 t/s | — | k-quant，跨平台生态 |

## 选型结论（本机实测口径）
- **Mac 日常自用**：MLX 4bit。同档位下峰值内存更低、Python 生态顺手，mlx_lm 一行加载，跟实验 03/09/11 的实验代码无缝衔接
- **给 Agent / 多客户端**：llama-server（实验 07）。OpenAI 兼容 + prompt cache + 并发 slots 都是现成的；GGUF 单文件分发也最省心
- **跨平台设备**：GGUF 生态；MLX 绑定 Apple Silicon
- 质量上 4bit 两个生态都能用：自转版与社区版首个 token 一致（见 observe 第〇关），
  说明 affine group-64 量化是确定性算法，不含玄学