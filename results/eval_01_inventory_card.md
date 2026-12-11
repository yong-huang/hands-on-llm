# eval 01 · 评测对象目录（16 格注册表探针）

- 机器：arm64，macOS 27.2；Python 3.12.13
- 软件：MLX 0.32.2，mlx-lm 0.31.3，torch 2.14.0，httpx 0.28.1
- 注册表：eval/01_model_inventory/configs/models.yaml（16 格 = 3 家族 · 11 个权重实例 × 3 引擎，0.6B 小杯全交叉）
- 口径：温度 0、max_tokens 64、双问逐字比对
- 结论：READY 14｜UNSUPPORTED 2｜FAIL 0；生成时间 2026-12-08 15:51:14

## 一、断言账本

| 层 | 探针 | 观测值 | 判据 | 结果 |
|:---|:---|:---|:---|:---:|
| 注册 | 完整性 | mlx 端口 8321 被占用（探查会连到别人的服务） | id 唯一 / 路径在盘 / 端口空闲 | ❌ |
| Qwen3 | q06-mlx-bf16（mlx/bf16） | 就绪 1.8s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q06-mlx-4bit（mlx/4bit） | 就绪 1.7s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q06-llama-q4（llama/q4） | 就绪 1.0s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q06-mv-bf16（minivll/bf16） | 就绪 2.0s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q06-mv-int8（minivll/int8） | 就绪 3.1s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q06-mv-int4（minivll/int4） | 就绪 3.1s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q17-mlx-4bit（mlx/4bit） | 就绪 2.1s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q4b-mlx-4bit（mlx/4bit） | 就绪 2.1s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q4b-llama-q4（llama/q4） | 就绪 2.0s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| Qwen3 | q4b-mv-bf16（minivll/bf16） | 就绪 5.1s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| GLM-4 | glm-mlx-4bit（mlx/4bit） | 就绪 1.6s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| GLM-4 | glm-mv-4bit（minivll/4bit） | 加载阶段进程退出（3.0s，未带病运行）｜日志尾：~^^^^^^^^^^^^^^^^^^^^^^^^^^ ⏎ KeyError: 'layers.0.attn.q_norm.weight' ⏎ ERROR:    Application startup failed. Exiting. | 预期 unsupported | ✅ |
| DeepSeek | ds15-mlx-4bit（mlx/4bit） | 就绪 1.6s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| DeepSeek | ds15-mv-4bit（minivll/4bit） | 加载阶段进程退出（2.5s，未带病运行）｜日志尾：~~~^^^^^^^^^^^^ ⏎ KeyError: 'head_dim' ⏎ ERROR:    Application startup failed. Exiting. | 预期 unsupported | ✅ |
| DeepSeek | ds7-mlx-4bit（mlx/4bit） | 就绪 1.6s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |
| DeepSeek | ds7-llama-q4（llama/q4） | 就绪 2.0s｜两次温度 0 输出逐字一致 | 预期 ok | ✅ |

## 二、注册表总表

| 格 | 家族 | 引擎 | 精度 | 体积 GiB | 就绪 s | 结论 | 备注 |
|:---|:---|:---|:---|---:|---:|:---:|:---|
| q06-mlx-bf16 | Qwen3 | mlx | bf16 | 1.41 | 1.8 | READY | bf16 全精度锚点，4bit/量化格的对照基准 |
| q06-mlx-4bit | Qwen3 | mlx | 4bit | 0.33 | 1.7 | READY | 评测线主力档：4bit 是速度/内存甜点 |
| q06-llama-q4 | Qwen3 | llama | q4 | 0.37 | 1.0 | READY | GGUF Q4_K_M：llama.cpp 生态的对应档 |
| q06-mv-bf16 | Qwen3 | minivll | bf16 | 1.41 | 2.0 | READY | 自研引擎 bf16：engine 线产物的评测入口 |
| q06-mv-int8 | Qwen3 | minivll | int8 | 1.41 | 3.1 | READY | 自研 weight-only int8（启动时现场量化导出） |
| q06-mv-int4 | Qwen3 | minivll | int4 | 1.41 | 3.1 | READY | 自研 weight-only int4 |
| q17-mlx-4bit | Qwen3 | mlx | 4bit | 0.92 | 2.1 | READY | 中杯：judge 的 fallback 候选 |
| q4b-mlx-4bit | Qwen3 | mlx | 4bit | 2.12 | 2.1 | READY | 大杯主力：推理线/评测线的对照组模型 |
| q4b-llama-q4 | Qwen3 | llama | q4 | 2.33 | 2.0 | READY | 大杯 GGUF 档：长上下文实验用（llama ctx 可拉满） |
| q4b-mv-bf16 | Qwen3 | minivll | bf16 | 7.51 | 5.1 | READY | 大杯 × 自研引擎：加载最慢的一格，验证注册表覆盖到它 |
| glm-mlx-4bit | GLM-4 | mlx | 4bit | 4.94 | 1.6 | READY | 本机最大的本地模型：judge 的首选 |
| glm-mv-4bit | GLM-4 | minivll | 4bit | 4.94 | — | UNSUPPORTED | minivll 未映射 GLM 架构：应在加载阶段报错，不能带病运行 |
| ds15-mlx-4bit | DeepSeek | mlx | 4bit | 0.94 | 1.6 | READY | 推理型小杯（带 <think>）：评测判分要会处理思考段 |
| ds15-mv-4bit | DeepSeek | minivll | 4bit | 0.94 | — | UNSUPPORTED | Qwen2 架构不在 minivll 映射表：预期加载即拒 |
| ds7-mlx-4bit | DeepSeek | mlx | 4bit | 4.0 | 1.6 | READY | 推理型大杯 |
| ds7-llama-q4 | DeepSeek | llama | q4 | 4.36 | 2.0 | READY | 推理型大杯的 GGUF 档 |

## 三、怎么读这张卡
- READY = 服务就绪且温度 0 双问逐字一致：这格可以被后续实验放心引用。
- UNSUPPORTED = 按预期在加载阶段失败（minivll 只映射 Qwen3 dense 架构），失败方式本身就是断言。
- FAIL = 违反预期（该起没起 / 该挂没挂 / 两次输出不一致），先修再评。
- 后续实验从 configs/models.yaml 取被测对象，不写死路径；机器可读结果在 tmp/inventory.json。
