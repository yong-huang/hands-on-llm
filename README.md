# hands-on-llm · LLM 推理服务 13 实验动手系列

> 在一台 Mac 上，从下载第一个权重文件开始，到量化、双框架服务化、KV cache、
> 并发压测、投机解码，最终跑起一个过压测的 OpenAI 兼容推理服务。**每个实验都可
> 真实跑通**：clone → 跑脚本 → 看到与文档一致的输出。规划文档见
> [`docs/llm_inference.md`](docs/llm_inference.md)（微调姊妹线见
> [`docs/llm_finetune.md`](docs/llm_finetune.md)）。

## 这是什么

- **领域**：LLM 推理服务工程（不是训练，不是微调）——模型的下载与解剖、采样
  行为、量化压缩、KV cache、服务化与压测、投机解码。
- **算力约束**：Mac 单机（Apple Silicon，MLX + llama.cpp 双框架）。已在
  **M5 Pro / 64GB** 全程实测；16/32GB 档的模型取舍见实验 01 的档位表。
- **对照组主线**：同一底座模型 **Qwen3-4B-Instruct-2507**（4bit 版为主力）贯穿
  13 个实验，实验 04 产出《性能基线卡》，之后每个优化都和它对比。
- **四种视角互相印证**：README 讲为什么、configs 讲声明什么、脚本讲怎么做、
  架构图讲长什么样——每个实验目录内自成一体。

## 环境要求

| 依赖 | 用途 | 检查 |
|---|---|---|
| Apple Silicon Mac（16GB+ 统一内存） | 全部实验 | `sysctl hw.memsize` |
| macOS 26 / 15+（Metal） | GPU 推理 | `sw_vers` |
| bash 3.2+（macOS 自带即可） | 实验脚本 | `bash --version` |
| `uv`（推荐）或 anaconda | Python 环境隔离 | `which uv` |
| llama.cpp、ollama（brew 装） | 实验 02/05-10 | `llama-server --version && ollama --version` |

环境初始化是**实验 01 的一部分**：`inference/01_hw_tier/hw_tier.sh` 会自动创建
`~/venvs/llmlab`（python 3.12）并装好 `mlx-lm` / `modelscope` / `huggingface_hub`
等依赖。国内网络的回落策略（hf-mirror / ModelScope / tuna pip 源）都封装在
[`scripts/load_resources.sh`](scripts/load_resources.sh)。

## 实验总表

| # | 实验 | 一句话目标 | 状态 |
|---|---|---|---|
| 01 | [硬件定档与工具链](inference/01_hw_tier/README.md) | 实测内存定档，立起 MLX/llama.cpp/ollama 三条路线 | ✅ |
| 02 | [第一个本地模型](inference/02_first_model/README.md) | 解剖权重文件，双路线跑出第一句话 | ✅ |
| 03 | [Tokenizer 与采样参数](inference/03_tokenizer_sampling/README.md) | 打开黑盒：token ≠ 字，采样器决定「选哪个」 | ✅ |
| 04 | [性能基线卡](inference/04_perf_baseline/README.md) | prefill/decode 分离计时，产出全系列对照组 | ✅ |
| 05 | [GGUF 量化家族](inference/05_gguf_quant/README.md) | Q4_K_M/Q5_K_M/Q8_0 三档：体积/速度/质量三角 | ✅ |
| 06 | [MLX 量化与双格式对比](inference/06_mlx_quant/README.md) | 4bit/8bit affine 量化，GGUF vs MLX 同档对齐 | ✅ |
| 07 | [llama.cpp server](inference/07_llamacpp_server/README.md) | OpenAI 兼容端点 + prompt cache 命中实测 | ✅ |
| 08 | [MLX-LM server 与双框架对比](inference/08_mlx_server/README.md) | 两套服务同一套压测，给出选型结论 | ✅ |
| 09 | [KV Cache 原理与实验](inference/09_kv_cache/README.md) | 内存公式实测验证，长上下文的账本 | ✅ |
| 10 | [并发压测](inference/10_concurrency/README.md) | 1-8 并发梯度，吞吐-延迟权衡与并发甜点 | ✅ |
| 11 | [投机解码](inference/11_speculative/README.md) | 小模型起草大模型验证：接受率与加速比 | ✅ |
| 12 | [推理框架横向选型笔记](inference/12_framework_notes/README.md) | llama.cpp/MLX/Ollama 实测 + vLLM/SGLang 要点 | ✅ |
| 13 | [🏁 服务化收官 + 推理实验档案](inference/13_capstone/README.md) | 最优组合过压测，13 实验数据一条故事线 | ✅ |

（✅ = 脚本与文档已在同配置机器全程实测；⏳ = 规划完成待实现）

## 学习路线

```
地基(01-04)          量化与双框架(05-08)      推理优化进阶(09-11)      服务化收官(12-13)
定档→跑模型→         GGUF/MLX 量化→          KV cache→并发→          选型笔记→
采样→基线卡          双框架服务               投机解码                 🏁服务+档案
```

- **每天 2-3 小时，4 周走完**：第 1 周 01-04，第 2 周 05-08，第 3 周 09-11，
  第 4 周 12-13（周计划来自 [docs/llm_inference.md](docs/llm_inference.md)）。
- **每个实验的固定节奏**：`./xxx.sh`（创建→观察→清理完整生命周期）、README
  编号章节、configs 声明式配置、images/ 架构图三件套（交互 HTML + 双主题 SVG）。
- **每个实验都能回答一个"为什么"**：为什么统一内存是命根子、为什么中文贵、
  为什么 top-p 是默认、为什么 Q4_K_M 是甜点、为什么接受率低时投机解码负优化…

## 快速开始

```bash
git clone https://github.com/hyhit/hands-on-llm.git && cd hands-on-llm
cd inference/01_hw_tier && ./hw_tier.sh        # 定档 + 装环境（全系列的前置）
cd ../02_first_model && ./first_model.sh  # 下载 Qwen3 小杯，双路线对话
```

之后按编号推进即可；每个实验的 README 自带「快速开始」与「深入要点」。

## 微调姊妹线（finetune/）

以推理线的环境与基线为前置，用 MLX QLoRA 把 Qwen3-4B 微调成 **Godot 游戏开发
问答模型**——数据集构造到 Ollama 上线，8 个实验走完整闭环。
规划全文见 [`docs/llm_finetune.md`](docs/llm_finetune.md)。

| # | 实验 | 一句话目标 | 状态 |
|---|---|---|---|
| 01 | [LoRA 数学直觉 + smoke run](finetune/01_lora_smoke/README.md) | 参数量手算零误差对账 + 100 步管线验证 | ✅ |
| 02 | [领域数据集构造](finetune/02_dataset/README.md) | Godot 问答 120 条：清洗/质检/切分 90/20/10 | ✅ |
| 03 | [QLoRA 正式训练](finetune/03_qlora_train/README.md) | 600 步真训：loss 曲线三段判读 + checkpoint | ✅ |
| 04 | [微调评估](finetune/04_eval/README.md) | 领域/通用 10 题前后对比 + 遗忘检查（检出 1 例，附整改预案） | ✅ |
| 05 | [超参小实验](finetune/05_hyperparams/README.md) | r×lr 网格 + 数据混合整改复测 | ✅ |
| 06 | [合并与导出 GGUF](finetune/06_export_gguf/README.md) | fuse → GGUF Q4_K_M → llama.cpp 验证 | ✅ |
| 07 | [Ollama 打包发布](finetune/07_ollama_package/README.md) | Modelfile + 领域 SYSTEM 人设 | ✅ |
| 08 | [🏁 你的模型上线 + 微调实验档案](finetune/08_capstone/README.md) | OpenAI 服务过压测 + 8 实验故事线 | ✅ |

**已披露的诚实结论**（实验 04）：首版 600 步在 90 条样本上过拟合——领域改善率
5/10、通用回退 1 例，整改预案（混入通用数据 / 降 lr / 收窄层数）已写入报告，
将在实验 05 网格实验中复测。

## AI Infra 线（infra/）

第三条姊妹线：AI 基础设施 20 项（GPU 计算 → K8s 编排 → 编排补强 → 推理服务化与网关 →
综合平台）。原清单按 NVIDIA/CUDA 编写，本仓库在 **Apple Silicon 上平行迁移到
Metal/MLX**（每实验附 CUDA↔Metal 对照表），K8s 线用 KWOK 模拟；2026-09 由 30 项
精简为 20 项（去重推理系列已覆盖项、砍除 Mac 不可跑项），规划全文见
[`docs/llm_infra.md`](docs/llm_infra.md)。

| # | 实验 | 一句话目标 | 状态 |
|---|---|---|---|
| 01 | [Metal 设备查询](infra/01_metal_device/README.md) | 设备信息 + CUDA↔Metal 对照 + 双框架带宽基线 | ✅ |
| 02 | [向量加法 Kernel](infra/02_vector_add_kernel/README.md) | 手写 Metal Kernel，三方对垒（CPU/内置/手写） | ✅ |
| 03 | [并行归约](infra/03_reduction/README.md) | 两段式归约：正确但慢 100 倍的框架价值课 | ✅ |
| 04 | [GEMM 优化](infra/04_gemm_tiling/README.md) | 朴素比 BLAS 慢 2 万倍；分块内核快 110 倍 | ✅ |
| 05 | [性能分析](infra/05_profiler/README.md) | torch.profiler 解剖 Transformer Block 热点 | ✅ |
| 06 | 容器化训练 | Docker CPU 镜像内完成训练 | ✅ |
| 07 | Kind 集群 + GPU 资源 | 仿真 GPU 上报 + Pod 调度验证 | ✅ |
| 08 | GPU Pod 调度 | 恰好满足 vs 超卖的调度行为对比 | ✅ |
| 09 | Kueue 队列 | 配额内排序：3 个 Job 跑 2 等 1 | ✅ |
| 10 | KWOK 模拟集群 | 100 节点 800 卡的调度压力测试 | ✅ |
| 11-20 | 后续三阶段 | 存储/观测补强、推理服务化与网关、综合平台 | ⏳ |

**原清单中 Mac 跑不了的项**（已从 20 项规划中砍除，待有 GPU 环境可启用；完整去留见
[`docs/llm_infra.md`](docs/llm_infra.md) 文末调整记录）：

| 原清单项目 | Mac 跑不了的原因 | 去向 / 替代 |
|---|---|---|
| vLLM 部署与调优、SGLang、三引擎 Benchmark（原 11/13/15/20） | 依赖 CUDA，Apple Silicon 不可用 | 选型知识已由 [推理框架选型笔记](inference/12_framework_notes/README.md) 覆盖 |
| Triton Inference Server（原 12） | 无 macOS 支持 | 砍除 |
| FlashAttention 复现（原 18） | 依赖 CUDA / Triton-GPU | 分块思想已由 [GEMM tiling 实验](infra/04_gemm_tiling/README.md) 讲透 |
| PD 分离架构（原 28）、AIBrix 多集群（原 30） | 需要 GPU 集群 | prefill/decode 概念见推理系列实验 04/09/13 |
| 可观测性中的 eBPF（原 29 部分） | macOS 无 eBPF | OpenTelemetry 追踪保留为新项目 20 |
| KAgent 多 Agent 编排（原 24） | 生态早期，与 MCP/Dify 概念重叠 | 概念由新项目 16/17 覆盖 |

另：原 16（KV cache）/ 17（量化）/ 19（投机解码）三项不是跑不了，而是推理系列已用
Mac 可跑方式实现（`inference/09`、`inference/05+06`、`inference/11`），清单中改为交叉引用。

## 引擎开发线（engine/）

第四条线，视角与前两条互补：inference 线是「**用**现成引擎」，这条线是「**造**引擎」——
Python + PyTorch 从零手写，20 个实验共同生长为自研引擎 **minivll**（手写 Qwen3 前向 →
采样与 KV cache → PagedAttention 与连续批处理 → OpenAI 兼容服务 → 投机解码 → 过压测收官）。
架构以 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 为主要参照，规划全文见
[`docs/llm_engine_dev.md`](docs/llm_engine_dev.md)。

| # | 实验 | 一句话目标 | 状态 |
|---|---|---|---|
| 01 | [工程骨架与权重文件](engine/01_weights_skeleton/README.md) | 零张量加载完成 311 个权重对账 diff=0 + 三精度容差卡 | ✅ |
| 02 | [Tokenizer](engine/02_tokenizer_bpe/README.md) | 自训 BPE 1MB 语料 roundtrip + Qwen 薄封装 + chat template 逐字符对齐 | ✅ |
| 03 | [算子三件套](engine/03_ops_trio/README.md) | 手写 RMSNorm/RoPE/SwiGLU 与 transformers 逐位对齐（max diff 全 0） | ✅ |
| 04 | [GQA Attention](engine/04_gqa_attention/README.md) | 手写注意力子层 vs HF eager 逐位对齐 + decode 自洽（KV 增量性质） | ✅ |
| 05 | [⛓️ 完整前向](engine/05_first_forward/README.md) | 28 层组装成手写 Qwen3ForCausalLM，bf16 logits 0.000e+00 + 100 token 逐位一致 | ✅ |
| 06 | [采样器全家桶](engine/06_sampler/README.md) | 五处理器链 + 种子可复现：八项断言全绿，top_p→0 精确退化贪心 | ✅ |
| 07 | [KV Cache v1](engine/07_kv_cache/README.md) | fp32 两路贪心逐位一致 + CPU 收益比 8.5%（1/5 达标）+ GPU 不对称实测 | ✅ |
| 08 | [Prefix KV 复用](engine/08_prefix_cache/README.md) | 1K 前缀二次请求 TTFT 降 76.3%（fp32 逐位一致） | ✅ |
| 09 | [分块 Attention](engine/09_flash_attn/README.md) | online softmax 实证：8K 峰值 8.66 GB→344 MB（4.0%）+ SDPA 对照 | ✅ |
| 10 | [Weight-only 量化](engine/10_quantize/README.md) | RTN int8/int4 亲手量化：体积 29.4%/20.5%、单步一致率 95.9% | ✅ |
| 11 | [⛓️ PagedAttention](engine/11_paged_attention/README.md) | BlockManager + 分页 KV：万次压测守恒、乱序布局 gather 逐字节一致 | ✅ |
| 12 | [CoW 前缀共享](engine/12_cow_prefix/README.md) | 引用计数 + fork + CoW：8 请求共享前缀仅占 16.2% 块（fp32 逐位一致） | ✅ |
| 13 | [调度器](engine/13_scheduler/README.md) | 连续批处理：50 泊松请求无死锁无饿死 + 时间线图 | ✅ |
| 14 | [Varlen 批前向](engine/14_varlen_batch/README.md) | 8 序列一次 forward：teacher-forced 数值等价 + 批 8 耗时 10.8% | ✅ |
| 15 | [⛓️ AsyncEngine 与 OpenAI API 服务](engine/15_async_api/README.md) | SDK 4 路并发流式全绿 + 流式拼接逐字符一致 4/4 + 并发耗时 37%（第三阶段收官） | ✅ |
| 16-20 | 投机解码 ×2 / 性能工程 / 基准套件 / 🏁 过压测收官 | 500 请求压测 + 对照 nano-vLLM 复盘 | ⏳ |

## AI Gateway 线（gateway/）

第五条线，视角与 engine 线互补：engine 在进程内**造推理引擎**，这条线在进程外
**造流量网关**——流式透传、多供应商接入、负载均衡与重试熔断、限流排队、Token
计量与缓存、安全护栏、可观测运维、MCP 网关，全部亲手实现为一个自研网关
**minigw**，末段用 LiteLLM / Higress / APISIX 做产品对照。31 个实验，全部
Mac 本机可跑、零云依赖，规划全文见 [`docs/llm_gateway.md`](docs/llm_gateway.md)。

| # | 实验 | 一句话目标 | 状态 |
|---|---|---|---|
| 01 | [反向代理骨架](gateway/01_proxy_skeleton/README.md) | 透传 + SSE 字节级转发：602 事件逐字符一致、串行附加延迟 3.97ms | ✅ |
| 02 | [三供应商协议翻译](gateway/02_providers_translate/README.md) | 统一 OpenAI 门面 ×3 原生方言：30/30 schema、三故障归一、流式三形态一个出口 | ✅ |
| 03 | [模型注册表](gateway/03_model_registry/README.md) | 配置即路由：5 模型聚合、未登记 404、qwen-mini 20/20 命中小杯 | ✅ |
| 04 | [虚拟 API Key 与鉴权](gateway/04_api_keys/README.md) | 认证 401 / 授权 403 / 轮换 5 连发 401 / dump 零泄漏 | ✅ |
| 05 | [⛓️ 故障注入 mock + 基线卡](gateway/05_mock_and_baseline/README.md) | 七故障矩阵 + 干净基线：附加延迟 p50 24.56ms、TTFT 差 0.58ms | ✅ |
| 06 | [负载均衡策略](gateway/06_load_balancing/README.md) | RR 10/10/10 · 加权 180/90/30 零偏差 · EWMA 99% 避慢 · 在途差 ≤1 | ✅ |
| 07 | [超时、重试与回退链](gateway/07_retry_fallback/README.md) | 503→恰好 3 次 · Retry-After 2.00s · 流式幂等边界 · 回退标注 | ✅ |
| 08 | [熔断与健康检查](gateway/08_circuit_breaker/README.md) | 三态机 0.6ms 快速失败 · 单探测 · kill 实测 10s 摘除 2s 恢复 | ✅ |
| 09 | [限流](gateway/09_rate_limiting/README.md) | RPM/TPM 双维令牌桶：第 11 个 429+Retry-After、TPM 预检零上游调用 | ✅ |
| 10 | [并发控制与优先级排队](gateway/10_admission_queue/README.md) | 容量 2 峰值恰 2 · 插队早于 6/8 · aging 反超 17 个晚到者 | ✅ |
| 11 | [⛓️ 金丝雀与混沌演练](gateway/11_canary_chaos/README.md) | 10.0% 粘性零漂移 · 影子 100 副本 · 9/30 自动暂停客户端零感 | ✅ |
| 12 | [Token 计数与用量账本](gateway/12_token_ledger/README.md) | 同族分词器预估 0.00% 偏差 · 对账 diff=0 · 上下文守卫零调用 | ✅ |
| 13 | [成本计价与预算](gateway/13_cost_budget/README.md) | $0.000360 精确对账 · 日预算硬停零调用 · 未知模型可见的免费 | ✅ |
| 14 | [精确缓存](gateway/14_exact_cache/README.md) | 第二次 hit 上游零调用 · temp>0 绕过 · 50% 重复消除 · 伪流式回放 | ✅ |
| 15 | [语义缓存](gateway/15_semantic_cache/README.md) | bge-m3 标定阈值 0.80 · 改写 20/20 命中 · 零误命中 · p50 0.7ms | ✅ |
| 16 | [PII 脱敏与还原](gateway/16_pii_guard/README.md) | 25/25 检出 · 明文残留 0 · 占位符 100% 还原 · 干扰项误检 1 | ✅ |
| 17 | [Prompt 注入检测](gateway/17_injection_guard/README.md) | holdout 20/20 检出 · 误杀 0 · p50 0.4ms · 攻击零透传 | ✅ |
| 18 | [提示词模板与装饰](gateway/18_prompt_template/README.md) | 20 渲染逐字符一致 · 三错误码分界 · 禁用即下线 | ✅ |
| 19 | [流式安全响应变换](gateway/19_stream_transform/README.md) | 1000 次跨 chunk 剥离零失败 · JSON 重试恰 2 次 · 附加 0.15ms | ✅ |
| 20 | [可观测基线](gateway/20_observability/README.md) | 日志 12 字段缺 0 + PII 泄漏 0 · 回放精确 1 行 · metrics+trace 贯穿 | ✅ |
| 21-22 | [Prometheus 指标](docs/llm_gateway.md) + [中间件追踪](docs/llm_gateway.md) | 合并进项目 20 验收（counter/histogram + trace 贯穿） | ✅ |
| 23 | [Admin API 与热更新](gateway/23_admin_hotreload/README.md) | key 15ms 可用 · 热更新不重启 · 5193 请求零错 · 坏 YAML 拒收 | ✅ |
| 24 | [多实例高可用](gateway/24_multi_instance/README.md) | Redis INCR 共享限流 · 跨实例缓存 · kill 接管 | ✅ |
| 24-31 | 多实例 / MCP / 性能工程 / 🏁四方对照收官 | 每阶段一个 ⛓️ 集成点，详见清单 | ⏳ |

## 软件栈测试线（qa/）

第六条线，视角是「测」：前面几条线都在造（推理服务、引擎、网关），这条线把它们的产物当被测对象，回答「没有芯片，怎么给 AI 推理芯片的软件栈做测试」。

每一层拿 Mac 上的现成件顶替（MLX 当 Runtime、MPS 与手写 Metal kernel 当算子库、`mx.compile` 当图编译器、IOKit 当 Driver），在替身栈上从下往上搭测试体系：算子级正确性验证、容差标定、模型级精度定位，再往上是性能基准、兼容性矩阵、CI 与发布门禁。

14 项必做 + 6 项选做，全部 Mac 本机可跑、零云依赖，规划全文见 [`docs/llm_stack_qa.md`](docs/llm_stack_qa.md)。

| # | 实验 | 一句话目标 | 状态 |
|---|---|---|---|
| 01 | [替身芯片栈地形图](qa/01_stack_map/README.md) | 六层探查 24 条断言全绿；实测 MLX 的 GPU fp32 matmul 是 fp16 精度乘（相对误差 7.7e-4） | ✅ |
| 02 | [算子正确性验证框架](qa/02_ops_verify/README.md) | 420 格矩阵对标 CPU fp64，426 条全绿；4/4 变异体检出，其中 3 个在随机输入下是绿的 | ✅ |
| 03 | [容差标定](qa/03_tolerance/README.md) | 63 个组合从误差分布推出 atol/rtol，两重交叉验证误报 0（全量 428 条全绿） | ✅ |
| 04 | [精度异常定位](qa/04_precision_locate/README.md) | 逐层对拍 + 二分：5/5 缺陷定位到层与子模块，2 个在模型级看不出来 | ✅ |
| 05 | [LLM 推理基准测试](qa/05_bench/README.md) | mock 标定偏差 1.0% → 18 组矩阵；抓出客户端走代理（数字差 3 倍）与 mlx_lm.server 监听队列=5 的接入层缺陷 | ✅ |
| 06 | [性能回归判定与噪声治理](qa/06_perf_gate/README.md) | 双条件判定（幅度>max(floor,k×CV) + 置换检验）：mock 检出 10/10、误报 0/20；真服务噪声 +11.6%（CPU 负载）/ +4.5%（热漂移） | ✅ |
| 07 | [性能剖析](qa/07_profiler/README.md) | 4 个植入缺陷全部 ≥1.5×（最高 10.4×）；与 Perfetto trace_processor 交叉验证 Top3 一致、误差 0.000% | ✅ |
| 08 | [稳定性](qa/08_soak/README.md) | 泄漏检出 11s 报警 / 对照 0 误报；故障注入抓到 21/50 畸形请求被断连不回 400；2h 长稳按波形分段定位：并发 4 段 0 错误、并发 16 段 33.77% 拒连（backlog 根因） | ✅ |
| 09 | [兼容性矩阵](qa/09_compat/README.md) | 21 格 × 六步：PASS 15 / FAIL 4 / UNSUPPORTED 2；抓到 llama q5/q4 量化改变输出（一致率 59%/21%）与 minivll int4 输出退化 | ✅ |
| 10 | [vLLM 插件架构与无卡 CI](qa/10_vllm_platform/README.md) | Platform 抽象三后端 + 22 条接入测试点清单；无卡容器实测 74 通过 / 0 失败 / 4 跳过（90 秒） | ✅ |
| 11 | [Jenkins / GitLab CI](qa/11_ci_cd/README.md) | 双 agent 分层流水线（PR 分钟级 / nightly 全量）；compose + init.groovy.d 引导即代码，控制器实跑通过 | ✅ |
| 12 | [Linux 容器与 RDMA 拓扑](qa/12_linux_rdma/README.md) | RDMA 语义模拟器 14 用例全绿 + 日志三问分析器 + Ubuntu 24.04 容器差异实测 | ✅ |
| 13 | [发布质量门禁](qa/13_release_gate/README.md) | 六类准则逐条判定：collect 实拦（compat 71% + 长稳缺失），regress 三条注入全部命中 | ✅ |
| 14 | 🏁 [分层测试体系蓝图 + 30 问速答卡](results/stackqa_14_blueprint.md) | 蓝图 6 层×7 列全引用实测数字；JD 8 条职责逐条映射；追问演练两轮文字稿 | ✅ |
| 15-20 | 选做（Metal capture / 真机 24h / Soft-RoCE / RobotFramework） | 详见清单 | ⏳ |

## 仓库结构

```
hands-on-llm/
├── README.md                 # 本文件：总目录 + 学习路线
├── docs/
│   ├── llm_inference.md      # 本系列的规划清单（13 项目学习清单）
│   ├── llm_finetune.md       # 姊妹线：LLM 微调 8 项目清单
│   ├── llm_infra.md          # 姊妹线：AI Infra 20 项目清单
│   ├── llm_engine_dev.md     # 姊妹线：推理引擎开发 20 项目清单
│   ├── llm_gateway.md        # 姊妹线：AI Gateway 31 项目清单
│   └── llm_stack_qa.md       # 姊妹线：AI 推理芯片软件栈测试 20 项目清单
├── inference/                     # 实验目录：两位编号 + 下划线短名
│   ├── 01_hw_tier/           #    hw_tier.sh + README + configs/ + images/
│   ├── 02_first_model/
│   ├── 03_tokenizer_sampling/
│   ├── 04_perf_baseline/
│   ├── 05_gguf_quant/ … 13_capstone/
├── finetune/                 # 微调姊妹线（MLX QLoRA，8 实验）
│   ├── 01_lora_smoke/ … 08_capstone/
├── infra/                    # AI Infra 线（Metal/K8s/服务，20 实验规划，已完成 10）
│   ├── 01_metal_device … 10_kwok_scale/
├── engine/                   # 引擎开发线（从零造迷你 vLLM，20 实验规划，已完成 15）
│   ├── minivll/              #    自研引擎包：20 个实验共同生长的载体
│   ├── 01_weights_skeleton/  #    权重对账 + 三精度容差卡（✅）
│   ├── 02_tokenizer_bpe … 06_sampler/   #    BPE → 算子 → GQA → ⛓️28 层前向 → 采样器（✅）
│   ├── 07_kv_cache … 10_quantize/       #    KV cache / 前缀复用 / 分块 attention / 量化（✅）
│   ├── 11_paged_attention … 14_varlen_batch/  #    分页 KV / CoW / 调度器 / varlen 批前向（✅）
│   └── 15_async_api/         #    ⛓️ AsyncEngine + OpenAI 兼容服务（✅ 第三阶段收官）
├── gateway/                  # AI Gateway 线（从零造迷你 AI 网关，31 实验规划，已完成 3）
│   ├── minigw/               #    自研网关包：31 个实验共同生长的载体（proxy + providers + registry）
│   ├── 01_proxy_skeleton/    #    反向代理骨架：透传 + SSE 流式转发（✅）
│   ├── 02_providers_translate/  # 三供应商协议翻译：统一 schema + 错误归一（✅）
│   ├── 03_model_registry/    #    模型注册表：models.yaml 配置即路由（✅）
│   ├── 04_api_keys/          #    虚拟 API Key：sqlite3 哈希落库 + 鉴权链（✅）
│   ├── 05_mock_and_baseline/ #    ⛓️ 故障注入 mock + 网关基线卡（✅）
│   ├── 06_load_balancing/    #    负载均衡：RR/加权/EWMA/最少在途（✅）
│   ├── 07_retry_fallback/    #    超时重试回退：幂等边界 + 终止标记契约（✅）
│   ├── 08_circuit_breaker/   #    熔断三态机 + 主动探活摘除（✅）
│   ├── 09_rate_limiting/     #    限流：per key RPM/TPM 双维令牌桶（✅）
│   ├── 10_admission_queue/   #    并发控制与优先级排队：准入闸门 + aging（✅）
│   ├── 11_canary_chaos/      #    ⛓️ 金丝雀发布与混沌演练：粘性/影子/自动回滚（✅）
│   ├── 12_token_ledger/      #    Token 计数与用量账本：预估/守卫/对账（✅）
│   ├── 13_cost_budget/       #    成本计价与预算：价目表 + 日预算硬停（✅）
│   ├── 14_exact_cache/       #    精确缓存：规范化哈希 + TTL + 伪流式回放（✅）
│   ├── 15_semantic_cache/    #    语义缓存：bge-m3 向量检索 + 阈值标定（✅）
│   ├── 16_pii_guard/         #    PII 护栏：五类正则从严校验 + 同值同号还原（✅）
│   ├── 17_injection_guard/   #    注入检测：六类规则 + holdout 纪律（✅）
│   ├── 18_prompt_template/   #    提示词模板：system 注入 + 变量渲染（✅）
│   ├── 19_stream_transform/  #    流式变换：think 剥离状态机 + JSON 重试（✅）
│   └── 20_observability/     #    可观测基线：日志/回放/metrics/trace（✅）
├── results/                  # 全系列实测数据卡（基线/量化/并发/KV/档案）
│   ├── baseline_card.md      # 实验 04：性能基线卡（全系列对照组）
│   ├── gguf_quant_card.md    # 实验 05：GGUF 量化三角卡
│   ├── mlx_gguf_card.md      # 实验 06：MLX vs GGUF 对比卡
│   ├── kv_cache_card.md      # 实验 09：KV Cache 账本
│   ├── concurrency_card.md   # 实验 10：并发压测卡
│   ├── speculative_card.md   # 实验 11：投机解码加速卡
│   ├── dual_serving_card.md  # 实验 08：双框架服务对比卡
│   ├── service_report.md     # 实验 13：推理服务报告
│   ├── experiment_archive.md # 实验 13：推理实验档案（一条故事线）
│   ├── engine_01_weight_inventory.md … engine_06_sampler_card.md  # engine 01-06 各实验冻结卡
│   ├── engine_07_cache_card.md … engine_14_varlen_card.md         # engine 07-14 各实验冻结卡
│   ├── engine_15_api_card.md           # engine 15：API 服务验收卡（4 路并发流式 + 一致性 + 并发收益）
│   ├── gateway_01_proxy_card.md        # gateway 01：反向代理骨架验收卡（透传/流式/rid/附加延迟）
│   ├── gateway_02_providers_card.md    # gateway 02：三供应商协议翻译验收卡（schema/finish/故障归一）
│   ├── gateway_03_registry_card.md     # gateway 03：模型注册表验收卡（聚合/准入/虚拟模型路由）
│   ├── gateway_04_keys_card.md         # gateway 04：虚拟 key 验收卡（认证/授权/轮换/落库）
│   ├── gateway_05_baseline_card.md     # gateway 05：⛓️ 网关基线卡（七故障 + 附加延迟/TTFT 基线）
│   ├── gateway_06_lb_card.md           # gateway 06：负载均衡验收卡（四策略分布）
│   ├── gateway_07_retry_card.md        # gateway 07：重试回退验收卡（幂等边界/降级标注）
│   ├── gateway_08_breaker_card.md      # gateway 08：熔断探活验收卡（三态机/摘除恢复）
│   ├── gateway_09_ratelimit_card.md    # gateway 09：限流验收卡（双维令牌桶/key 隔离）
│   ├── gateway_10_admission_card.md    # gateway 10：准入排队验收卡（并发/插队/aging）
│   ├── gateway_11_canary_card.md       # gateway 11：⛓️ 金丝雀验收卡（粘性/影子/自动回滚）
│   ├── gateway_12_ledger_card.md       # gateway 12：Token 账本验收卡（预估/对账/守卫）
│   ├── gateway_13_cost_card.md         # gateway 13：成本预算验收卡（计价/硬停/可见免费）
│   ├── gateway_14_cache_card.md        # gateway 14：精确缓存验收卡（命中/TTL/重复消除）
│   ├── gateway_15_semantic_card.md     # gateway 15：语义缓存验收卡（标定/改写命中/零误命中）
│   ├── gateway_16_pii_card.md          # gateway 16：PII 护栏验收卡（检出/透传/还原/误检）
│   ├── gateway_17_injection_card.md    # gateway 17：注入检测验收卡（holdout/误杀/零透传）
│   ├── gateway_18_template_card.md     # gateway 18：提示词模板验收卡（渲染/版本/生命周期）
│   ├── gateway_19_transform_card.md    # gateway 19：流式变换验收卡（剥离/重试/开关）
│   ├── gateway_20_observability_card.md  # gateway 20：可观测验收卡（日志/回放/metrics/trace）
│   ├── stackqa_01_stack_map.md           # qa 01：替身芯片栈地形图（六层探查 24 条断言 + 真机↔Mac 对照表）
│   ├── stackqa_02_ops_card.md            # qa 02：算子验证数据卡（误差表 + 变异体检出表）
│   ├── stackqa_03_tolerance_card.md      # qa 03：容差标定表（63 条）+ K 曲线 + 溢出扫描
│   └── stackqa_04_precision_locate_card.md  # qa 04：五例精度定位报告
├── qa/                      # 软件栈测试线（把前几条线的产物当被测对象，20 项目规划，必做 14 全部完成）
│   ├── framework/           #    全线共用框架：compare / ops / bench / perf_gate / trace_tools / soak / platform / release_gate / localhttp
│   ├── kernels/             #    手写 Metal kernel + 变异体（冒充厂商算子库）
│   ├── tests/               #    pytest 用例（nocard 无卡 74 条 + gpu 矩阵；分层 marker）
│   ├── 01_stack_map/        #    替身芯片栈地形图：六层探查 24 条断言（✅）
│   ├── 02_ops_verify/       #    算子正确性验证框架：420 格矩阵 + 变异测试（✅）
│   ├── 03_tolerance/        #    容差标定：从误差分布推 atol/rtol（✅）
│   ├── 04_precision_locate/ #    精度异常定位：逐层对拍 + 二分 + 根因确认（✅）
│   ├── 05_bench/            #    推理基准：mock 标定 + 18 组矩阵 + A-B-A（✅）
│   ├── 06_perf_gate/        #    性能回归判定：双条件 + 噪声治理（✅）
│   ├── 07_profiler/         #    性能剖析：4 缺陷指纹 + Perfetto 交叉验证（✅）
│   ├── 08_soak/             #    稳定性：泄漏检出 / 故障注入 / 2h 长稳（✅）
│   ├── 09_compat/           #    兼容性矩阵：21 格 × 六步（✅）
│   ├── 10_vllm_platform/    #    vLLM 插件接缝 + 无卡 CI 容器（✅）
│   ├── 11_ci_cd/            #    Jenkins/GitLab 双 agent 流水线（✅）
│   ├── 12_linux_rdma/       #    RDMA 语义模拟器 + Linux 容器差异（✅）
│   ├── 13_release_gate/     #    发布质量门禁：六类准则 + 版本测试报告（✅）
│   └── 14_capstone/         #    收官：蓝图 + 30 问速答卡 + 追问演练（✅）
└── scripts/
    └── load_resources.sh     # 公共脚本：Python 环境 / HF 镜像回落 / 权重续传
```

## 交互式架构图

每个实验 README 内嵌一张双主题 SVG 架构图，并配有可缩放、可追溯连线的交互版。
图的三件套（图源 JSON / 交互 HTML / SVG）都在各实验的 `images/` 下，也可直接
在浏览器打开 HTML 文件体验在线版（GitHub Pages 开启后）。

## License

[MIT](LICENSE)
