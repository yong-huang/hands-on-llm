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

## 仓库结构

```
hands-on-llm/
├── README.md                 # 本文件：总目录 + 学习路线
├── docs/
│   ├── llm_inference.md      # 本系列的规划清单（13 项目学习清单）
│   ├── llm_finetune.md       # 姊妹线：LLM 微调 8 项目清单
│   ├── llm_infra.md          # 姊妹线：AI Infra 20 项目清单
│   └── llm_engine_dev.md     # 姊妹线：推理引擎开发 20 项目清单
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
│   └── engine_15_api_card.md           # engine 15：API 服务验收卡（4 路并发流式 + 一致性 + 并发收益）
└── scripts/
    └── load_resources.sh     # 公共脚本：Python 环境 / HF 镜像回落 / 权重续传
```

## 交互式架构图

每个实验 README 内嵌一张双主题 SVG 架构图，并配有可缩放、可追溯连线的交互版。
图的三件套（图源 JSON / 交互 HTML / SVG）都在各实验的 `images/` 下，也可直接
在浏览器打开 HTML 文件体验在线版（GitHub Pages 开启后）。

## License

[MIT](LICENSE)
