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

第三条姊妹线：AI 基础设施 30 项（GPU 计算基础 → K8s 编排 → 推理引擎 →
优化技术 → 网关与 Agent → 综合平台）。原清单按 NVIDIA/CUDA 编写；本仓库
在 **Apple Silicon 上平行迁移到 Metal/MLX**（每个实验附 CUDA↔Metal 对照表），
K8s 线用 KWOK 模拟。规划全文见 [`docs/llm_infra.md`](docs/llm_infra.md)。

| # | 实验 | 一句话目标 | 状态 |
|---|---|---|---|
| 01 | [Metal 设备查询](infra/01_metal_device/README.md) | 设备信息 + CUDA↔Metal 对照 + 双框架带宽基线 | ✅ |
| 02 | [向量加法 Kernel](infra/02_vector_add_kernel/README.md) | 手写 Metal Kernel，三方对垒（CPU/内置/手写） | ✅ |
| 03 | [并行归约](infra/03_reduction/README.md) | 两段式归约：正确但慢 100 倍的框架价值课 | ✅ |
| 04 | [GEMM 优化](infra/04_gemm_tiling/README.md) | 朴素比 BLAS 慢 2 万倍；分块内核快 110 倍 | ✅ |
| 05 | [性能分析](infra/05_profiler/README.md) | torch.profiler 解剖 Transformer Block 热点 | ✅ |
| 06-30 | 后续六阶段 | K8s 编排 / 推理引擎 / 优化 / 网关 / 综合平台 | ⏳ |

**已披露的诚实结论**（实验 03）：手写两段归约比框架 mx.sum 慢约 100 倍——
理解原理与使用内建工具同样重要，这个差距本身就是框架工程价值的度量。

## AI Infra 线（infra/）

第三条姊妹线：AI 基础设施 30 项（GPU 计算 → K8s 编排 → 推理引擎 → 优化 → 网关 → 综合平台）。原清单按 NVIDIA/CUDA 编写，本仓库在 **Apple Silicon 上平行迁移到 Metal/MLX**（每实验附 CUDA↔Metal 对照表），K8s 线用 KWOK 模拟。规划全文见 [`docs/llm_infra.md`](docs/llm_infra.md)。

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
| 11-30 | 后续四阶段 | 推理引擎/优化/网关/综合平台 | ⏳ |

**已披露的诚实结论**（实验 03）：手写两段归约正确但比框架 mx.sum 慢约 100 倍——理解原理与使用内建工具同样重要。

## 仓库结构

```
hands-on-llm/
├── README.md                 # 本文件：总目录 + 学习路线
├── docs/
│   ├── llm_inference.md      # 本系列的规划清单（13 项目学习清单）
│   └── llm_finetune.md       # 姊妹线：LLM 微调 13 项目清单
├── inference/                     # 实验目录：两位编号 + 下划线短名
│   ├── 01_hw_tier/           #    hw_tier.sh + README + configs/ + images/
│   ├── 02_first_model/
│   ├── 03_tokenizer_sampling/
│   ├── 04_perf_baseline/
│   ├── 05_gguf_quant/ … 13_capstone/
├── finetune/                 # 微调姊妹线（MLX QLoRA，8 实验）
│   ├── 01_lora_smoke/ … 08_capstone/
├── infra/                    # AI Infra 线（Metal/K8s/服务，30 实验规划）
│   ├── 01_metal_device … 05_profiler/
├── results/                  # 全系列实测数据卡（基线/量化/并发/KV/档案）
│   ├── baseline_card.md      # 实验 04：性能基线卡（全系列对照组）
│   ├── gguf_quant_card.md    # 实验 05：GGUF 量化三角卡
│   ├── mlx_gguf_card.md      # 实验 06：MLX vs GGUF 对比卡
│   ├── kv_cache_card.md      # 实验 09：KV Cache 账本
│   ├── concurrency_card.md   # 实验 10：并发压测卡
│   ├── speculative_card.md   # 实验 11：投机解码加速卡
│   ├── dual_serving_card.md  # 实验 08：双框架服务对比卡
│   ├── service_report.md     # 实验 13：推理服务报告
│   └── experiment_archive.md # 实验 13：推理实验档案（一条故事线）
└── scripts/
    └── load_resources.sh     # 公共脚本：Python 环境 / HF 镜像回落 / 权重续传
```

## 交互式架构图

每个实验 README 内嵌一张双主题 SVG 架构图，并配有可缩放、可追溯连线的交互版。
图的三件套（图源 JSON / 交互 HTML / SVG）都在各实验的 `images/` 下，也可直接
在浏览器打开 HTML 文件体验在线版（GitHub Pages 开启后）。

## License

[MIT](LICENSE)
