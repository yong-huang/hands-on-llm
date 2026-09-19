# 🚀 AI Infrastructure 30 小项目学习清单 · Todo List (macOS 可跑)

> 通过 30 个小项目（每项目 80-300 行代码/配置）在 MacBook 上系统掌握 AI 基础设施核心技能
> 从 GPU 编程、模型推理优化，到 Kubernetes 编排与 LLM 服务，覆盖 AI Infra 全链路
> 预计周期：6-8 周（每天有效学习 3-4 小时）
> 每个项目都配有 🤖 AI 提示词，复制发给 AI 即可获得完整代码


## 🤖 AI 辅助提示词速查

| 场景 | 提示词 |
|:---|:---|
| **开始一个新项目（Python）** | `我要开始 AI Infra 项目「[项目名称]」，目标是 [核心目标]。请给我一个完整的、可运行的 Python .py 文件，约 [行数] 行，使用 [PyTorch/CUDA/vLLM/Kubernetes] 技术栈，在 macOS 上可运行。包含必要的 import、核心逻辑和验证输出。只输出代码，不要解释。` |
| **开始一个新项目（Kubernetes）** | `我要开始 AI Infra 项目「[项目名称]」，目标是 [核心目标]。请给我完整的 Kubernetes YAML 清单和必要的脚本，约 [行数] 行，使用 Kind 在 macOS 本地可运行。包含清晰的注释和部署说明。只输出代码。` |
| **CUDA 编译报错** | `我在 macOS 上用 nvcc 编译 CUDA 代码时遇到这个报错：[粘贴报错]。请帮我修复，只输出修复后的完整代码。` |
| **推理性能问题** | `我的 [vLLM/TGI] 服务在处理 [X] 并发请求时 TTFT 过高，配置是：[粘贴配置]。请帮我分析瓶颈并给出优化建议。` |
| **Kubernetes 调度问题** | `我的 GPU Pod 一直处于 Pending 状态，describe 输出是：[粘贴输出]。请帮我诊断原因并给出修复方案。` |


## 📊 总进度

进度：██░░░░░░░░░░░░░░░░░░ 0/30 (0%)

| 阶段 | 项目数 | 已完成 |
|:---|:---:|:---:|
| 第一阶段：GPU 计算与 CUDA 基础 | 5 | 0 |
| 第二阶段：Kubernetes + GPU 编排 | 5 | 0 |
| 第三阶段：模型推理引擎 | 5 | 0 |
| 第四阶段：推理优化技术 | 5 | 0 |
| 第五阶段：AI 网关与 Agent 基础设施 | 5 | 0 |
| 第六阶段：综合项目 | 5 | 0 |
| **合计** | **30** | **0** |


## 🗂️ 第一阶段：GPU 计算与 CUDA 基础（项目 1-5）

> **目标**：理解 GPU 架构，掌握 CUDA 编程基础

---

### [x] 项目 1：CUDA 环境配置与第一行 GPU 代码

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~50 行 CUDA/C++ |
| **核心实现** | NVIDIA CUDA Toolkit 安装、nvcc 编译、设备信息查询 |
| **验收标准** | 运行 `./device_query` 打印 GPU 设备名称、SM 数量、显存大小 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「CUDA 环境配置与设备查询」，目标是验证 CUDA 开发环境并查询 GPU 设备信息。请给我一个完整的 .cu 文件，约 50 行，使用 cudaGetDeviceProperties 查询并打印设备名称、计算能力、SM 数量、全局显存大小，在 macOS 上用 nvcc 编译。只输出代码。` [citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 2：CUDA 向量加法（第一个 Kernel）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 CUDA/C++ |
| **核心实现** | Grid/Block 线程层次、全局内存读写、Kernel 启动配置 |
| **验收标准** | 两个 1000 万元素的数组在 GPU 上相加，结果与 CPU 版本一致 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「CUDA 向量加法」，目标是编写第一个 GPU Kernel。请给我一个完整的 .cu 文件，约 100 行，包含 host 函数（分配内存、拷贝数据、启动 kernel）和 device kernel（向量加法），验证 GPU 计算结果与 CPU 一致。只输出代码。` [citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 3：GPU 规约（Reduction）优化

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~120 行 CUDA/C++ |
| **核心实现** | 共享内存、树形归约、Warp Shuffle 优化 |
| **验收标准** | 对 1000 万个 float 求和，性能达到理论峰值 50% 以上 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「GPU 规约优化」，目标是实现高性能的 Reduction Kernel。请给我一个完整的 .cu 文件，约 120 行，依次实现朴素版本、共享内存树形归约版本、Warp Shuffle 优化版本，并对比各版本的耗时。只输出代码。` [citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 4：CUDA GEMM 矩阵乘法优化

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~160 行 CUDA/C++ |
| **核心实现** | Tiling（分块）、共享内存复用、Bank Conflict 消除 |
| **验收标准** | 实现 1024x1024 矩阵乘法，性能达到 cuBLAS 的 60% 以上 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「CUDA GEMM 优化」，目标是实现高性能矩阵乘法。请给我一个完整的 .cu 文件，约 160 行，从朴素版本逐步优化到 Tiling + 共享内存版本，包含性能对比测试，在 macOS 上编译运行。只输出代码。` [citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 5：PyTorch Profiler + Nsight Systems 性能分析

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 Python |
| **核心实现** | torch.profiler、Nsight Systems 集成、GPU Kernel 时间线分析 |
| **验收标准** | 分析一个 Transformer Block 的前向传播，找出性能瓶颈 Kernel |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「PyTorch Profiler 性能分析」，目标是使用 torch.profiler 和 Nsight Systems 分析模型性能。请给我一个完整的 Python .py 文件，约 80 行，定义一个 Transformer Block，使用 profiler 记录 GPU Kernel 耗时，导出 Chrome trace 并标识热点 kernel。只输出代码。` [citation:4]

**完成日期**：________
**踩坑记录**：________


## 🗂️ 第二阶段：Kubernetes + GPU 编排（项目 6-10）

> **目标**：掌握 AI 工作负载的容器化和 Kubernetes 编排

---

### [x] 项目 6：Docker 容器化 PyTorch 训练脚本

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~50 行 Dockerfile + 训练脚本 |
| **核心实现** | Dockerfile（CUDA base + PyTorch）、GPU 透传（--gpus all）|
| **验收标准** | `docker run --gpus all` 在容器内成功训练 MNIST 模型 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Docker 容器化 PyTorch 训练」，目标是构建一个支持 GPU 的 PyTorch 训练容器。请给我一个完整的 Dockerfile（约 30 行）和一个测试训练脚本（约 40 行），在 macOS 上支持 --gpus all 参数运行，训练 MNIST 模型验证 GPU 可用。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 7：Kind 本地 K8s 集群 + NVIDIA Device Plugin

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~40 行 YAML + 命令 |
| **核心实现** | Kind 集群配置、NVIDIA GPU Operator 安装、Device Plugin 验证 |
| **验收标准** | `kubectl get nodes -o yaml` 能看到 nvidia.com/gpu 资源 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Kind K8s + NVIDIA Device Plugin」，目标是搭建支持 GPU 的本地 K8s 集群。请给我完整的 kind-config.yaml、安装 NVIDIA GPU Operator 的 helm 命令，以及验证 GPU 资源可见的 kubectl 命令。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 8：GPU Pod 调度与资源隔离

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~60 行 YAML |
| **核心实现** | Pod 资源请求（nvidia.com/gpu）、节点亲和性、多 GPU Pod |
| **验收标准** | 创建请求 1 个 GPU 的 Pod，成功调度并运行 CUDA 程序 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「GPU Pod 调度」，目标是创建请求 GPU 资源的 Pod。请给我完整的 YAML 清单，约 60 行，包含 Pod 定义（requests/limits nvidia.com/gpu=1）、节点选择器、一个运行 nvidia-smi 的容器，验证 Pod 成功调度并输出 GPU 信息。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 9：Kueue 队列调度 + Gang Scheduling 模拟

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 YAML |
| **核心实现** | Kueue 安装、ClusterQueue、LocalQueue、Gang Scheduling 配置 |
| **验收标准** | 多个训练任务排队等待，按队列优先级调度 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Kueue 队列调度」，目标是配置 AI 训练任务的队列调度。请给我完整的 YAML 清单，约 80 行，包含 Kueue 安装（helm）、ClusterQueue 定义（资源配额）、LocalQueue 定义、Gang Scheduling 配置，以及多个 Job 排队测试。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 10：KWOK 模拟大规模 GPU 集群

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~50 行 YAML |
| **核心实现** | KWOK 安装、虚假 GPU 节点创建、调度模拟测试 |
| **验收标准** | 模拟 100 个 GPU 节点，测试调度器在资源不足时的行为 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「KWOK 模拟 GPU 集群」，目标是模拟大规模 GPU 集群进行调度测试。请给我完整的 YAML 清单和命令，约 50 行，包含 KWOK 安装、创建 100 个 Fake GPU Node（每个 8 卡），提交多个需要 GPU 的 Pod，测试调度器行为。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________


## 🗂️ 第三阶段：模型推理引擎（项目 11-15）

> **目标**：掌握主流 LLM 推理引擎的使用和部署

---

### [ ] 项目 11：vLLM 本地部署与性能基准

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~60 行 Python + 命令 |
| **核心实现** | vLLM 安装、模型加载（Qwen/Llama）、OpenAI 兼容 API 测试 |
| **验收标准** | 使用 `curl` 调用 vLLM API，得到正确的流式/非流式响应 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「vLLM 本地部署」，目标是部署一个高性能 LLM 推理服务。请给我完整的命令和测试代码，约 60 行，包含 vLLM 安装、启动服务（使用 Qwen2.5-1.5B 模型）、OpenAI 兼容 API 测试脚本（Python requests），输出 TTFT 和吞吐量指标。只输出代码。` [citation:1][citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 12：Triton Inference Server 模型部署

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 Python + 配置 |
| **核心实现** | Triton Server 安装、模型仓库结构、Python Backend |
| **验收标准** | Triton Server 加载 PyTorch 模型，通过 HTTP/gRPC 推理 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Triton Inference Server」，目标是部署一个 PyTorch 模型到 Triton。请给我完整的模型仓库结构和代码，约 100 行，包含 config.pbtxt、Python backend 或 ONNX 模型、客户端测试代码（tritonclient），验证推理成功。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 13：SGLang 部署与 RadixAttention 验证

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~70 行 Python |
| **核心实现** | SGLang 安装、RadixAttention 缓存复用、多轮对话性能对比 |
| **验收标准** | 多轮对话中，复用 KV Cache 后 TTFT 显著下降 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「SGLang 与 RadixAttention」，目标是验证 KV Cache 复用对推理性能的提升。请给我完整的 Python 代码，约 70 行，使用 SGLang 启动服务，测试多轮对话（共享前缀），对比首次请求和后续请求的 TTFT 差异。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 14：KServe 部署推理服务

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 YAML |
| **核心实现** | KServe 安装、InferenceService 定义、自动伸缩配置 |
| **验收标准** | KServe 服务成功部署，能通过 Istio Ingress 访问推理 API |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「KServe 推理服务」，目标是部署一个生产级的推理平台。请给我完整的 YAML 清单，约 80 行，包含 KServe 安装（helm）、InferenceService 定义（使用 vLLM 或 Triton）、自动伸缩配置，以及访问测试命令。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 15：推理引擎 Benchmark（vLLM vs TGI vs Triton）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 Python |
| **核心实现** | 使用同一模型（Qwen2.5-1.5B），对比吞吐量、延迟、TTFT、TPOT |
| **验收标准** | 输出三种引擎的性能对比表格和图表 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「推理引擎 Benchmark」，目标是对比 vLLM、TGI、Triton 的性能。请给我完整的 Python 基准测试脚本，约 100 行，使用相同模型（Qwen2.5-1.5B）和测试数据集，测量吞吐量（tokens/s）、TTFT、TPOT，输出对比表格和图表。只输出代码。` [citation:1][citation:4]

**完成日期**：________
**踩坑记录**：________


## 🗂️ 第四阶段：推理优化技术（项目 16-20）

> **目标**：掌握 KV Cache、量化、Speculative Decoding 等优化技术

---

### [ ] 项目 16：KV Cache 内存占用计算与 PagedAttention 模拟

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 Python |
| **核心实现** | 计算不同 batch_size/seq_len 下的 KV Cache 内存占用，模拟 PagedAttention 内存管理 |
| **验收标准** | 输出内存占用对比表格，理解 PagedAttention 如何避免内存碎片 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「KV Cache 内存计算」，目标是理解 PagedAttention 的内存管理原理。请给我一个完整的 Python 脚本，约 80 行，计算不同配置（batch_size、seq_len、num_layers、num_heads）下 KV Cache 的内存占用，模拟分页内存分配对比连续内存分配的内存利用率。只输出代码。` [citation:1][citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 17：模型量化（GPTQ/AWQ 实战）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 Python |
| **核心实现** | 使用 bitsandbytes 或 auto-gptq 对模型进行 4-bit 量化，对比量化前后模型大小和推理速度 |
| **验收标准** | 量化后模型大小减少约 75%，推理速度提升 2-3 倍，精度损失 < 1% |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「模型量化实战」，目标是使用 GPTQ 或 AWQ 对模型进行量化。请给我一个完整的 Python 脚本，约 80 行，加载一个预训练模型（如 Llama-2-7B 或 Qwen），使用 bitsandbytes 或 auto-gptq 进行 4-bit 量化，对比量化前后的模型大小、推理速度和生成质量。只输出代码。` [citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 18：FlashAttention 原理复现

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~120 行 CUDA/Python |
| **核心实现** | 使用 Triton 或 CUDA 实现 FlashAttention 核心（Tiling + Online Softmax）|
| **验收标准** | 实现结果与 PyTorch 标准 Attention 一致，HBM 访问量减少 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「FlashAttention 原理复现」，目标是理解并实现 FlashAttention 的核心优化。请给我一个完整的 Python 文件（使用 Triton）或 .cu 文件，约 120 行，实现 Tiling + Online Softmax 的 Attention 计算，与 PyTorch 标准实现对比正确性和性能。只输出代码。` [citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 19：Speculative Decoding 模拟

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 Python |
| **核心实现** | 实现 Draft Model + Target Model 的推测解码流程，对比加速比 |
| **验收标准** | 输出推测解码 vs 普通解码的吞吐量对比，计算加速比 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Speculative Decoding 模拟」，目标是理解推测解码的加速原理。请给我一个完整的 Python 脚本，约 100 行，用两个不同大小的小模型模拟 Draft Model 和 Target Model，实现推测解码流程（draft → verify → accept/reject），对比纯 Target Model 解码的吞吐量。只输出代码。` [citation:4]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 20：vLLM 性能调优实战

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 YAML + Python |
| **核心实现** | 调优 vLLM 参数（max_num_seqs、max_num_batched_tokens、enable_prefix_caching）|
| **验收标准** | 在固定 QPS 下，TTFT P99 降低 30% 以上 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「vLLM 性能调优实战」，目标是通过调优参数提升推理性能。请给我完整的 YAML 配置和测试脚本，约 80 行，包含 vLLM 启动参数配置（max_num_seqs、max_num_batched_tokens、enable_prefix_caching），使用 Locust 或 wrk 进行压测，对比调优前后的 TTFT 和吞吐量。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________


## 🗂️ 第五阶段：AI 网关与 Agent 基础设施（项目 21-25）

> **目标**：掌握 AI 网关、Agent 框架和 MCP 协议

---

### [ ] 项目 21：Gateway API Inference Extension 配置

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~60 行 YAML |
| **核心实现** | Gateway API 安装、Inference Extension 配置、LLM 路由 |
| **验收标准** | 通过 Gateway 路由请求到不同的 LLM 后端 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Gateway API Inference Extension」，目标是配置 LLM 推理网关。请给我完整的 YAML 清单，约 60 行，包含 Gateway API 安装、Inference Extension 配置、InferencePool 和 InferenceModel 定义，验证请求路由到不同 vLLM 后端。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 22：Envoy AI Gateway 搭建

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~70 行 YAML |
| **核心实现** | Envoy AI Gateway 安装、多模型路由、负载均衡 |
| **验收标准** | 配置 A/B 测试，10% 流量路由到 v2 模型，90% 到 v1 模型 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Envoy AI Gateway」，目标是搭建一个 AI 流量网关。请给我完整的 YAML 清单，约 70 行，包含 Envoy AI Gateway 安装、配置多个后端模型服务、实现权重路由（v1 90% / v2 10%），验证流量分配。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 23：MCP Client/Server 实现

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~120 行 Python |
| **核心实现** | MCP Server（JSON-RPC 2.0 + 工具注册）、MCP Client（工具发现 + 调用）|
| **验收标准** | Client 发现 Server 的 Tool，成功调用并返回结果 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「MCP Client/Server」，目标是实现 MCP 协议的 Agent 工具通信。请给我一个完整的 Python 文件，约 120 行，使用官方 MCP SDK 或手动实现 JSON-RPC 2.0，包含 Server（注册一个计算器工具）和 Client（发现工具并调用），验证完整调用链路。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 24：KAgent 多 Agent 编排

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 YAML |
| **核心实现** | KAgent 安装、Agent 定义、任务编排、多 Agent 协作 |
| **验收标准** | 创建一个 Research Agent + Summarize Agent 的协作工作流 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「KAgent 多 Agent 编排」，目标是创建多 Agent 协作工作流。请给我完整的 YAML 清单和配置，约 80 行，包含 KAgent 安装（helm），定义 Research Agent 和 Summarize Agent，配置任务依赖（先 Research 后 Summarize），测试完整 Agent 协作流程。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 25：Dify + vLLM 构建 RAG Agent

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 YAML + Python |
| **核心实现** | Dify 部署、自定义模型接入（vLLM）、知识库构建、RAG Agent 创建 |
| **验收标准** | 用户提问后，Agent 检索知识库并用 vLLM 生成回答 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Dify + vLLM RAG Agent」，目标是构建一个 RAG Agent。请给我完整的 YAML 清单和配置，约 100 行，包含 Dify 部署（docker-compose）、vLLM 模型接入、知识库构建（文档 Ingestion）、RAG Agent 创建，验证端到端问答。只输出代码。` [citation:1][citation:9]

**完成日期**：________
**踩坑记录**：________


## 🗂️ 第六阶段：综合项目（项目 26-30）

> **目标**：综合运用所学，完成端到端的 AI 基础设施项目

---

### [ ] 项目 26：完整的 LLM Serving Platform

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 YAML + Python |
| **核心实现** | K8s + vLLM + Gateway API + Prometheus + Grafana |
| **验收标准** | 完整的 LLM 服务平台，包含模型部署、流量路由、监控告警 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「完整 LLM Serving Platform」，目标是搭建一个生产级 LLM 服务平台。请给我完整的 YAML 清单和配置，约 250 行，包含：K8s + vLLM 部署模型、Gateway API 路由、Prometheus 指标采集、Grafana Dashboard、HPA 自动伸缩。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 27：分布式训练 + Checkpoint/Restore

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~120 行 Python |
| **核心实现** | PyTorch DDP 训练 + 自动 Checkpoint + 故障恢复（模拟）|
| **验收标准** | 训练中断后从 Checkpoint 恢复，Loss 连续下降 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「分布式训练 + Checkpoint/Restore」，目标是实现训练容错。请给我一个完整的 Python 文件，约 120 行，使用 PyTorch DDP 进行分布式训练，定期保存 Checkpoint，模拟训练中断（kill 进程），从 Checkpoint 恢复并继续训练。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 28：PD（Prefill-Decode）分离架构模拟

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 Python |
| **核心实现** | 模拟 Prefill 节点和 Decode 节点分离，KV Cache 传输 |
| **验收标准** | 对比 Disaggregated Serving 与传统 Serving 的吞吐量差异 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「PD Disaggregation 模拟」，目标是理解 Prefill-Decode 分离架构。请给我一个完整的 Python 脚本，约 100 行，模拟 Prefill 节点（计算密集型）和 Decode 节点（内存密集型）分离部署，通过 KV Cache 传输连接，对比 Disaggregated Serving vs Traditional Serving 的吞吐量。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 29：AI 可观测性（eBPF + OpenTelemetry）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 YAML + Python |
| **核心实现** | OpenTelemetry 集成、LLM 调用链路追踪、TTFT/TPOT 指标采集 |
| **验收标准** | 在 Jaeger 中看到完整的 LLM 推理调用链 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「AI 可观测性」，目标是采集 LLM 服务的调用链和指标。请给我完整的 YAML 清单和 Python 代码，约 80 行，包含 OpenTelemetry Collector 部署、Jaeger 集成、在 vLLM 服务中注入 tracing，采集 TTFT/TPOT 指标，在 Jaeger UI 中查看完整调用链。只输出代码。` [citation:1][citation:6]

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 30：AIBrix（vLLM 多集群管理）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 YAML |
| **核心实现** | AIBrix 安装、多集群配置、跨集群模型部署、统一管理 |
| **验收标准** | 在 Kind 模拟多集群场景，使用 AIBrix 统一管理 vLLM 推理服务 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「AIBrix 多集群管理」，目标是使用 vLLM 官方多集群管理方案。请给我完整的 YAML 清单和命令，约 100 行，包含 AIBrix 安装（helm）、多集群配置（kind 模拟 2 个集群）、跨集群模型部署、统一管理界面验证。只输出代码。` [citation:1]

**完成日期**：________
**踩坑记录**：________


## 📅 周计划

| 周次 | 内容 | 项目数 |
|:---|:---|:---:|
| **第 1 周** | 项目 1-5（GPU 计算与 CUDA）| 5 |
| **第 2 周** | 项目 6-10（Kubernetes + GPU 编排）| 5 |
| **第 3 周** | 项目 11-15（模型推理引擎）| 5 |
| **第 4 周** | 项目 16-20（推理优化技术）| 5 |
| **第 5 周** | 项目 21-25（AI 网关与 Agent 基础设施）| 5 |
| **第 6 周** | 项目 26-30（综合项目）| 5 |


## 🏆 里程碑

- [ ] **完成项目 1-5** → CUDA 编程与 GPU 性能分析能力
- [ ] **完成项目 6-10** → Kubernetes + GPU 编排能力
- [ ] **完成项目 11-15** → LLM 推理引擎部署与运维能力
- [ ] **完成项目 16-20** → 推理优化技术栈掌握
- [ ] **完成项目 21-25** → AI 网关与 Agent 基础设施能力
- [ ] **完成项目 26-30** → 端到端 AI Infra 平台构建能力


## 📝 每日日志

| 日期 | 项目 | 耗时 | 收获 | 踩坑 |
|:---|:---|:---:|:---|:---|
| | | | | |
| | | | | |
| | | | | |


## 🔧 环境配置

```bash
# 1. CUDA Toolkit（macOS 需要 NVIDIA GPU 或使用云/远程 GPU）
# 如果 Mac 是 Apple Silicon（无 NVIDIA GPU），建议使用 Colab 或云 GPU
# 以下是远程 GPU 环境的配置方式：

# 2. Docker Desktop（macOS）
brew install --cask docker

# 3. Kind（本地 Kubernetes）
brew install kind

# 4. kubectl
brew install kubectl

# 5. Helm
brew install helm

# 6. Python 环境
conda create -n ai-infra python=3.10
conda activate ai-infra
pip install torch torchvision torchaudio
pip install vllm transformers accelerate
pip install triton auto-gptq optimum
pip install kubernetes kueue
pip install fastapi uvicorn
pip install prometheus-client