# 🚀 AI Infrastructure 20 小项目学习清单 · Todo List (macOS 可跑)

> 通过 20 个小项目（每项目 80-300 行代码/配置）在 MacBook 上系统掌握 AI 基础设施核心技能
> 从 GPU 编程、Kubernetes 编排，到推理服务化与 LLM 平台综合
> 预计周期：6 周（每天有效学习 3-4 小时）；前 10 项已完成，剩余 10 项约 4 周
> 每个项目都配有 🤖 AI 提示词，复制发给 AI 即可获得完整代码
>
> **2026-09 精简说明**：由原 30 项压缩而来。已实现 10 项保留为记录并链到实验目录；
> 与推理系列重复的 3 项改为交叉引用；Mac 不可跑（CUDA 系）的 7 项砍除或并入改造项，
> 完整去留清单见文末「调整记录」。


## 🤖 AI 辅助提示词速查

| 场景 | 提示词 |
|:---|:---|
| **开始一个新项目（Python/Metal）** | `我要开始 AI Infra 项目「[项目名称]」，目标是 [核心目标]。请给我一个完整的、可运行的 Python .py 文件，约 [行数] 行，使用 MLX/PyTorch MPS 技术栈，在 Apple Silicon macOS 上可运行。包含必要的 import、核心逻辑和验证输出。只输出代码，不要解释。` |
| **开始一个新项目（Kubernetes）** | `我要开始 AI Infra 项目「[项目名称]」，目标是 [核心目标]。请给我完整的 Kubernetes YAML 清单和必要的脚本，约 [行数] 行，使用 Kind 在 macOS 本地可运行（GPU 资源用 node status patch 注入仿真容量，参考本清单项目 7 的做法）。包含清晰的注释和部署说明。只输出代码。` |
| **Metal Kernel 报错** | `我在 macOS 上用 mlx 的 metal_kernel 写自定义算子时遇到这个报错：[粘贴报错]。请帮我修复，只输出修复后的完整代码。` |
| **推理性能问题** | `我的 [llama-server/ollama] 服务在处理 [X] 并发请求时 TTFT 过高，配置是：[粘贴配置]。请帮我分析瓶颈并给出优化建议。` |
| **Kubernetes 调度问题** | `我的 GPU Pod 一直处于 Pending 状态，describe 输出是：[粘贴输出]。请帮我诊断原因并给出修复方案。` |


## 📊 总进度

进度：██████████░░░░░░░░░░ 10/20 (50%)

| 阶段 | 项目数 | 已完成 |
|:---|:---:|:---:|
| 第一阶段：GPU 计算与 Metal 基础 | 5 | 5 |
| 第二阶段：Kubernetes + GPU 编排 | 5 | 5 |
| 第三阶段：编排补强（存储 / 观测） | 2 | 0 |
| 第四阶段：推理服务化与网关 | 5 | 0 |
| 第五阶段：综合项目 | 3 | 0 |
| **合计** | **20** | **10** |


## 🗂️ 第一阶段：GPU 计算与 Metal 基础（项目 1-5）

> **目标**：理解 GPU 架构，掌握 GPU 编程与性能分析
> **实现说明**：原清单按 CUDA 编写；本仓库在 Apple Silicon 上**平行迁移到 Metal/MLX**，
> 每个实验附 CUDA↔Metal 对照表。以下标题保留原规划命名，实现目录为实际产物。

---

### [x] 项目 1：CUDA 环境配置与第一行 GPU 代码

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/01_metal_device`](../infra/01_metal_device/README.md)（Metal/MLX 平行迁移版） |
| **核心实现** | 设备查询（cudaGetDeviceProperties ↔ mx.device_info）、CUDA↔Metal 概念对照、双框架有效带宽冒烟 |
| **验收标准** | 打印 GPU 设备名称、统一内存上限、实测有效带宽基线（✅ 已达成） |

**完成日期**：2026-09
**踩坑记录**：冒烟数组太小（16M 元素）时调度开销占比过半，带宽严重失真——已写进实验 README 坑清单。

---

### [x] 项目 2：CUDA 向量加法（第一个 Kernel）

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/02_vector_add_kernel`](../infra/02_vector_add_kernel/README.md) |
| **核心实现** | threadgroups × threads 网格数学（≈ grid × block）、手写 Metal Shading Language Kernel |
| **验收标准** | 手写 Kernel 与框架内置算子同速、结果与 CPU 一致（✅ 实测 44 vs 47 GB/s 同速） |

**完成日期**：2026-09
**踩坑记录**：mlx 的 `metal_kernel` 不注入 `out_shape`，边界保护要自己传形状或保证整除。

---

### [x] 项目 3：GPU 规约（Reduction）优化

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/03_reduction`](../infra/03_reduction/README.md) |
| **核心实现** | 两段式归约（跨步部分和 + 收尾）、合并访存（coalescing） |
| **验收标准** | 结果正确（✅ 相对误差 1.29e-06）；诚实结论：比框架 mx.sum 慢 100 倍，即框架树形归约的工程价值 |

**完成日期**：2026-09
**踩坑记录**：加线程救不了跨步串行依赖——4096 与 65536 线程都慢，换算法才行。

---

### [x] 项目 4：CUDA GEMM 矩阵乘法优化

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/04_gemm_tiling`](../infra/04_gemm_tiling/README.md) |
| **核心实现** | Tiling 分块、访存模式四种实现对比（朴素三重循环 / CPU BLAS / GPU 无分块 / GPU 分块） |
| **验收标准** | 1024³ 矩阵乘四种实现可复现对比（✅ 分块内核 2371 GFLOPS，比无分块快 110 倍） |

**完成日期**：2026-09
**踩坑记录**：MLX 惰性求值不 `mx.eval` 会得到 0.00ms 假数据——第一版实验卡 GPU 行全是 0。

---

### [x] 项目 5：性能分析（Profiler）

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/05_profiler`](../infra/05_profiler/README.md) |
| **核心实现** | torch.profiler + MPS 后端、Chrome trace 导出、热点算子归因（Nsight 为 NVIDIA 专属，Mac 用等价路径） |
| **验收标准** | Transformer Block 前向的热点表（✅ linear/bmm 占前两名，与实验 01-04 成本模型互证） |

**完成日期**：2026-09
**踩坑记录**：torch 没有 `ProfilerActivity.MPS` 枚举——用 CPU activity 即可，脚本做自动回退。


## 🗂️ 第二阶段：Kubernetes + GPU 编排（项目 6-10）

> **目标**：掌握 AI 工作负载的容器化和 Kubernetes 编排
> **实现说明**：Mac 的 Docker VM 无 GPU 直传，容器内训练用 CPU 镜像完成；GPU 资源用
> node status patch 注入仿真容量（调度语义与真实集群一致），大规模用 KWOK 模拟。

---

### [x] 项目 6：Docker 容器化训练脚本

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/06_docker_pytorch`](../infra/06_docker_pytorch/README.md) |
| **核心实现** | Dockerfile（CPU 基础镜像）、`docker build`/`docker run` 完整闭环 |
| **验收标准** | 容器内完成 3 epoch 训练并过验收线（✅ acc 14.26% > 随机基线 10%） |

**完成日期**：2026-09
**踩坑记录**：Mac Docker VM 无 GPU 直传是结构性限制；pip 双源同时给会取后者。

---

### [x] 项目 7：Kind 本地 K8s 集群 + GPU 资源上报

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/07_kind_gpu_resource`](../infra/07_kind_gpu_resource/README.md) |
| **核心实现** | Kind 集群、node status patch 注入仿真 `nvidia.com/gpu`（替代 device plugin，后者需 N 卡驱动） |
| **验收标准** | `kubectl get node` 可见 GPU 容量，请求 GPU 的 Pod 成功调度（✅ 4 卡注入 + smoke Pod Running） |

**完成日期**：2026-09
**踩坑记录**：`kubectl patch node --subresource=status` 需要 kubectl ≥ 1.24；单引号 JSON 在 1.33 报错，改用 YAML apply。

---

### [x] 项目 8：GPU Pod 调度与资源隔离

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/08_gpu_scheduling`](../infra/08_gpu_scheduling/README.md) |
| **核心实现** | requests/limits 语义、调度器 fit 过滤、FailedScheduling 事件归因 |
| **验收标准** | 对照 Pod 一对：恰好满足 Running / 超卖 Pending（✅ 事件明示 Insufficient nvidia.com/gpu） |

**完成日期**：2026-09
**踩坑记录**：Pod 删除用 `--now` 跳过 30 秒优雅期；无 context 时 `kubectl get node` 返回空，脚本要先校验集群在线。

---

### [x] 项目 9：Kueue 队列调度

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/09_kueue_queue`](../infra/09_kueue_queue/README.md) |
| **核心实现** | ClusterQueue（配额）+ LocalQueue（命名空间队列）+ Workload（admit/suspend 生命周期） |
| **验收标准** | 配额内排队可见（✅ 3 个 2 卡 Job 在 4 卡配额下跑 2 等 1） |

**完成日期**：2026-09
**踩坑记录**：ClusterQueue 缺 ResourceFlavor 会进 Inactive，任务永远排队；queue-name 标签创建后不可 patch。

---

### [x] 项目 10：KWOK 模拟大规模 GPU 集群

| 项目信息 | 详情 |
|:---|:---|
| **实现目录** | [`infra/10_kwok_scale`](../infra/10_kwok_scale/README.md) |
| **核心实现** | KWOK 假节点（纯 etcd 对象、无 kubelet）+ 真调度器的压力测试 |
| **验收标准** | 100 节点 × 8 卡 = 800 卡容量下观察分配与耗尽（✅ 批量 Pod 的 Pending 潮可复现） |

**完成日期**：2026-09
**踩坑记录**：JSON Patch 路径中的 `/` 要转义成 `~1`；批量操作间要加 sleep 等 API Server 同步。


## 🗂️ 第三阶段：编排补强——存储与观测（项目 11-12）

> **目标**：补齐 AI Infra 三大资源中缺席的存储维度，建立集群级资源观测基线

---

### [ ] 项目 11：镜像分发与数据存储（kind load + PV/PVC + MinIO）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 YAML + 脚本 |
| **核心实现** | `kind load docker-image`（项目 6 的镜像进集群）、PV/PVC 挂载数据集、Kind 内 MinIO 对象存储上传/下载模型文件 |
| **验收标准** | Pod 内经 PVC 读到数据集文件；经 S3 API 从 MinIO 上传并拉回一个模型权重文件 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「镜像分发与数据存储」，目标是打通镜像进集群与数据持久化两条链路。请给我完整的脚本和 YAML，约 100 行，包含：kind load docker-image 把本地镜像导入 Kind 集群并部署验证；StorageClass + PVC + Pod 挂载读写数据集；用 Kind 内部署的 MinIO 做 S3 API 上传/下载验证。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 12：集群可观测基线（metrics-server + 事件审计）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~60 行 YAML + 命令 |
| **核心实现** | metrics-server 安装、`kubectl top` 节点/Pod 资源视图、资源压力下的事件序列观察 |
| **验收标准** | `kubectl top pod` 显示项目 8-10 各 Pod 的 CPU/内存；制造内存压力后 Events 里有 OOM/Kill 记录 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「集群可观测基线」，目标是在 Kind 集群建立资源观测。请给我完整的命令和 YAML，约 60 行，包含：metrics-server 安装（kind 兼容参数）、kubectl top 节点与 Pod 视图、一个周期性吃内存的演示 Pod、观察 OOMKilled 事件与重启行为。只输出代码。`

**完成日期**：________
**踩坑记录**：________


## 🗂️ 第四阶段：推理服务化与网关（项目 13-17）

> **目标**：把推理系列训练出的模型与服务能力搬进 Kubernetes，掌握 AI 网关与 Agent 基础设施
> **实现说明**：原清单的 vLLM/Triton/SGLang 引擎部署依赖 CUDA，已砍除（知识面由
> [`inference/12_framework_notes`](../inference/12_framework_notes/README.md) 选型笔记覆盖）；
> 本阶段所有后端使用 llama.cpp / ollama 等 Mac 可跑运行时。

---

### [ ] 项目 13：K8s 上部署推理服务（llama.cpp + Deployment/Service/探针）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~90 行 YAML + Dockerfile |
| **核心实现** | GGUF 权重打进镜像或经 PVC 挂载、llama.cpp CPU 容器、liveness/readiness 探针、HPA |
| **验收标准** | 集群内 Service 地址可流式对话；杀掉 Pod 后服务自愈；HPA 在并发下扩副本 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「K8s 推理服务部署」，目标是把 llama.cpp 推理服务部署进 Kind。请给我完整的 Dockerfile 和 YAML，约 90 行，包含：基于 llama.cpp CPU 镜像 + Qwen3-0.6B GGUF 的推理容器、Deployment（资源 requests/limits、探针）、Service、HPA（按 CPU 扩缩），以及 kubectl port-forward 后的 curl 流式对话验证。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 14：Gateway API Inference Extension（kind + fake GPU）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~70 行 YAML |
| **核心实现** | Gateway API 安装、InferencePool/EPP（端点选择器）配置——上游 quickstart 本身就用 fake GPU Pod 演示，与本仓库 KWOK 思路同源 |
| **验收标准** | 请求经 Gateway 按 EPP 的队列长度择优路由到推理后端 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Gateway API Inference Extension」，目标是体验 LLM 感知的推理网关。请给我完整的 YAML 清单，约 70 行，参考 llm-instance-gateway 项目的 kind quickstart：安装 Gateway API CRD 与 inference-extension，部署两个 fake vLLM 后端（模拟不同队列长度），配置 InferencePool + Gateway，验证请求被路由到队列更短的后端。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 15：Envoy AI Gateway 搭建

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~70 行 YAML |
| **核心实现** | Envoy AI Gateway 安装、多模型路由、按权重分流（后端用项目 13 的集群内推理服务或 ollama） |
| **验收标准** | 配置 90/10 流量分流（v1/v2），压 100 个请求统计实际比例偏差 < 10% |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Envoy AI Gateway」，目标是搭建 AI 流量网关。请给我完整的 YAML 清单，约 70 行，包含 Envoy AI Gateway 安装（helm）、两个 OpenAI 兼容后端（指向本地 ollama 或项目 13 的 Service）、按权重 90/10 路由配置，以及统计流量分配的验证脚本。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 16：MCP Client/Server 实现

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~120 行 Python |
| **核心实现** | MCP Server（JSON-RPC 2.0 + 工具注册）、MCP Client（工具发现 + 调用） |
| **验收标准** | Client 发现 Server 的 Tool，成功调用并返回结果 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「MCP Client/Server」，目标是实现 MCP 协议的 Agent 工具通信。请给我一个完整的 Python 文件，约 120 行，使用官方 MCP SDK 或手动实现 JSON-RPC 2.0，包含 Server（注册一个计算器工具）和 Client（发现工具并调用），验证完整调用链路。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 17：Dify + 本地模型构建 RAG Agent

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~100 行 YAML + 配置 |
| **核心实现** | Dify（docker-compose）、模型接入改用 ollama（原清单的 vLLM 后端在 Mac 不可跑）、知识库构建、RAG Agent 创建 |
| **验收标准** | 用户提问后，Agent 检索知识库并用本地模型生成带引用的回答 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「Dify + 本地模型 RAG Agent」，目标是构建一个 RAG Agent。请给我完整的 YAML 清单和配置，约 100 行，包含 Dify 部署（docker-compose）、模型接入改用 ollama（qwen3:4b）、知识库构建（文档 Ingestion）、RAG Agent 创建，验证端到端问答。只输出代码。`

**完成日期**：________
**踩坑记录**：________


## 🗂️ 第五阶段：综合项目（项目 18-20）

> **目标**：综合运用所学，完成端到端的 AI 基础设施项目

---

### [ ] 项目 18：迷你 LLM Serving Platform（收官综合）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 YAML + 脚本 |
| **核心实现** | Kind 上串联：项目 13 推理服务 + 项目 15 网关 + Prometheus + Grafana 轻量监控（原清单的 vLLM + HPA 改为 llama.cpp CPU 版） |
| **验收标准** | 一条脚本起全栈：模型部署、网关路由、监控大盘可见 QPS/延迟；另一条脚本全收 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「迷你 LLM Serving Platform」，目标是在 Kind 上串联完整推理平台。请给我完整的 YAML 清单和脚本，约 250 行，包含：llama.cpp CPU 推理 Deployment（复用项目 13）、Envoy 网关路由（复用项目 15）、kube-prometheus 轻量子集（Prometheus + Grafana）采集推理服务指标、Grafana 大盘 JSON（QPS/TTFT/内存），以及 all-in/all-out 两条脚本。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 19：训练 Checkpoint/Restore 与断点续训

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~120 行 Python + YAML |
| **核心实现** | 单机 PyTorch 训练的自动 Checkpoint、模拟中断（kill）后恢复；结合 K8s Job 重启策略或 Kueue 队列重提（多卡 DDP 在 Mac 不可行，单机版保留全部容错概念） |
| **验收标准** | 训练中断后从 Checkpoint 恢复，loss 曲线连续无跳变 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「训练 Checkpoint/Restore」，目标是实现训练容错。请给我一个完整的 Python 文件，约 120 行，实现单机 PyTorch 训练（MLP 分类任务即可）的周期性 Checkpoint（含优化器状态与 epoch），模拟 kill -9 中断，重启后从最近 Checkpoint 恢复并验证 loss 连续；再给一个 K8s Job YAML（restartPolicy: OnFailure）演示容器级自动重跑。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 20：LLM 服务调用链可观测（OpenTelemetry + Jaeger）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~80 行 YAML + Python |
| **核心实现** | OpenTelemetry Collector 部署、网关→推理服务的分布式追踪、TTFT 指标注入（原清单的 eBPF 部分砍除——macOS 无 eBPF） |
| **验收标准** | 在 Jaeger 中看到网关 → 推理的完整调用链与各段耗时 |

**🤖 开始提示词**：
> `我要开始 AI Infra 项目「LLM 服务调用链可观测」，目标是采集推理链路的追踪与指标。请给我完整的 YAML 清单和 Python 代码，约 80 行，包含：OpenTelemetry Collector + Jaeger 部署到 Kind、给一个 FastAPI 代理服务（转发到 llama.cpp）注入 OTel tracing、请求经代理到推理服务后在 Jaeger 中呈现多 span 调用链（含每段耗时）。只输出代码。`

**完成日期**：________
**踩坑记录**：________


## 📅 周计划

| 周次 | 内容 | 项目数 | 状态 |
|:---|:---|:---:|:---:|
| **第 1 周** | 项目 1-5（GPU 计算与 Metal 基础） | 5 | ✅ 已完成 |
| **第 2 周** | 项目 6-10（Kubernetes + GPU 编排） | 5 | ✅ 已完成 |
| **第 3 周** | 项目 11-12（存储与可观测补强） | 2 | ⏳ |
| **第 4 周** | 项目 13-15（推理服务化与网关） | 3 | ⏳ |
| **第 5 周** | 项目 16-18（MCP / RAG / 综合平台） | 3 | ⏳ |
| **第 6 周** | 项目 19-20（容错与追踪）+ 复盘 | 2 | ⏳ |


## 🏆 里程碑

- [x] **完成项目 1-5** → GPU 编程与性能分析能力（Metal/MLX 平行迁移实现）
- [x] **完成项目 6-10** → Kubernetes + GPU 编排能力（仿真容量 + KWOK 模拟）
- [ ] **完成项目 11-12** → 存储与集群可观测补齐
- [ ] **完成项目 13-17** → 推理服务化与 AI 网关/Agent 基础设施能力
- [ ] **完成项目 18-20** → 端到端 AI Infra 平台构建能力


## 📝 每日日志

| 日期 | 项目 | 耗时 | 收获 | 踩坑 |
|:---|:---|:---:|:---|:---|
| | | | | |
| | | | | |
| | | | | |


## 🔧 环境配置

```bash
# 1. Python 环境（独立 venv，不污染系统——inference 系列同款）
uv venv ~/venvs/llmlab && source ~/venvs/llmlab/bin/activate
pip install torch torchvision mlx mlx-lm transformers

# 2. Docker Desktop（macOS）
brew install --cask docker

# 3. Kind + kubectl + helm
brew install kind kubectl helm

# 4. KWOK（项目 10）
brew install kwok

# 5. ollama（第四阶段推理后端）
brew install ollama

# 注：vLLM/Triton/SGLang 等CUDA 系引擎在 Apple Silicon 不可用，
# 相关选型知识见 inference/12_framework_notes 的选型笔记。


## 📎 调整记录（2026-09，30 项 → 20 项）

### 已实现并保留（项目 1-10）

原 1-10 全部在 Apple Silicon 上以平行迁移方式实现，见上文各项目的「实现目录」链接。

### 改为交叉引用（与推理系列重复，不再单独立项）

| 原项目 | 去向 |
|:---|:---|
| 16 KV Cache 内存计算与 PagedAttention 模拟 | ✅ [`inference/09_kv_cache`](../inference/09_kv_cache/README.md)（144 KiB/token 公式零误差实测） |
| 17 模型量化实战 | ✅ [`inference/05_gguf_quant`](../inference/05_gguf_quant/README.md) + [`inference/06_mlx_quant`](../inference/06_mlx_quant/README.md) + [`finetune/06_export_gguf`](../finetune/06_export_gguf/README.md)（GGUF 三档 + MLX 自转 + 自训模型导出） |
| 19 Speculative Decoding 模拟 | ✅ [`inference/11_speculative`](../inference/11_speculative/README.md)（真机实测，含负优化区间） |

### 砍除（Mac 不可跑或生态原因，待有 GPU 环境再启用）

| 原项目 | 理由 |
|:---|:---|
| 11 vLLM 部署 / 13 SGLang / 15 引擎 Benchmark / 20 vLLM 调优 | vLLM/SGLang 依赖 CUDA，Apple Silicon 不可用；选型知识已由 [`inference/12_framework_notes`](../inference/12_framework_notes/README.md) 覆盖 |
| 12 Triton Inference Server | 无 macOS 支持 |
| 18 FlashAttention 复现 | 依赖 CUDA/Triton-GPU；分块思想已在 [`infra/04_gemm_tiling`](../infra/04_gemm_tiling/README.md) 用 GEMM tiling 讲透 |
| 24 KAgent 多 Agent 编排 | 生态早期、概念与项目 16/17（MCP/Dify）重叠 |
| 28 PD 分离架构模拟 | 需 GPU 集群；prefill/decode 两段概念已在推理系列实验 04/09/13 覆盖 |
| 30 AIBrix 多集群管理 | 依赖 vLLM 集群 |
| 29 的 eBPF 部分 | macOS 无 eBPF；OTel 追踪部分保留为新项目 20 |
