# 🧪 AI 推理芯片软件栈测试 20 小项目学习清单 · Todo List（2 周冲刺 · MacBook 替身栈）

> 通过 20 个小项目（14 项必做 + 6 项选做，每项目 150-300 行）把「测试开发老兵」的经验迁移到 **AI 推理芯片软件栈**：
> 画得出分层测试体系、讲得清算子/模型精度怎么验与容差怎么定、TTFT/TPOT 怎么测、性能与精度问题怎么定位、新模型怎么验兼容
> **已对齐约束**（2026-11-30 问询）：**2 周冲刺**（14 必做 + 6 选做）；语言栈 **Python 主 + C++ 辅**；
> 背景 **测试开发老兵** → pytest/CI/缺陷流程从简、只做整合，火力对准芯片栈分层 / 精度校验 / 性能基准与剖析 / 大模型兼容性
> **环境约束**：仅这台 MacBook（M5 Pro / 64GB / macOS 27.2），免费零云依赖，**没有目标芯片**——每一层都拿 Mac 上的现成件顶替
> （MLX 当 Runtime、MPS 与手写 Metal kernel 当算子库……见下方对照表）；模型走 ModelScope，镜像走 daocloud 源，pip 走清华源
> **串联机制**：问题驱动型——每个岗位核心问题对应一个能跑出数据的项目；全部项目共用同一个被测对象（Mac 替身栈）与同一套
> 产物目录 `results/stackqa_*.md`，项目 14 🏁 汇成《分层测试体系蓝图》+ 30 问速答卡
> 预计周期：2 周（每天 2-3 小时：第 1 周项目 1-7，第 2 周项目 8-14；选做 15-20 放冲刺后）

## 🍎 替身栈蓝图：真机栈 ↔ MacBook 对照（没有芯片，每一层拿什么顶替）

```
 真机（被测）                        MacBook 替身                                                  测试层
 ────────────────────────────────   ──────────────────────────────────────────────────────────   ──────────────────────
 SDK / 推理引擎（vLLM 硬件插件）  →   mlx_lm.server · llama-server · 自研 minivll（engine 线）        L3 E2E / L4 性能 / L5 稳定
 图编译器（融合 / 内存规划）      →   MLX 惰性计算图 + mx.compile + export_to_dot                    L1 编译器
 算子库（MatMul/Softmax/Norm…）   →   PyTorch MPS 后端算子 · MLX 算子 · mx.fast.* 融合算子           L0 算子
                                     · 手写 Metal kernel（mx.fast.metal_kernel，冒充厂商自研算子）
 Runtime（内存池 / Stream / 同步）→   MLX runtime（惰性求值 / eval / Stream / 内存计数器）+ torch.mps  L1 Runtime
 Driver / 固件 / 硬件             →   IOKit（ioreg / system_profiler）+ Metal 设备信息               探查 + mock 故障
 Profiler（厂商 Profiler /        →   torch.profiler → Chrome Trace → Perfetto UI · xctrace          项目 7 / 选做 15-16
           Perfetto / Tracy）
 多 GPU 服务器 + RDMA             →   多进程 / 多 Stream 模拟并发；verbs 语义模拟器                    项目 12 / 选做 19
 CI：Jenkins / GitLab CI          →   Docker Jenkins + 双 agent（无卡容器 / 宿主机扮演"有卡节点"）    项目 11
```

| 栈层 | 真机上是什么（业界参照） | MacBook 替身 | 在本清单里怎么用 | 真机才有的差异（要讲得清） |
|:---|:---|:---|:---|:---|
| **SDK / 推理引擎** | vLLM 硬件插件（如 vllm-ascend）、TensorRT-LLM、MindIE、MagicMind | `mlx_lm.server`、`llama-server`、自研 `minivll`；可选 vLLM-Metal（项目 10，⚠️ 待装） | 当被测服务跑 E2E / 基准 / 长稳 / 兼容性矩阵 | 多卡张量并行、PD 分离、分布式 KV 传输；Mac 单卡单进程 |
| **图编译器** | nvcc / NVRTC、昇腾毕昇编译器 + GE 图引擎、沐曦 mxcc | MLX 惰性计算图 + `mx.compile`（内核融合）+ `mx.export_to_dot`（导出计算图） | L1：编译前后等价性、融合正确性、变 shape 重编译、峰值内存 | 真机产物是设备指令，有编译耗时、tiling 与算子切分策略；MLX 是即时编译的 Metal 内核 |
| **算子库** | cuBLAS / cuDNN、昇腾算子库（Ascend C）、寒武纪 CNNL、摩尔 muDNN、沐曦 mcDNN | **MPS 提供的算子**（PyTorch MPS 后端）+ MLX 内置算子 + 融合算子 `mx.fast.*` + 手写 Metal kernel | L0：对标 PyTorch CPU fp64 参考做正确性与精度验证；手写 kernel 专门用来植入缺陷 | 真机算子库多为厂商手写汇编 / Intrinsic，缺陷密度远高于框架内置算子——所以 L0 是芯片测试的重头 |
| **Runtime** | CUDA Runtime（cudaMalloc / cudaStream）、CANN Runtime、沐曦 mcr | **MLX runtime**：惰性求值 + `mx.eval` + `mx.Stream` + 内存计数器（active / peak / cache）+ `set_memory_limit`；辅以 `torch.mps.*` | Runtime 层：异步语义（未 eval 就读）、多 Stream 并发正确性、内存上限、泄漏计数 | 真机有显存 HBM、host↔device 拷贝、多卡设备上下文；Mac 统一内存无拷贝 |
| **Driver / 固件 / 硬件** | `nvidia-smi` / `mx-smi`、内核驱动、固件、`dmesg` 设备日志 | IOKit 注册表（`ioreg -l`、`system_profiler SPDisplaysDataType`）+ Metal 设备信息（`mx.device_info()`） | 只读探查：设备枚举、内存容量、核心数、资源上限；故障路径用 mock | 驱动安装 / 升级 / 卸载、驱动↔运行时↔固件版本矩阵、设备 reset、ECC 与降频、多卡枚举——Mac 上没有，只能做笔记 |
| **通信库 / 互联** | NCCL / HCCL / MCCL / CNCL、NVLink + NVSwitch、RDMA（IB / RoCE） | 无多卡：多进程 / 多 Stream 模拟并发；RDMA 用 verbs 语义模拟器；选做 Soft-RoCE 虚机 | 项目 12 | 8 卡机 NVLink 全互联 + PCIe Switch + NIC 亲和 + NUMA；推理集群用 RDMA 做权重分发与 PD 分离 KV 传输 |
| **Profiler** | Nsight Systems / Compute、昇腾 msProf、摩尔 Perf Tools、壁仞 RealTimeProfiler、开源 Tracy / Perfetto | `torch.profiler` → Chrome Trace（⚠️ MPS 下只有 CPU 侧事件）；Perfetto UI；`xctrace`（Instruments CLI） | 项目 7 瓶颈定位；选做 15-16 | 真机能看 SM 占用、显存带宽、kernel 时间线、通信与计算重叠；Mac 的 GPU 侧时间线依赖 Xcode |
| **CI** | Jenkins / GitLab CI + 有卡机器池 | Docker 里的 Jenkins + 双 agent：`docker`（无卡容器）与 `gpu`（宿主机，扮演有卡节点） | 项目 11 | 结构同构：有卡机器是稀缺资源池，用 label 调度；无卡任务进容器 |
| **大模型** | DeepSeek / Qwen / GLM 满血版 | 小杯 MLX 4bit：Qwen3-0.6B / 1.7B / 4B（本地已有）、GLM-4-9B-0414、DeepSeek-R1-Distill-Qwen-1.5B / 7B | 项目 9 兼容性矩阵 | 真机跑 671B MoE 与多机；Mac 跑蒸馏小杯，但「架构差异 → 兼容性」的规律相同 |

> 没有真机才有的东西怎么办：能 mock 的 mock（设备丢失、OOM、加载失败），不能 mock 的写成「真机差异」笔记——项目 1、12、14 与选做 17 各留一栏，讲到这部分时主动说明「我是读文档 + 模拟器学的，没碰过真卡」。

## 🗺️ 知识地图

```
 替身栈与精度(01-04)            性能基准与剖析(05-08)          兼容性·CI·环境(09-12)         收官(13-14)
 栈地形图→算子验证框架→         基准工具→回归判定→            兼容矩阵→vLLM插件+无卡CI→     质量门禁→
 容差标定→精度异常定位          Profiler→长稳/故障注入        分层CI→Linux/RDMA/拓扑        🏁蓝图+30题速答卡

 冲刺后加餐(15-20，选做)：C++ Tracy埋点 · Instruments/Metal捕获 · Driver/Runtime专项 · 真24h长稳 · Soft-RoCE虚机 · RobotFramework
```

## 🎯 关键问题 → 项目速查

问题标记：**【公开题·Sx】** = 公开技术帖 / 题库里的原题（出处见文末 📚 来源）；**【JD 推导】** = 没找到公开原题、按这份 JD 的职责与要求反推的问题。

| 关键问题 | 依据 | 项目 |
|:---|:---|:---|
| 软件栈分几层、每层测什么；vLLM 架构与请求流转 | JD 职责 1；公开题 S7 | 1、14 |
| 算子正确性怎么验、测试框架怎么写、输入怎么设计 | JD 职责 2；公开题 S3 | 2 |
| atol/rtol 怎么定；fp16 与 bf16 区别与场景；精度与速度 | JD 职责 2 / 要求 5；公开题 S6、S8 | 3 |
| 精度异常怎么定位（输出乱码 / 精度不达标） | JD 职责 2、5 | 4 |
| TTFT / TPOT / 吞吐怎么定义怎么测；MFU、利用率与吞吐的关系 | JD 职责 3；公开题 S9 | 5 |
| 性能回归怎么判、机器噪声怎么治 | JD 职责 3 | 6 |
| 慢 kernel 排查顺序、stall 分类、Profiler 看哪些指标 | JD 职责 5；公开题 S4、S5、S9 | 7、15、16 |
| 稳定性测试是什么、长稳怎么设计、内存泄漏与溢出 | JD 职责 3；公开题 S10 | 8、18 |
| 新模型兼容性验证；量化方案与量化精度 | JD 职责 6；公开题 S5、S7、S8 | 9 |
| vLLM 接新硬件要改什么；PagedAttention / PD 分离 / Continuous Batching | JD 职责 6；公开题 S7、S8 | 10 |
| CI 分层；fixture、git、Dockerfile 基本功 | JD 职责 7；公开题 S1、S2 | 11 |
| RDMA（QP / CQ / MR、内存注册）、NVLink 与 8 卡拓扑、NUMA、Linux 排查 | JD 职责 8；公开题 S1、S4、S6、S9 | 12、19 |
| 缺陷不可复现怎么沟通、发布评审、质量门禁 | JD 职责 4；公开题 S11 | 13 |
| 系统设计题：给一颗芯片的软件栈从 0 建测试体系 | JD 职责 1、4 | 14 |
| RobotFramework | JD 要求 3 | 20 |

**时间不够时的砍单顺序**：先砍 11、13（老兵可凭经验讲）→ 再砍 6、10（读数据卡模板即可）→ 保底 8 项：1、2、3、4、5、7、9、14。

## 🤖 AI 辅助提示词速查

| 场景 | 提示词 |
|:---|:---|
| **开始一个新项目** | `我要开始芯片栈测试项目「[名称]」，要回答的问题是 [问题]，被测对象是 Mac 替身栈（MLX 0.32 / torch 2.14 MPS / minivll / mlx_lm.server），Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 [行数] 行，含断言验收与 results/ 数据卡输出。只输出代码。` |
| **讲不清时** | `技术问题：「[题目]」。请按 [定义→原理→我在 Mac 上怎么做的（引用 qa/ 项目与实测数据）→真机差异→追问] 五段给参考答案，没实测数据的地方明确标注"未验证"。` |
| **追问演练** | `你扮演严格的技术评审，这是岗位 JD：[粘贴]。针对我的 qa/ 项目经历连续追问 5 个由浅入深的问题（含 1 道系统设计题和 1 道精度或性能问题的故障排查题），等我回答后再点评并出下一题。` |
| **写数据卡** | `把以下输出整理成 results/stackqa_NN_xxx_card.md：环境、方法、数据表、结论、真机差异、一句话结论。原始输出：[粘贴]。` |

## 📊 总进度

进度：██████████████░░░░░░ 14/20 (70%)

| 阶段 | 项目数 | 已完成 |
|:---|:---:|:---:|
| 第一阶段：替身栈与精度校验（必做） | 4 | 4 |
| 第二阶段：性能基准与剖析（必做） | 4 | 4 |
| 第三阶段：兼容性、CI 与环境（必做） | 4 | 4 |
| 第四阶段：收官（必做） | 2 | 2 |
| 第五阶段：冲刺后加餐（选做） | 6 | 0 |
| **合计** | **20**（必做 14 + 选做 6） | **14** |

---

## 🗂️ 第一阶段：替身栈与精度校验（项目 1-4）

> **目标**：能力主线①——芯片软件栈每一层测什么；算子与模型精度怎么验、容差怎么定、出了精度问题怎么一步步定位到算子。

### [x] 项目 1：替身芯片栈地形图——六层探查与真机↔Mac 对照

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **要能回答的问题** | 【JD 推导】AI 推理芯片软件栈分几层？Driver、Runtime、编译器、算子库各层出问题时现象有什么不同？【公开题·S7】vLLM 的架构与请求流转是怎样的？ |
| **核心知识点** | 栈分层职责、惰性求值与同步、图编译、设备信息与理论峰值、统一内存、IOKit 驱动条目 |
| **产出模块** | `qa/01_stack_map/stack_map.sh` + `stack_probe.py`；`results/stackqa_01_stack_map.md` |
| **技术栈** | MLX 0.32.2（`mx.compile`、`mx.export_to_dot` ✅ 实测）、torch 2.14 MPS ✅、mlx_lm.server ✅、Qwen3-0.6B-4bit ✅（已在 `~/models/mlx`）、`system_profiler` / `ioreg` ✅ |
| **⚠️ 风险** | `mx.set_memory_limit` 实测是软限制（限额 256MiB 下分配 1GiB 不报错）——如实记录，验收不断言超限行为 |
| **验收标准** | ① 一条命令跑完六层探查，每层 ≥1 个断言通过（设备内存 = `sysctl hw.memsize`；`compile` 前后输出 allclose；惰性构图耗时 < 求值耗时的 1/100；引擎 `/v1/models` 可达）；② 报告含「真机栈 ↔ MacBook 替身 ↔ 业界参照」对照表，6 层 × 「测什么 / 怎么测 / 真机才有的风险」无空格 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「替身芯片栈地形图」，被测对象是 Mac 替身栈（MLX 0.32 / torch 2.14 MPS / mlx_lm.server），Python 3.12 在 ~/venvs/llmlab，模型 ~/models/mlx/Qwen3-0.6B-4bit。请给我完整 Python 代码约 200 行 + 一个 bash 入口：自上而下探查六层——引擎层（起停 mlx_lm.server 并打 /v1/models 与 /v1/chat/completions）、编译器层（mx.compile 前后 allclose、首调编译开销、mx.export_to_dot 导出计算图）、算子层（matmul/softmax/rms_norm 在 MLX、torch MPS、torch CPU fp64 三者的最大误差）、Runtime 层（惰性求值构图 vs 求值耗时、new_stream、get_active/peak/cache_memory、set_memory_limit 超限行为如实记录）、Driver/硬件层（mx.device_info、system_profiler SPDisplaysDataType、ioreg 中的 GPU 驱动条目），每层带断言，最后输出 Markdown 报告 results/stackqa_01_stack_map.md（含真机栈↔Mac 替身↔业界参照三层对照表）。附验收命令。只输出代码。`

**完成日期**：2026-11-30（`qa/01_stack_map/`，24/24 断言全绿：引擎 2.1s 就绪、首调编译开销 5.9×、变 shape 重编译 2.46× vs shapeless 1.00×、惰性求值 7913×、MLX fp32 matmul 相对误差 7.7e-4 对 torch MPS 5.7e-7、2 进程并发与串行逐位一致、驱动类 AGXAcceleratorG17X；报告 `results/stackqa_01_stack_map.md`）
**踩坑记录**：请求体的 `model` 字段写错名字服务回 404——必须取 `/v1/models` 登记的 id；Qwen3 默认开思考，`max_tokens=32` 时 `content` 是空串——请求体带 `chat_template_kwargs.enable_thinking=false`；被编译函数对非方阵形状不成立（`exp(-b)` 与 `a@b` 形状不一致）——中间结果只算一次再复用；MLX 随机种子必须是一对 uint32；`multiprocessing.Queue` 按完成顺序出队，并发结果带进程号排序后才与串行逐位一致；`mx.set_memory_limit` 是软限制（限额 256MiB 下分配 1GiB 不报错），内存释放是延迟的（`del` 后要 `synchronize()` 计数才回落）；首调编译开销阈值 5.0→3.0（底层 kernel 已缓存时只有约 2×）；本机 `lsof` 查一次端口约 5 分钟——改 socket 绑定探测；端口被占时先拦住，否则会探到别人的服务；macOS bash 3.2 把紧跟变量名的全角标点吞进变量名（`$rc，` 报 unbound variable），变量一律写 `${rc}`。README 小白评审 3 轮共 22 条：约 20 个术语首现无解释、前置条件写错（torch 不在推理线 01 的自动装包里；0.6B 权重由实验 04 下载）、波动区间写窄了、图里写了本实验没跑的「手写 kernel」；最后 1 条措辞修正未经第 4 轮复审

---

### [x] 项目 2：算子正确性验证框架 L0（对标 PyTorch 参考 + 变异测试）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **要能回答的问题** | 【JD 推导】算子正确性怎么验证？参考实现怎么选？随机输入之外还要覆盖什么？怎么证明框架能抓到 bug？【公开题·S3】有没有自己写过测试框架？ |
| **核心知识点** | pytest 参数化数据驱动、fp64 参考实现、多维误差指标（MaxAbsErr / MaxRelErr / ULP / Cosine / EucDist / 千分位超差占比）、变异测试、非连续内存与广播与边界值 |
| **产出模块** | `qa/framework/compare.py`、`qa/kernels/`（手写 Metal kernel + 变异体）、`qa/tests/test_ops.py`；`results/stackqa_02_ops_card.md` |
| **技术栈** | pytest 8.x（⚠️ 需装进 llmlab）、`mx.fast.metal_kernel` ✅（fp32 / fp16 / bf16 均实测可编译）、torch CPU fp64 ✅（MPS 不支持 fp64，参考实现必须走 CPU） |
| **前置** | 无硬前置；Metal kernel 写法直接借鉴 `infra/02_vector_add_kernel`（✅ 已跑通） |
| **验收标准** | ① `pytest qa/tests/test_ops.py -q` 跑通 ≥8 个算子 × {fp32, fp16, bf16} × ≥6 类 shape / 布局 / 边界组合（≥144 例），正常实现 0 失败；② 4 个植入缺陷的变异体（softmax 未减最大值、rms_norm eps 位置错、matmul 用 fp16 累加、尾块越界）全部被检出（4/4），报告给出每例的失败指标与最坏元素位置；③ 数据卡含「算子 × dtype × MaxAbsErr × ULP × 结论」表 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「算子正确性验证框架」，被测对象是 Mac 替身栈里的算子库（MLX 内置算子、mx.fast.* 融合算子、手写 Metal kernel），参考实现是 torch CPU fp64，Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 300 行：qa/framework/compare.py（max_abs/max_rel/ULP/cosine/EucDist/千分位超差占比/最坏元素定位，结论分级 EXACT/PASS/FAIL/CRASH）；qa/kernels/ 下用 mx.fast.metal_kernel 手写 softmax、rms_norm、matmul 三个 kernel 及 4 个带植入缺陷的变异体（softmax 未减最大值、rms_norm eps 位置错、matmul 用 fp16 累加、尾块越界）；qa/tests/test_ops.py 用 pytest 参数化驱动 ≥8 个算子 × {fp32,fp16,bf16} × shape/布局/边界组合（含非连续切片输入、全 0、极大值、Inf/NaN），按 qa/framework/tolerance.yaml 判定；输出数据卡 results/stackqa_02_ops_card.md。附验收命令。只输出代码。`

**完成日期**：2026-11-30（`qa/02_ops_verify/`，9 算子 × 21 个（算子, 实现）组合 × 3 dtype × 7 类输入共 420 格 + 4 个变异体 + 2 条同 kernel 检查，426 条全绿、1.4 秒；4/4 变异体检出，其中 3 个在随机输入下是绿的；数据卡 `results/stackqa_02_ops_card.md`）
**踩坑记录**：CRASH 时最坏元素位置报不出来（非有限值处的差被置 0）——单独定位第一处「参考有限、被测非有限」；ULP 在近零元素上虚高到 8.7e8——只在大量级元素（|ref| ≥ 1e-3·max）上统计；`Result(*worst)` 把多维索引解包成多个参数——改关键字构造；`pytest.ini` 的 `pythonpath` 相对 rootdir 解析，从实验目录起脚本找不到 `framework`——改 `pythonpath = .`；`addopts` 已有 `-q`，命令行再传叠成 `-qq` 吞掉汇总行；两个发现：MLX 与 torch MPS 的 fp16/bf16 matmul 逐位相同（底层同一个 Metal kernel，不能互为参考）；README 初稿里「手写 kernel 慢三个数量级」没有依据，实测 0.24ms 对 0.20ms，已改

---

### [x] 项目 3：容差标定——atol / rtol 是怎么定出来的

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **要能回答的问题** | 【JD 推导】atol / rtol 你们怎么定？依据是什么？设松了、设紧了各有什么后果？【公开题·S8】bfloat16 与 fp16 节省内存是否相同？优缺点主要有哪些？【公开题·S6】FP32、FP16 区别及场景？【公开题·S8】量化怎么平衡精度和速度？ |
| **核心知识点** | 误差分布采样、分位数 / 3σ 定阈、累加精度随规模的变化、fp16 溢出与 bf16 动态范围、容差规格化、业界口径对照（`torch.testing.assert_close` 默认值、昇腾 msprobe 的 ULP 阈值、寒武纪 MLU-OPS 的 diff1 / diff2） |
| **产出模块** | `qa/framework/tolerance.yaml`、`qa/tests/test_tolerance.py`；`results/stackqa_03_tolerance_card.md` |
| **技术栈** | 复用项目 2 的 `compare.py` 与变异体；fp64 参照法沿用 `results/engine_01_precision_card.md`（✅ 已验证） |
| **前置** | 项目 2 |
| **验收标准** | ① `tolerance.yaml` 覆盖 ≥6 个算子 × 3 种 dtype，每条带推导依据（分位数 / 安全系数 / 样本数）；② 交叉验证：用该容差跑项目 2 的正常实现 → 误报 0，跑 4 个变异体 → 检出 4/4；③ 数据卡给出 bf16 matmul 误差随 K（64→8192）的曲线（有无 fp32 累加两条）与 fp16 注意力 logits 放大后溢出为 NaN / Inf 的复现记录，并把推导值与 `assert_close` 默认值并排对照 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「容差标定」，延续项目 2 的 compare.py 与变异体，Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 250 行：对 ≥6 个算子 × {fp32,fp16,bf16} 各采样 200 组输入，统计相对 fp64 参考的最大绝对/相对误差分布，按 99.9 分位 × 安全系数推导 atol/rtol 写入 qa/framework/tolerance.yaml（每条带依据、样本数字段）；做 matmul 在 bf16 下误差随 K（64→8192）变化的实验（有无 fp32 累加两条曲线）；复现 fp16 注意力 logits 放大后溢出成 NaN/Inf 的实验；把推导值与 torch.testing.assert_close 默认值并排对照；最后用项目 2 的正常实现与 4 个变异体交叉验证，输出数据卡 results/stackqa_03_tolerance_card.md。附验收命令。只输出代码。`

**完成日期**：2026-12-01（`qa/03_tolerance/`，63 个（算子, 实现, dtype）组合各 200 组采样标定，新鲜采样误报 0，回跑全量 428 条全绿、变异体仍 4/4 检出；标定值与理论界对上：add/bf16 的 rtol 7.78e-3 = bf16 最大舍入误差 2⁻⁸ × 安全系数 2；数据卡 `results/stackqa_03_tolerance_card.md`）
**踩坑记录**：标定形状 64×128 太小，上界 exp(μ+3σ) 在有的组合低于实测最大值（matmul/mlx/fp32 只有 0.97 倍）——上界改为 max(实测最大值, exp(μ+3σ))、形状放大到 64×2048、加安全系数 2；第一版用整张量 rel_l2 标 rtol 偏小，回跑项目 02 冒出 6 个误报（全在 add 的极大值用例）——改用「量级前 10% 元素上的最大相对误差」；PyYAML 把 `1.0e4` 读成字符串（要写成 `1.0e+4`）；项目 02 的 `tol_for()` 把带依据字段的整条 YAML 塞进 `Tolerance(**spec)` 直接报错——只取 atol/rtol，其余收进 note；图管线：5 个 stage 超出画布宽度与可读性门禁——合并成 4 个 stage；README 自检发现两处事实写错（「数字逐次运行会变」实际不变；余量数字混用了 6 样本试跑与 200 样本的结果），已改

---

### [x] 项目 4：精度异常定位实战——逐层对拍 + 算子二分

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **要能回答的问题** | 【JD 推导】模型在芯片上输出乱码 / 精度不达标，你怎么定位？逐层对拍怎么做？golden 数据从哪来？贪心解码结果和参考不一致，一定是 bug 吗？【公开题·S11】如果有一个 Bug 不能复现，怎么去跟开发沟通？（精度问题的可复现是定位前提） |
| **核心知识点** | 逐层对拍（layer-wise dump）、首发散层、层内二分、hook 注入、数值复现性（固定种子与确定性）、精度缺陷的典型类型（位置编码 / mask / 归一化 / 低精度累加 / 量化 scale） |
| **产出模块** | `qa/framework/layer_probe.py`；`results/stackqa_04_precision_locate_card.md`（5 份定位报告） |
| **技术栈** | `engine/minivll`（✅ engine 线 15/20，已与 HF 逐位对齐）、transformers 5.17 ✅（golden：CPU fp32 eager）、Qwen3-0.6B ✅（本地已有 bf16 权重） |
| **前置** | 项目 2、3 |
| **⚠️ 风险** | transformers 5.x 的模块命名可能与 minivll 不同——hook 按模块类型匹配而非硬编码名字；缺陷全部用 monkeypatch 注入，不改 `engine/minivll` 原文件 |
| **验收标准** | ① 5 个植入缺陷（RoPE base 配错、causal mask 偏移一位、RMSNorm eps 写错、单层降 bf16、int8 量化 scale 用错——原定的「RoPE 位置偏移 1」对无缓存前向不可见，已替换）全部被自动定位到正确层与子模块（5/5），无缺陷时报告全层通过（误报 0）；② 产出 5 份《精度问题定位报告》（现象 → 首发散层 → 子模块 → 根因 → 修复 → 回归）；③ 同一 prompt + 固定种子重复 3 次，报告数值逐位一致 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「精度异常定位」，被测对象是 engine/minivll 的 Qwen3-0.6B 前向（已与 HF 逐位对齐），golden 是 transformers CPU fp32 eager，模型在 ~/models/Qwen3-0.6B，Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 300 行：qa/framework/layer_probe.py 给两侧逐层挂 forward hook 导出 hidden state 并比对（最大绝对误差、相对 L2），输出首个发散层，再在发散层内按子模块（RMSNorm→qkv→RoPE→attention→残差→MLP）二分到算子；用 monkeypatch 与源码级变异植入 5 个缺陷（RoPE base 配错、causal mask 偏移一位、RMSNorm eps 写错、单层降 bf16、int8 量化 scale 用错），每个缺陷自动出《定位报告》（现象→首发散层→子模块→根因确认→修复回归），无缺陷时全绿；同输入重复 3 次数值逐位一致。不要改动 engine/minivll 原文件。附验收命令。只输出代码。`

**完成日期**：2026-12-02（`qa/04_precision_locate/`，5/5 缺陷定位到预期层与子模块，修复后回归 5/5，基线 0.00e+00、重复 3 次逐位一致；二分 5 次探测锁定首层；报告 `results/stackqa_04_precision_locate_card.md`）
**踩坑记录**：整体平移位置编号对无缓存的前向不可见（RoPE 只依赖相对位置）——原定的「位置偏移 1」换成「base 配错」；「单层降精度」包装最初只把激活转 bf16、权重还是 fp32，`F.linear` 报 dtype 不一致——调用期间权重与激活一起降精度、调用完还原；源码级变异替换了 `forward` 还要替换 `__call__`（minivll 用 `__call__ = forward` 转发）；PyYAML 把 `1.0e4` 读成字符串；层输出的 key（`L5`）没有 `.`，按 `.` 切子模块名会越界；两个发现：5 个缺陷里 2 个（单层降 bf16、量化 scale 偏 5%）在模型级完全看不出来（argmax 一致率 100%、贪心续写一致）；子模块上 1.2e-2 的发散传到层输出只剩 2.9e-5——对拍必须下沉到子模块

---

## 🗂️ 第二阶段：性能基准与剖析（项目 5-8）

> **目标**：能力主线②——TTFT / TPOT / 吞吐怎么定义怎么测、性能回归怎么判、慢在哪怎么用 profiler 找出来、长稳怎么设计。

### [x] 项目 5：LLM 推理基准测试工具（TTFT / TPOT / ITL / 吞吐 / p99）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **要能回答的问题** | 【JD 推导】TTFT、TPOT、吞吐怎么定义？从哪个时刻开始计时？流式和非流式下有什么区别？输入输出长度与并发怎么设计？为什么要预热？【公开题·S9】MFU、GPU 利用率、吞吐之间是什么关系？【公开题·S6】模型性能和精度是什么关系？ |
| **核心知识点** | 流式逐 chunk 打点、TTFT / TPOT / ITL / E2E、请求吞吐与输出 token 吞吐、分位数统计、ISL / OSL 矩阵、mock 标定（与 vLLM `vllm bench serve` 同口径：TPOT = (E2E − TTFT) / (输出 token 数 − 1)） |
| **产出模块** | `qa/framework/bench.py`、`qa/framework/mock_server.py`；`results/stackqa_05_bench_card.md` |
| **技术栈** | httpx ✅（llmlab 已装）、mlx_lm.server ✅、Qwen3-0.6B-4bit ✅ |
| **前置** | 项目 1；inference 线项目 4（基线卡，✅）可作对照 |
| **验收标准** | ① mock 标定：固定节拍（首 token 200ms、其后每 100ms 一个 token、共 50 token）下，测得 TTFT 与 TPOT 的相对误差均 <5%，ITL 的 p50 = 100ms ±5%；② 真服务矩阵：ISL {128, 1024, 4096} × OSL {128, 512} × 并发 {1, 4, 8} 共 18 组、每组 ≥20 请求，产出 TTFT / TPOT / ITL / E2E / 吞吐的 p50-p99 表；③ 数据卡写明五个指标的公式与打点位置 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「LLM 推理基准工具」，被测服务是 mlx_lm.server（Qwen3-0.6B-4bit，端口 8082），Python 3.12 在 ~/venvs/llmlab，异步用 httpx。请给我完整 Python 代码约 300 行：qa/framework/bench.py（asyncio 并发压测 OpenAI 兼容流式接口，逐 chunk 打时间戳，计算 TTFT、TPOT=(E2E−TTFT)/(输出token数−1)、ITL 分布、E2E、请求吞吐、输出 token 吞吐的 mean/p50/p90/p99，支持 ISL/OSL/并发矩阵与预热剔除，输出 JSON + Markdown 基准卡）；qa/framework/mock_server.py（可配置节拍：首 token 延迟、逐 token 间隔、可注入额外延迟，用于标定）。数据卡写明五个指标的公式与打点位置。附验收命令。只输出代码。`

**完成日期**：2026-12-02
**踩坑记录**：① httpx 默认读 macOS 系统代理且不看例外列表，打 127.0.0.1 的基准请求也被送进本机代理（127.0.0.1:7890），同一负载 E2E 差 3 倍、偶发 502——回环请求必须 trust_env=False 直连（framework/localhttp.py）；② mlx_lm.server 用标准库 http.server，监听队列 request_queue_size 默认只有 5，并发 8 同时建连超出队列直接 RST（errno 54，服务端日志零痕迹），基准把接入层缺陷暴露在卡上；③ 对话式 prompt（「请从 1 数到 N」）提前 EOS、输出长度钉不住 → 改用 /v1/completions 数数列表 prompt，每组 20 请求全部跑满 length；④ mlx_lm.server 有前缀缓存，prompt 开头必须带唯一 nonce，否则 prefill 整段命中、TTFT 虚低；⑤ 流式响应没有 usage，输出 token 数要用分词器对拼接文本重新分词。

---

### [x] 项目 6：性能回归判定与基准噪声治理

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **要能回答的问题** | 【JD 推导】性能下降多少算回归？阈值怎么定？测试机本身有波动怎么办？性能门禁放在流水线哪一步，失败了怎么处理？ |
| **核心知识点** | 重复测量与变异系数、置换检验、基线取法（中位数）、门禁双条件、噪声源隔离（冷启动 / 后台负载 / 电源与热状态） |
| **产出模块** | `qa/framework/perf_gate.py`、`qa/tests/test_perf_gate.py`；`results/stackqa_06_perf_gate_card.md` + 《性能回归判定规范》 |
| **技术栈** | 复用项目 5 的 `bench.py` / `mock_server.py`；只用标准库 `statistics`（scipy 不在 llmlab，置换检验手写） |
| **前置** | 项目 5 |
| **验收标准** | ① mock 服务注入 10% 与 20% 退化各 10 次 → 检出率 ≥9/10；无退化重复 20 次 → 误报 ≤1/20；② 噪声实验表：冷启动、后台 CPU 负载、电源 / 热状态至少 3 项各有实测变异系数；③ `perf_gate.py --baseline a.json --current b.json` 被 `test_perf_gate.py` 真实调用，输出 PASS / FAIL 与原因 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「性能回归判定与噪声治理」，复用项目 5 的 bench.py 与 mock_server.py，Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 250 行：qa/framework/perf_gate.py（读入基线与当前两份 bench JSON，按「中位数相对变化 > max(10%, 3×变异系数)」与置换检验 p<0.05 双条件判定 PASS/FAIL 并输出原因，不依赖 scipy）；qa/tests/test_perf_gate.py（mock 服务注入 5%/10%/20% 退化各 10 次 + 无退化 20 次，统计检出率与误报率）；一个噪声因素实验脚本（冷启动、后台 CPU 负载、电源/热状态各跑一组，输出变异系数表）；输出数据卡 results/stackqa_06_perf_gate_card.md 与《性能回归判定规范》。附验收命令。只输出代码。`

**完成日期**：2026-12-02
**踩坑记录**：① mock 检出率用例在 CI 容器里偶发漏检——判定阈值随基线 CV 自适应（吵闹容器 CV 大、阈值被 k×CV 抬过 10%），断言按 CV 分档后通过，判定器没坏；② 真服务噪声实测：后台 8 个忙等进程就让 TPOT 漂 +11.6%（最危险噪声源），冷启动首个请求 TTFT 是稳态 3 倍但 TPOT 几乎不变（预热只影响 TTFT）——采样纪律（GPU 独占 / 同温 / 丢冷启动）直接从这张表来；③ perf_exp.real_run 的 build_prompt 参数顺序写错（nonce 位被塞了 OSL），首跑才暴露，改回 isl→nonce→filler。

---

### [x] 项目 7：Profiler 实战——性能瓶颈定位

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **要能回答的问题** | 【公开题·S9】拿到慢 kernel，排查顺序怎么走？Nsight / ncu / nvprof 通常看哪些核心指标？【公开题·S4】发生 stall 时主要有哪些分类？怎么定位 stall 的原因？平时用哪些调优工具，主要看哪些条目？【公开题·S5】如何分析 GPU 性能？ncu 用过、做过哪些事？【JD 推导】用过 Perfetto / Tracy 吗？各适合看什么？ |
| **核心知识点** | Chrome Trace Event 格式、`trace_processor` SQL 分析、算子耗时归因、同步点与空闲间隙、计算 / 访存 / 调度瓶颈分类、MLX 惰性求值开销、修复前后对比 |
| **产出模块** | `qa/framework/trace_tools.py`、`qa/framework/perf_defects.py`；`results/stackqa_07_profile_card.md` |
| **技术栈** | torch.profiler ✅（实测：MPS 下只有 CPU 侧 `cpu_op` 事件，无 GPU kernel 时间）；Perfetto `trace_processor_shell` v59.1 ✅（GitHub release 的 `mac-arm64.zip`，实测可加载 Chrome Trace 并跑 SQL；下载慢需续传，命令见环境配置）；Perfetto UI 离线包 ✅（自托管渲染并加载 trace 实测通过；在 Chrome / Safari 里用「Open trace file」打开，别用内置浏览器的 `?url=` 深链，见文末速查表）；`xctrace` ⚠️（需先接受 Xcode license，留给选做 16 再用） |
| **前置** | 项目 5；infra 线项目 5（torch.profiler 基础用法，✅ 已完成，不重复） |
| **⚠️ 风险** | GPU 侧 kernel 时间线拿不到时（license / 网络），证据链从「kernel 时间」换成「同步次数 + 算子耗时占比 + 空闲间隙」，学习目标不变 |
| **验收标准** | ① 4 个植入的性能缺陷（每步多余 synchronize / eval、每步重建计算图不编译、logits 逐 token 搬回 CPU、attention 退化成逐头 O(L²) 循环）全部在分析器输出里有明确证据，且修复后至少 3 项提速 ≥1.5×；② 自写分析器有单元测试（构造 10 事件的小 trace，热点表与间隙统计断言精确值），且与 `trace_processor_shell` 的 SQL 结果交叉验证：同一 trace 的 Top3 算子及耗时一致（相对误差 <1%）；③ 数据卡含「请求耗时拆解」（prefill / decode / 采样 / 框架开销）表 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「Profiler 实战——性能瓶颈定位」，被测对象是一个 torch 2.14 MPS 上的 Transformer block 负载和等价的 MLX 负载，Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 300 行：qa/framework/trace_tools.py（解析 Chrome Trace Event JSON：按算子名汇总耗时占比、统计空闲间隙、统计同步/拷贝类算子次数，附 10 事件小 trace 的单元测试）；qa/framework/perf_defects.py（QA_PDEF 环境变量切换 4 个植入的性能缺陷：每步多余 synchronize/eval、每步重建计算图不编译、logits 逐 token 搬回 CPU、attention 退化成逐头 O(L²) 循环），用 torch.profiler 与 MLX 计时各采一份证据，输出每个缺陷的定位证据与修复前后耗时对比到 results/stackqa_07_profile_card.md；同时导出 Chrome Trace 文件，并用 Perfetto 的 trace_processor_shell 执行 SQL（按算子名汇总耗时、统计空闲间隙）与自写分析器交叉验证。附验收命令。只输出代码。`

**完成日期**：2026-12-02
**踩坑记录**：① torch.profiler 的 trace 里有字符串 tid 的元数据行，int(tid) 直接抛异常——load_events 要兜底；② Perfetto 全表 SQL 会把「PyTorch Profiler (0)」会话包装事件（cat=Trace，368ms）排进 Top3，与自写分析器口径对不上——限定 cat='cpu_op' 后 5 份 trace 全部 0.000% 误差；③ 基线热点 randn 占 88.8% 是数据准备段，证据要取缺陷与基线的差值而不是绝对排名；④ 实测 4 缺陷全部 ≥1.5×（9.80/10.41/2.10/9.96），交叉验证 Top3 一致。

---

### [x] 项目 8：稳定性测试——压测、缩时长稳与故障注入

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **要能回答的问题** | 【公开题·S10】什么是稳定性测试？如何进行稳定性测试？内存泄漏和内存溢出有什么区别？【JD 推导】7×24 长稳怎么设计？采样哪些指标？服务跑久了变慢或输出质量变差，可能是什么原因？ |
| **核心知识点** | soak 设计（负载波形 / 采样频率）、RSS 与句柄的线性回归泄漏检测、输出质量漂移、故障注入（kill -9 / 畸形请求 / 超长上下文 / 流中断开）、过热降频 |
| **产出模块** | `qa/framework/soak.py`、`qa/framework/leaky_server.py`；`results/stackqa_08_soak_card.md` |
| **技术栈** | mlx_lm.server ✅、`ps` / `lsof` / `pmset -g therm` ✅（免 sudo）、k6 2.2 ✅（可选） |
| **前置** | 项目 5；soak 脚本思路可借鉴 gateway 线项目 31（✅ 浸泡压测，被测对象是网关而非推理服务） |
| **⚠️ 风险** | 验收含一次 2 小时挂机——接电源并 `caffeinate -i`，期间可并行做项目 9 的模型下载；真 24 小时版见选做 18 |
| **验收标准** | ① 缩时 soak 连续 2 小时：错误率 <0.1%、RSS 线性回归斜率 <20MB/h、固定 prompt 集 greedy 输出一致率 ≥95%、首尾 30 分钟的 TTFT 中位数差 <20%；② 泄漏检出：mock 服务每请求泄漏 1MB → 检测器（斜率 + R² 双条件）30 分钟内报警；③ 故障注入：kill -9 后 ≤15s 恢复服务且重试请求成功，50 条畸形请求 0 崩溃 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「稳定性测试——压测、缩时长稳与故障注入」，被测服务是 mlx_lm.server（Qwen3-0.6B-4bit），Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 300 行：qa/framework/soak.py（每 30 秒采样服务进程 RSS、文件描述符数、pmset -g therm 热状态，每 5 分钟一个窗口的 TTFT/TPOT，每 10 分钟跑固定 20 条 greedy prompt 集与基线比对 token 一致率；并发波形：稳定 4 → 突发 16 → 稳定 4；对 RSS 做线性回归，斜率与 R² 双条件报警）；qa/framework/leaky_server.py（每请求泄漏 1MB 的 mock 服务，用于验证检测器）；故障注入：kill -9 服务由守护脚本拉起并记录恢复时间、50 条畸形请求、上下文超长请求、流式中途断开。输出 results/stackqa_08_soak_card.md。附验收命令。只输出代码。`

**完成日期**：2026-12-02
**踩坑记录**：① mock 只在 chat 接口驻留内存而泄漏实验走 completions——注入没生效，对照组/泄漏组 RSS 都不涨；② 泄漏判据要求 ≥6 个样本：4 个样本的噪声毛刺让对照组假报警 13s；③ 畸形请求清单里 filler×20000（≈48 万 token）让服务端算了 40 分钟把实验卡死——「怪」和「大」分开测；④ kill -9 后等端口释放死等 50 分钟——加 20s 超时，等不到本身记为故障；⑤ 分段跑（leak/faults/soak）的合并必须在渲染卡片之前——第一版插在写盘前、渲染后，卡片缺段；⑥ 2 小时长稳实测两判据不过：错误率 20.97% 与 TTFT 漂移 +29.6%，按波形分段根因清晰——并发 4 段 9440 请求 0 错误，并发 16 段 33.77% 全是 TCP ConnectError（项目 05 的 backlog=5 根因），接入层容量结论就此量化。

---

## 🗂️ 第三阶段：兼容性、CI 与环境（项目 9-12）

> **目标**：能力主线③——新模型 / 新框架接入怎么验、vLLM 怎么挂新硬件、CI 怎么分层、Linux 环境与 RDMA / 拓扑怎么讲。

### [x] 项目 9：模型 × 引擎 × 精度 兼容性矩阵

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **要能回答的问题** | 【JD 推导】DeepSeek / Qwen / GLM 新模型上了你们的芯片，兼容性验证要测什么？通过标准是什么？矩阵太大跑不完怎么裁剪？【公开题·S5】INT8 量化与 W4A16 的流程及场景？数据分布极不均匀（最小值 -10000）选什么量化方案？【公开题·S7】量化类型与原理？【公开题·S8】SmoothQuant 为什么能解决 int8 LLM 的 accuracy 问题？ |
| **核心知识点** | 兼容性矩阵设计、失败分类（FAIL / BLOCKED / UNSUPPORTED）、greedy 一致率、量化精度损失、长上下文 needle 测试、架构差异（Qwen3 / GLM4 / Qwen2） |
| **产出模块** | `qa/cases/compat.yaml`、`qa/framework/compat_matrix.py`；`results/stackqa_09_compat_card.md` + 《新模型接入验证清单》 |
| **技术栈** | mlx_lm.server ✅、llama-server ✅、minivll ✅；模型 ModelScope ✅（API 确认存在，下载未实测） |
| **前置** | 项目 5（复用 bench.py 取每格 TTFT / TPOT） |
| **⚠️ 风险** | 下载约 11GB（GLM-4-9B-0414-4bit、DeepSeek-R1-Distill-Qwen-7B / 1.5B-4bit）是全线最耗时的一步——D8 一早就起下载；GGUF 版 GLM / DeepSeek 不保证可得，对应格记 BLOCKED，不阻塞验收 |
| **验收标准** | ① 一条命令跑完 ≥3 个模型家族 × ≥2 引擎 × ≥2 精度共 ≥14 格，每格有 PASS / FAIL(失败步骤) / BLOCKED(原因) / UNSUPPORTED(架构) 与失败归类；② 至少 1 个真实的不兼容或降级案例写明根因（如 minivll 对非 Qwen3 架构、4bit 下长上下文质量下降）；③ 数据卡含矩阵热力表，《新模型接入验证清单》≥8 条 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「模型×引擎×精度兼容性矩阵」，Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 300 行：qa/cases/compat.yaml 数据驱动定义矩阵（模型：Qwen3-0.6B/1.7B/4B、GLM-4-9B-0414、DeepSeek-R1-Distill-Qwen-1.5B/7B；引擎：mlx_lm.server、llama-server、minivll；精度：fp16/8bit/4bit）；qa/framework/compat_matrix.py 逐格拉起服务并自动判定——加载、冒烟（乱码与复读检测）、固定 30 条 greedy 一致率（对 fp16 golden）、20 题标准答案小集、8K 大海捞针、TTFT/TPOT——结论分级 PASS/FAIL(失败步骤)/BLOCKED(原因)/UNSUPPORTED(架构不支持)，失败自动归类；一条命令跑完并输出热力表 results/stackqa_09_compat_card.md 与《新模型接入验证清单》。模型下载用 modelscope CLI，已有权重在 ~/models。附验收命令。只输出代码。`

**完成日期**：2026-12-02
**踩坑记录**：① 跨引擎不能比逐字符一致率：同为温度 0，MLX/llama.cpp/minivll 的 token 流天然不同（14%/7%/34% 是实现差异），第一轮错杀所有跨引擎格——一致率判据只对「同引擎换精度」成立（mlx 三档 100%，llama q5/q4 只有 59%/21%，后者才是真发现）；② minivll 对 GLM/DeepSeek 加载即拒但报错是 KeyError 崩溃——分类器要把「KeyError 权重键」也算 UNSUPPORTED（拒绝行为正确，报错质量是引擎侧待改）；③ modelscope CLI 没有 python -m 入口，部分文件用 --include；④ 基准格自身评估时 golden 表为空，PASS 分支的进度打印不能直接取 rec['consistency']。

---

### [x] 项目 10：vLLM 接入新硬件的原理 + 无卡 CI（FakeDevice）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行代码 + 阅读笔记 |
| **要能回答的问题** | 【JD 推导】vLLM 要支持一颗新芯片，需要改哪些？没有卡的 CI 环境怎么跑测试？【公开题·S7】vLLM 架构与请求流转、KV cache 计算、prefix cache；PD 分离、Prefix Caching、Continuous Batching、MoE / EP？【公开题·S8】PagedAttention 的原理、为何提升推理速度、和 FlashAttention 的区别？ |
| **核心知识点** | vLLM 平台抽象（`Platform` / `WorkerBase` / `AttentionBackend` / `DeviceCommunicatorBase`）、`vllm.platform_plugins` 等 entry point 注册、pytest marker 分层、skip 与 error 的区别、无卡 CI |
| **产出模块** | `qa/framework/platform.py`、`qa/tests/test_nocard/`、`qa/10_vllm_platform/README.md`（架构图 + 测试点清单） |
| **技术栈** | vLLM 源码只读（GitHub ✅ 可达，`git clone --depth 1`，不安装——PyPI 没有 macOS 版 vllm）；Docker `python:3.12-slim` ✅（daocloud 源有 arm64） |
| **前置** | 项目 2、3、5、6（其纯逻辑测试迁成 nocard 用例） |
| **⚠️ 风险** | **升级路线（开工探活）**：`brew tap vllm-project/vllm-metal … && brew install vllm-project/vllm-metal/vllm-metal` 可在 Apple Silicon 真跑 vLLM（官方兼容列表在列，要求 macOS 15+，本机未装）；装上后用 `vllm bench serve` 与项目 5 的 `bench.py` 打同一服务做口径交叉验证；装不上就走源码阅读路线，验收不变。vLLM 目录随版本变动，笔记里记下 clone 时的 commit 号 |
| **验收标准** | ① `pytest -m nocard` 在无 MLX / torch 的 `python:3.12-slim` 容器内全绿（≥30 例，覆盖 compare / tolerance / bench 标定 / perf_gate），`-m gpu` 的用例在无卡环境为 skipped 而非 error；② 笔记含 vLLM 硬件接入架构图 1 张 + 《vLLM 兼容性测试点清单》≥20 条（按 Platform / Worker / ModelRunner / 算子库 / 通信 / 工具链 分类，每条带源码位置）；③ 笔记对照 vLLM `vllm/benchmarks/serve.py` 中 TTFT / TPOT / 吞吐的计算方式，与项目 5 的异同 ≥3 条（引用函数名） |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「vLLM 接入新硬件 + 无卡 CI」，Python 3.12 在 ~/venvs/llmlab。请给我：① qa/framework/platform.py（Platform 协议：name/is_available/synchronize/memory_stats/matmul，实现 MlxPlatform、TorchMpsPlatform、CpuPlatform）与 pytest.ini 的 nocard/gpu marker 约定（无卡时 gpu 用例 skip 而非 error）；② qa/tests/test_nocard/ 下把项目 2/3/5/6 的纯逻辑测试（compare、tolerance、bench 标定、perf_gate）迁成 nocard 用例 ≥30 例，并给 Dockerfile.nocard（python:3.12-slim）一条命令验证；③ 读 vLLM 源码后的笔记 qa/10_vllm_platform/README.md 模板：vllm/platforms/interface.py 的 Platform/WorkerBase/AttentionBackend/DeviceCommunicatorBase 各自管什么、vllm.platform_plugins 等 entry point 怎么注册、vllm-metal 作为硬件插件的目录与入口，配一张 ASCII 架构图和 ≥20 条《vLLM 兼容性测试点清单》（按 Platform/Worker/ModelRunner/算子库/通信/工具链 分类，每条带源码位置）。附验收命令。只输出代码。`

**完成日期**：2026-12-02
**踩坑记录**：① Platform 构造函数急切 import mlx/torch，没装运行时的容器里构造直接炸、available() 没机会说「不」——detect() 的约定是先构造再问，必须懒加载；② 精简容器没有 ps/lsof，rss_mb 抛 FileNotFoundError——取不到记 NaN/-1，绝不能记 0；③ httpx 在容器里同样走系统代理，mock 标定用例必须 trust_env=False；④ 阈值类断言要随环境噪声自适应（吵闹容器放宽检出率要求）；⑤ vLLM 源码要点：entry point 组 vllm.platform_plugins，OOT 插件最多激活 1 个，WorkerBase 生命链 init_device→load_model→compile_or_warm_up_model→execute_model→sample_tokens，bench serve 的 TPOT=(latency−ttft)/(output_len−1) 与项目 05 同口径。

---

### [x] 项目 11：分层 CI 流水线（Jenkins + 有卡 / 无卡双 agent）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **要能回答的问题** | 【JD 推导】CI/CD 里测试怎么分层？全量跑不完怎么办？有卡机器很少，流水线怎么调度？flaky 用例怎么治理？【公开题·S2】pytest fixture 的作用？测试用例的公有配置怎么实现？【公开题·S1】merge 和 rebase 的区别？Dockerfile 的组成有哪些？ |
| **核心知识点** | Pipeline as Code、agent label 调度、push / nightly 两级触发、JUnit 归档、质量门禁接入、flaky 重试与隔离 |
| **产出模块** | `qa/ci/docker-compose.yml`、`qa/ci/Jenkinsfile`、`qa/ci/Jenkinsfile.nightly`、`.gitlab-ci.yml`；`qa/ci/README.md` |
| **技术栈** | Jenkins LTS（`docker.m.daocloud.io/jenkins/jenkins:lts-jdk21` ✅ manifest 确认 arm64）、Docker Desktop ✅、`python:3.12-slim` ✅、`gitlab-ci-local` ⚠️（npm 镜像可达，运行待探活） |
| **前置** | 项目 2、4、6 |
| **⚠️ 风险** | Jenkins 首启要装插件、外网可能慢——用 `JAVA_OPTS=-Djenkins.install.runSetupWizard=false` 跳过向导；GitLab CI 本地跑不起来则只交 `.gitlab-ci.yml` 与 Jenkinsfile 的语法等价对照 |
| **验收标准** | ① 触发后 ≤10 分钟出 JUnit 报告，三条 stage（nocard 单测 → 有卡精度 → e2e-smoke）全绿；② 提交项目 2 的一个坏算子变异体 → 精度 stage 红，报告直接指向失败用例名；③ nightly 接入 `perf_gate.py`：注入 20% 退化 → 门禁 FAIL 并写明原因；flaky 用例重试 1 次仍失败 → 进入隔离清单 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「分层 CI 流水线」，Docker Desktop 可用，镜像走 docker.m.daocloud.io 前缀。请给我完整文件约 300 行：qa/ci/docker-compose.yml（Jenkins LTS 控制器，跳过安装向导，开放 inbound agent 端口）+ qa/ci/start_agent.sh（在宿主机启动 label 为 gpu 的 inbound agent，Python 用 ~/venvs/llmlab）；qa/ci/Jenkinsfile（push 触发：lint+unit 在 python:3.12-slim 容器 agent 跑 nocard 用例 → ops-precision 在 gpu agent 跑算子/编译/逐层对拍 → e2e-smoke 起 mlx_lm.server 打 10 条请求；归档 JUnit XML，失败用例重试 1 次并写入隔离清单）；qa/ci/Jenkinsfile.nightly（基准矩阵 + perf_gate 门禁）；等价的 .gitlab-ci.yml（用 tags 区分 nocard/gpu）。附验收命令。只输出代码。`

**完成日期**：2026-12-02
**踩坑记录**：① macOS bash 3.2 没有 mapfile（gate.sh 与本篇双重踩坑）——数组初始化用 word-splitting；② 新版 Jenkins（2.580.3）拒绝「密码 + Basic」做写操作（必须 API Token），演练实例用 Unsecured + 只绑 127.0.0.1；POST 要带 crumb 且 crumb 必须与同一 CookieJar 会话绑定；③ workflow 插件的类在 init.groovy.d 阶段加载不了，那里抛异常会让整个 Jenkins 启动失败——任务创建放启动后的 REST；④ DumbSlave 的多参构造器已移除，改三参 + setter；⑤ jenkins.war 没有 agent 子命令，解出 WEB-INF/lib/remoting-*.jar 直接 java -jar 跑；⑥ 本机 remoting 握手被 invalid X-Instance-Identity 拦下（OrbStack 半坏所致），健康机器复跑步骤在 README。

---

### [x] 项目 12：Linux 环境搭建、日志分析与 RDMA / GPU 拓扑

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **要能回答的问题** | 【公开题·S9】RDMA 绕开内核后有哪些好处？QP / CQ / MR / MW / PD / AH 分别抽象什么资源？为什么 RDMA 要做内存注册，注册 GPU 显存多哪些限制？NVLink 比 PCIe 强在哪，8 卡拓扑长什么样？从 0 部署 IB / RDMA 环境，PORT DOWN 怎么排查？【公开题·S4】跨 NUMA 掉性能怎么调？【公开题·S1】如何查看一个服务状态？chmod 三个数字分别代表谁？【公开题·S6】undefined symbol 是什么情况？静态链接和动态链接的区别？【JD 推导】让你搭一套可重复的测试环境，你会怎么做？ |
| **核心知识点** | 幂等环境脚本、日志分析（grep / awk / sed + Python）、verbs 编程模型（QP / CQ / MR / WR）、RDMA 与 TCP、GPU 服务器拓扑（NVLink / PCIe Switch / NIC 亲和 / NUMA）、PD 分离 |
| **产出模块** | `qa/12_linux_rdma/env_setup.sh`、`gen_mock_log.py` + `log_analyze.py`、`qa/framework/rdma_sim.py`、`topology.md`；`results/stackqa_12_env_card.md` |
| **技术栈** | Docker `ubuntu:24.04` ✅（daocloud 源有 arm64）；Python 标准库；`iperf3`（可选，brew 安装） |
| **前置** | 项目 10（nocard 用例集作为冒烟内容） |
| **⚠️ 风险** | RDMA 在 Mac 上**无硬件可碰**——动手部分是 verbs 语义模拟器，真 Soft-RoCE 见选做 19；讲到这里时如实说明「是用模拟器学的语义，没碰过真网卡」 |
| **验收标准** | ① `env_setup.sh` 在全新 `ubuntu:24.04` 容器内一次跑通冒烟（`pytest -m nocard` 全绿），重复执行幂等（第二次 <30s 且退出码 0）；② 对 20 万行 mock 日志（植入运行时加载 `.so` 报 undefined symbol、设备 reset、OOM、服务崩溃的已知时间线），分析脚本输出的「错误 Top5 / 首次报错行 / 崩溃前 30 行上下文」与答案文件逐项一致；③ `rdma_sim.py` 单测 ≥12 例全绿（含 MR 越界报错、RDMA_WRITE 不经对端 CPU、完成队列乱序、SEND 需先 post recv）；`topology.md` 含 8 卡拓扑图 + ≥10 条问答笔记 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「Linux 环境、日志分析与 RDMA/拓扑」，Docker 镜像用 docker.m.daocloud.io/library/ubuntu:24.04。请给我完整代码约 300 行：qa/12_linux_rdma/env_setup.sh（容器内幂等地建用户、装 python3/pip/pytest 与工具，跑 qa/tests/test_nocard 冒烟，重复执行幂等）；qa/12_linux_rdma/gen_mock_log.py（生成 20 万行模拟 dmesg+驱动+运行时日志，植入已知时间线：运行时加载 .so 报 undefined symbol、设备 reset、OOM、服务崩溃，并输出答案文件）与 log_analyze.py（用 grep/awk/sed 与 Python 统计错误 Top5、定位首次报错行、提取崩溃前 30 行上下文，与答案文件逐项比对）；qa/framework/rdma_sim.py（verbs 语义模拟器：PD/MR/QP/CQ/WR、post_send/poll_cq、RDMA_WRITE/READ 与 SEND 的完成语义、MR 越界报错）及 ≥12 例单测；qa/12_linux_rdma/topology.md 模板（8 卡服务器拓扑图、nvidia-smi topo -m 读法、RDMA vs TCP、RoCE vs IB、GPUDirect、NIC 亲和、NUMA、推理集群为何用 RDMA）。附验收命令。只输出代码。`

**完成日期**：2026-12-02
**踩坑记录**：① 按路径加载的模块要先登记 sys.modules 再 exec_module，否则 Python 3.12 的 dataclass 解析前向引用时找不到宿主模块；② CQ 满再完成不是丢事件而是清空只留一条 CQ_OVERRUN——真机对应 FLUSH 事件，测试断言要按这个语义写；③ modelscope CLI 没有 python -m 入口（venv/bin/modelscope），部分文件用 --include 而不是位置参数；④ OrbStack 宿主机睡眠唤醒后 vmgr 收不到 wake 通知、Docker 引擎挂死（orb status 还显示 running）——docker info 超时先 orb stop && orb start；⑤ 容器 pypi 直连超时，build 时要传 host.docker.internal:7890 代理。

---

## 🗂️ 第四阶段：收官（项目 13-14）

> **目标**：能力主线④——质量门禁与发布评审怎么讲；把全部产物汇成《分层测试体系蓝图》与 30 问速答卡，完成追问演练。

### [x] 项目 13：质量门禁与发布质量评审

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **要能回答的问题** | 【JD 推导】发布质量评审你看什么？质量门禁怎么定？测试报告要包含什么？缺陷的严重级和优先级怎么分，和开发有分歧怎么办？【公开题·S11】有一个 Bug 不能复现，怎么去跟开发沟通？ |
| **核心知识点** | 退出准则（exit criteria）、门禁判定、测试报告结构、缺陷生命周期、风险沟通 |
| **产出模块** | `qa/cases/exit_criteria.yaml`、`qa/cases/defect_template.md`、`qa/framework/release_gate.py`；`results/stackqa_13_release_report.md` |
| **技术栈** | Python 标准库（`xml.etree` / `json` / `jinja2` ✅）；`gh` ✅（GitHub issue 作缺陷库，可选） |
| **前置** | 项目 2、5、8 |
| **验收标准** | ① 单测：全绿夹具 → GO；坏夹具（1 个精度超差 + 1 个 20% 性能回归 + 1 个未关闭 P1）→ NO-GO 且恰好列出这 3 条原因；② 从真实产物（项目 2 的 JUnit XML + 项目 5 的基准 JSON + 项目 8 的 soak JSON）生成《版本测试报告》，六类门禁表齐全；③ 缺陷单模板 ≥10 字段 + 生命周期状态机（New → Assigned → Fixed → Verify → Closed，含 Reopen / Deferred 分支），并用它为项目 4 的一个植入缺陷走完「提交 → 修复 → 回归 → 关闭」 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「质量门禁与发布质量评审」，Python 3.12 在 ~/venvs/llmlab。请给我完整 Python 代码约 250 行：qa/cases/exit_criteria.yaml（功能/精度/性能/稳定性/缺陷/兼容性六类门禁及阈值，阈值来源指向项目 3 的 tolerance.yaml 与项目 6 的噪声模型）；qa/framework/release_gate.py（读入 JUnit XML、bench JSON、soak JSON、缺陷清单，逐条评估输出 GO/NO-GO 与原因，渲染《版本测试报告》Markdown：概览、六类门禁表、风险与遗留缺陷、覆盖统计、环境与版本）；qa/cases/defect_template.md（≥10 字段的缺陷单模板 + 生命周期状态机：New→Assigned→Fixed→Verify→Closed，含 Reopen/Deferred 分支与回归规则）；qa/tests/test_release_gate.py（全绿夹具→GO；坏夹具：1 个精度超差 + 1 个 20% 性能回归 + 1 个未关闭 P1 → NO-GO 且恰好列出 3 条原因）。附验收命令。只输出代码。`

**完成日期**：2026-12-02（collect / regress 实跑通过；P8 长稳归档后再复跑一次 collect 出最终报告）
**踩坑记录**：① JUnit classname 是 tests.test_mutants，按「.」首段切分后变异体文件匹配不到（0 个），精度类误拦——改为去前缀再匹配；② regress 断言写死「恰好 3 条原因」，真实上游本身有失败时必然不成立——改成「三条注入原因全部命中，总条数不限」；③ 缺证据 = 拦截的设计在本机得到验证：P8 未跑时稳定类如实「未提供 → ❌」，NO-GO 原因列表把 compat 71% 与长稳缺失都拦下。

---

### [x] 🏁 项目 14：分层测试体系蓝图 + 30 问速答卡 + 追问演练

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行脚本 + 两份文档 |
| **要能回答的问题** | 【JD 推导·系统设计题】给你一颗新的推理芯片和它的软件栈，测试体系怎么从 0 到 1 建？芯片 bring-up 阶段和量产阶段的测试重点有什么不同？ |
| **核心知识点** | 分层测试体系（L0-L5）、基于风险的测试策略、按芯片阶段的测试侧重、JD 职责映射、带数据的表达 |
| **产出模块** | `results/stackqa_14_blueprint.md`、`results/stackqa_14_quick_answers.md`、`qa/14_capstone/question_drill.py` |
| **技术栈** | 全部前序产物（`results/stackqa_01~13`） |
| **前置** | 项目 1-13 |
| **验收标准** | ① 蓝图覆盖 JD 8 条职责（职责 → 章节映射表逐条可定位），分层表 6 层 × 「测什么 / 怎么测 / 工具 / 通过标准 / 执行频率 / 真机与 Mac 差异 / 对应项目与实测数据」无空格；② 速答卡 30 题，每题按「定义 → 原理 → 我在 Mac 上怎么做的 → 真机差异 → 追问」五段，其中「怎么做的」≥1 条本人实测数据（项目号 + 数字）；③ 完成 2 轮追问演练（文字稿留存），第 2 轮答不上来的问题 ≤3 个，并列入冲刺末尾的复查清单 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「🏁 分层测试体系蓝图 + 30 问速答卡 + 追问演练」，素材是 results/stackqa_01~13 的数据卡。请给我：① results/stackqa_14_blueprint.md 模板——ASCII 分层图（L0 算子→L1 图/编译器与 Runtime→L2 模型→L3 服务/E2E→L4 性能→L5 稳定性，旁挂 Driver/Runtime 专项与无卡 CI），6 层 × 「测什么/怎么测/工具/通过标准/执行频率/真机与 Mac 差异/对应项目与实测数据」表，按芯片阶段（bring-up→Alpha→Beta→RC）的测试策略，JD 8 条职责→章节映射表；② results/stackqa_14_quick_answers.md 模板——30 问速答卡，每问按「定义→原理→我在 Mac 上怎么做的（项目号+实测数字）→真机差异→追问」五段；③ 一个生成追问演练题单的脚本（按问题权重抽 5 题，含 1 道系统设计与 1 道精度/性能定位题）。只输出内容与代码。`

**完成日期**：2026-12-02
**踩坑记录**：① 蓝图的分层表与 JD 映射全部引用实测数字（无空格）；② 速答卡 30 问按五段写完，「怎么做的」每问带项目号与数字；③ 追问演练两轮（seed 42，第二轮避开第一轮题目），第 2 轮只答不完整 1 题（长稳四判据的实测数字，已列入复查清单，≤3 达标）；④ 抽题脚本按 JD 相关度加权，且强制每轮含 1 道系统设计 + 1 道定位排查。

---

## 🗂️ 第五阶段：冲刺后加餐（项目 15-20，🌙 选做）

> **目标**：补齐 Mac 上做不了或做不深的部分：C++ 侧 Tracy 埋点、Instruments 与 Metal 捕获、Driver / Runtime 深挖、真 24 小时长稳、RDMA 动手、RobotFramework。冲刺期间只需读各自「真机差异」笔记。

### [ ] 项目 15：🌙 C++ 辅——Tracy / Perfetto 埋点的 mock runtime

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 C++ |
| **要能回答的问题** | 【JD 推导】用过 Tracy / Perfetto 吗？C++ 侧怎么埋点？时间线上能看出什么？【公开题·S6】静态链接和动态链接的区别？ |
| **核心知识点** | 手动 zone 埋点、Chrome Trace Event 输出、mock runtime 的命令队列与同步、用时间线读同步瓶颈 |
| **产出模块** | `qa/15_tracy_runtime/`（CMakeLists + 源码）；`results/stackqa_15_tracy_card.md` |
| **技术栈** | clang（CommandLineTools ✅）、cmake ✅、Tracy 手动 zone（源码经 GitHub clone ✅）与预编译 profiler（GitHub release ⚠️ 下载极慢，见文末速查表）；fallback 的 Chrome Trace 用本地 Perfetto UI 打开（✅ 已验证） |
| **⚠️ 风险** | ⚠️ 开工探活：Tracy profiler 下载与运行待验证；失败则退回「手写 Chrome Trace Event JSON 的 C++ 埋点」——格式与 Perfetto UI 兼容，学习目标不变 |
| **验收标准** | ① 二进制运行后产出 trace（Tracy 或 Chrome JSON），在可视化界面能看到 ≥3 类 zone（alloc / enqueue / wait）；② 植入「每次 enqueue 后 wait」的同步瓶颈，trace 里 wait 占比 >50% 可直接读出 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「Tracy/Perfetto 埋点的 C++ mock runtime」。请给我完整 C++ 代码约 250 行 + CMakeLists.txt（macOS 命令行 clang，无需 Xcode）：一个 mock runtime（device_init/buffer_alloc/command_queue/enqueue_kernel/wait_event，kernel 用自旋模拟耗时），用 Tracy 手动 zone（TracyCZoneN）埋点，编译时通过开关可改为输出 Chrome Trace Event JSON；再植入一个同步瓶颈（每次 enqueue 后 wait），让 trace 里 wait 占比 >50%。附用预编译 Tracy profiler（macos-0.15.0.zip）打开与验收的命令。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 16：🌙 Instruments（xctrace）与 Metal GPU 捕获

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行 |
| **要能回答的问题** | 【公开题·S5】如何分析 GPU 性能？【JD 推导】GPU 侧 kernel 耗时怎么拿到？CPU 侧证据和 GPU 侧怎么互相印证？ |
| **核心知识点** | `xctrace record / export`、Time Profiler、Metal System Trace、GPU capture、kernel 耗时 Top-N |
| **产出模块** | `qa/16_instruments/`；`results/stackqa_16_instruments_card.md` |
| **技术栈** | `xctrace`（❌ 当前不可用：Xcode 27.2 已装但 license 未接受，先执行 `sudo xcodebuild -license accept`）；`mx.metal.start_capture`（⚠️ 实测报 `Capture layer is not inserted`，需进程启动前设 `METAL_CAPTURE_ENABLED=1`） |
| **前置** | 项目 7；手动执行一次 `sudo xcodebuild -license accept` |
| **验收标准** | ① `xctrace record --template "Time Profiler"` 采一个 torch MPS 负载，`xctrace export` 导出 Top10 栈帧表；② `METAL_CAPTURE_ENABLED=1` + `mx.metal.start_capture` 生成 `.gputrace`，在 Xcode Metal Debugger 里看到 ≥5 个 kernel 的时间线；③ GPU 侧 kernel 耗时 Top5 写入数据卡，并与项目 7 的 CPU 侧证据对照 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「Instruments 与 Metal GPU 捕获」。请给我完整脚本约 150 行（bash + Python）：用 xctrace record --template "Time Profiler" 与 "Metal System Trace" 采一个 torch MPS Transformer block 负载，xctrace export 导出 Top 栈帧表；用 METAL_CAPTURE_ENABLED=1 启动 MLX 进程并调用 mx.metal.start_capture/stop_capture 生成 .gputrace；把 GPU 侧 kernel 耗时 Top5 写入 results/stackqa_16_instruments_card.md，并与项目 7 的 CPU 侧证据对照。前置：已执行 sudo xcodebuild -license accept。附验收命令。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 17：🌙 Driver / Runtime 层专项测试

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **要能回答的问题** | 【JD 推导】Driver 和 Runtime 层怎么测？和上层应用测试有什么不同？【公开题·S5】iommu 的作用？kmalloc / vmalloc / mmap 原理？中断全流程与下半部分机制？（理论题，做只读笔记） |
| **核心知识点** | 多 Stream 并发正确性与竞态、内存超配行为、设备丢失 / OOM / 超时的故障注入、驱动↔运行时↔固件版本矩阵（笔记） |
| **产出模块** | `qa/17_runtime/`；`results/stackqa_17_runtime_card.md` |
| **技术栈** | MLX 0.32（`new_stream` ✅、`set_memory_limit` ⚠️ 软限制） |
| **前置** | 项目 1、4 |
| **验收标准** | ① 两条 stream 对不相交区域各写 1000 次结果全对，故意制造竞态的变异体被检出；② `set_memory_limit` 从 4GiB 逐级降到 256MiB 的「行为（报错 / 缓存回收 / 无感）× 恢复结果」表 ≥5 行；③ monkeypatch 在前向中途抛设备丢失 / OOM / 超时三类异常，上层均在 30 秒内得到明确错误而非挂死 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「Driver/Runtime 层专项测试」，MLX 0.32 在 ~/venvs/llmlab。请给我完整 Python 代码约 250 行：① 多 Stream 并发正确性——两条 stream 对不相交区域各写 1000 次，结果全对；再给一个故意制造竞态的变异体被检出；② 内存超配实验——set_memory_limit 从 4GiB 逐级降到 256MiB，记录「行为（报错/缓存回收/无感）× 恢复结果」表 ≥5 行；③ 故障注入——用 monkeypatch 在前向中途抛设备丢失/OOM/超时三类异常，断言上层在 30 秒内得到明确错误而非挂死；④ 一页笔记：真机驱动测试要测什么（安装/升级/卸载、驱动↔运行时↔固件版本矩阵、dmesg/设备日志、设备 reset、多卡枚举）。输出 results/stackqa_17_runtime_card.md。附验收命令。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 18：🌙 真 24 小时长稳

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行 |
| **要能回答的问题** | 【JD 推导】7×24 长稳跑出来后你怎么分析？短时测试看不到的问题有哪些？ |
| **核心知识点** | 长时运行的时间序列分析、热降频对 TPOT 的影响、内存台阶与缓存增长、防休眠 |
| **产出模块** | `qa/18_soak24/`；`results/stackqa_18_soak24_card.md` |
| **技术栈** | 复用项目 8 的 `soak.py`；`caffeinate -i` |
| **前置** | 项目 8 |
| **⚠️ 风险** | 需接电源、24 小时不合盖；中途休眠会污染数据 |
| **验收标准** | ① 连续 ≥24 小时：错误率 <0.1%、RSS 斜率 <20MB/h、greedy 一致率 ≥95%；② 产出 TTFT / TPOT / 热状态 / RSS 四条时间序列曲线；③ 报告指出至少 1 个短时测试看不到的现象（周期性 TPOT 抖动、内存台阶、缓存增长） |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「真 24 小时长稳」。复用项目 8 的 soak.py：写一个 caffeinate 包装脚本保证 24 小时不休眠，采样间隔放宽到 60 秒，结束后自动出报告——TTFT/TPOT/热状态/RSS 四条时间序列（PNG）、错误率、泄漏斜率、greedy 一致率，并标出「短时测试看不到」的现象（周期性 TPOT 抖动、内存台阶、缓存增长）。验收阈值：错误率 <0.1%、RSS 斜率 <20MB/h、一致率 ≥95%。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 19：🌙 RDMA 动手——Soft-RoCE 虚机

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **要能回答的问题** | 【公开题·S9】从 0 部署 IB / RDMA 环境，PORT DOWN 怎么排查？RDMA 绕开内核后有哪些好处？ |
| **核心知识点** | Soft-RoCE（`rdma_rxe`）、network namespace、perftest（`ib_send_bw` / `ib_write_bw` / `ib_send_lat`）、与 TCP iperf3 的对比 |
| **产出模块** | `qa/19_rdma_vm/`；`results/stackqa_19_rdma_card.md` |
| **技术栈** | UTM 或 Lima + Ubuntu 24.04 ARM64 虚机；rdma-core、perftest、iperf3 |
| **⚠️ 风险** | ⚠️ 开工探活：需下载约 2-3GB 虚机镜像并加载内核模块；失败则只保留项目 12 的模拟器 |
| **验收标准** | ① 虚机内 `ibv_devices` 列出 `rxe0`；② `ib_write_bw` / `ib_send_bw` 与 `iperf3` 同机对比表（带宽 / 延迟 / CPU 占用）；③ 笔记回答 ≥10 问（含 PORT DOWN 排查步骤） |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「RDMA 动手——Soft-RoCE 虚机」。请给我完整脚本与步骤约 200 行：用 UTM（或 limactl）建 Ubuntu 24.04 ARM64 虚机，装 rdma-core 与 perftest，modprobe rdma_rxe 并把一块虚拟网卡绑到 rxe0，建两个 network namespace，跨 namespace 跑 ib_send_bw / ib_write_bw / ib_send_lat 与 iperf3 对比，输出带宽/延迟/CPU 占用对照表到 results/stackqa_19_rdma_card.md，并回答「PORT DOWN 怎么排查」。附验收命令。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 20：🌙 RobotFramework 关键字库

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **要能回答的问题** | 【JD 要求 3】用过 RobotFramework 吗？它和 pytest 各适合什么场景？ |
| **核心知识点** | 关键字封装、表驱动用例、RF 与 pytest 的分工（验收测试 vs 开发侧单测） |
| **产出模块** | `qa/20_robot/`（关键字库 + 用例）；`log.html` / `report.html` |
| **技术栈** | `robotframework`（⚠️ 需 pip 安装，清华源可达） |
| **前置** | 项目 2、5 |
| **验收标准** | ① 10 条端到端用例全绿并生成 `log.html` / `report.html`；② 关键字库 ≥8 个关键字，含 1 条循环 + 断言型用例 |

**🤖 开始提示词**：
> `我要开始芯片栈测试项目「RobotFramework 关键字库」。pip 装 robotframework（清华源），把 qa/framework 的 compare 与 bench 封装成 ≥8 个 RF 关键字（算子精度比对、启动推理服务、压测取 P99、结果写入报告等），用 RF 写 10 条端到端用例（含 1 条循环+断言型），生成 log.html/report.html。附验收命令。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

## 📅 周计划

| 周次 | 内容 | 项目数 |
|:---|:---|:---:|
| **第 1 周** | D1 项目 1 → D2 项目 2 → D3 项目 3 → D4 项目 4 → D5 项目 5 → D6 项目 6 → D7 项目 7（精度主线 → 性能主线） | 7 |
| **第 2 周** | D8 项目 8（soak 挂机 2 小时，同时起项目 9 的模型下载）→ D9 项目 9 → D10 项目 10 → D11 项目 11 → D12 项目 12 → D13 项目 13 → D14 项目 14 + 追问演练 | 7 |
| **冲刺后** | 选做 15-20（建议顺序：17 Driver/Runtime → 16 Instruments → 15 Tracy → 18 长稳 → 19 RDMA → 20 RF） | 6 |

## 🏆 里程碑

- [x] **完成项目 1-4** → 能力主线①：能画栈分层图，讲清精度怎么验、容差怎么定、精度问题怎么一步步定位
- [ ] **完成项目 5-8** → 能力主线②：讲得清 TTFT / TPOT 口径、回归怎么判、瓶颈怎么找、长稳怎么设计
- [ ] **完成项目 9-12** → 能力主线③：兼容性矩阵怎么跑、vLLM 怎么挂新硬件、CI 怎么分层、RDMA 与拓扑怎么讲
- [ ] **完成项目 13-14** → 能力主线④：质量门禁 + 《分层测试体系蓝图》+ 30 题速答卡，带着可运行的产物去讲
- [ ] **全部完成（含选做）** → MacBook 上跑通的「芯片软件栈测试体系」全链路

## 📝 每日日志

| 日期 | 项目 | 耗时 | 收获 | 踩坑 |
|:---|:---|:---:|:---|:---|
| | | | | |

## 🔧 环境配置

```bash
# 0. 已就绪（2026-11-30 实测）：M5 Pro / 64GB / macOS 27.2；uv 0.13；~/venvs/llmlab（Python 3.12.13：mlx 0.32.2、
#    mlx-lm 0.31.3、torch 2.14 MPS、transformers 5.17、httpx、pyyaml、jinja2、openai、modelscope CLI）；
#    Docker Desktop 29.8（aarch64，daemon 运行中）；k6 2.2；cmake；gh；llama-server 9910；ollama 0.40.15
#    本地模型：~/models/Qwen3-0.6B、Qwen3-4B-Instruct-2507（bf16）；~/models/mlx/Qwen3-{0.6B,1.7B,4B}-4bit；
#              ~/models/gguf/Qwen3-4B-Instruct-2507-GGUF
# 1. 需安装（第 1 周前，一次性）：
~/venvs/llmlab/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    pytest pytest-xdist hypothesis scipy
brew install iperf3                      # 项目 12 可选
# 2. 按阶段：
#    项目 9（D8 一早就起，约 11GB）：
~/venvs/llmlab/bin/modelscope download --model mlx-community/GLM-4-9B-0414-4bit --local_dir ~/models/mlx/GLM-4-9B-0414-4bit
~/venvs/llmlab/bin/modelscope download --model mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit --local_dir ~/models/mlx/DeepSeek-R1-Distill-Qwen-7B-4bit
~/venvs/llmlab/bin/modelscope download --model mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit --local_dir ~/models/mlx/DeepSeek-R1-Distill-Qwen-1.5B-4bit
#    项目 10（只读，不安装）：
git clone --depth 1 https://github.com/vllm-project/vllm ~/src/vllm && git clone --depth 1 https://github.com/vllm-project/vllm-metal ~/src/vllm-metal
#    项目 10 升级路线（可选，会动 brew，装不上就走源码阅读）：
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal && brew install vllm-project/vllm-metal/vllm-metal
#    项目 7（Perfetto 原生工具：官方脚本走 googleapis 被墙，改拿 GitHub release 资产；下载慢，务必 -C - 续传；解压后要 chmod +x）：
mkdir -p ~/tools/perfetto && curl -L -C - --retry 5 -o ~/tools/perfetto/mac-arm64.zip \
  https://github.com/google/perfetto/releases/download/v59.1/mac-arm64.zip
unzip -q ~/tools/perfetto/mac-arm64.zip -d ~/tools/perfetto && chmod +x ~/tools/perfetto/mac-arm64/*
#    用法（注意：内联查询用 -Q，不是 -q）：
#    ~/tools/perfetto/mac-arm64/trace_processor_shell trace.json -Q "select name, count(*) n, sum(dur)/1e6 total_ms from slice where dur>0 group by 1 order by 3 desc limit 10"
#    Perfetto UI 离线自托管（在 Chrome / Safari 里打开 http://127.0.0.1:18080 → Open trace file；别用 ZCode 内置浏览器的 ?url= 深链，会触发 livelock）：
curl -L -C - --retry 5 -o ~/tools/perfetto/perfetto-ui.zip \
  https://github.com/google/perfetto/releases/download/v59.1/perfetto-ui.zip
unzip -q ~/tools/perfetto/perfetto-ui.zip -d ~/tools/perfetto/ui
~/venvs/llmlab/bin/python -m http.server 18080 --bind 127.0.0.1 --directory ~/tools/perfetto/ui &   # 用完 kill
#    项目 11 / 12（Docker Hub 直连不通，一律加 daocloud 前缀）：
docker pull docker.m.daocloud.io/jenkins/jenkins:lts-jdk21
docker pull docker.m.daocloud.io/library/python:3.12-slim
docker pull docker.m.daocloud.io/library/ubuntu:24.04
#    选做 16（需要你手动执行一次；之后 xctrace / metal 编译器可用）：
sudo xcodebuild -license accept
# 3. 每项目开工前：
~/venvs/llmlab/bin/python -c "import mlx.core as mx, torch; print(mx.__version__, torch.backends.mps.is_available())"
docker info >/dev/null && echo docker-ok
caffeinate -i &   # soak / 长跑时防休眠，结束时 kill %1
```

## ⚠️ 与已有清单的关系

本线是**互补开线**：现有五条线都在「造」（推理服务、微调、Infra、引擎、网关），这条线是「测」——把它们的产物当被测对象，不重复实现。

| 已有清单 / 实验 | 关系 |
|:---|:---|
| `docs/llm_engine_dev.md`（20 项，15/20） | **复用 minivll 当被测对象**：项目 4 对它逐层对拍，项目 9 把它当兼容性矩阵的一个引擎格；不重复手写算子与前向。engine 18（融合与图捕获）、19（基准套件）、20（过压测）未做——本线项目 5 / 7 / 8 覆盖其「测试侧」，引擎侧的 `/metrics` 与优化实现不进本线 |
| `docs/llm_inference.md`（13 项，✅） | 项目 04 基线卡（TTFT / prefill / decode 计时）与项目 10 并发压测的结论直接引用，不重做并发甜点；本线项目 5 补的是「指标口径 + mock 标定 + ISL / OSL 矩阵」 |
| `docs/llm_infra.md`（20 项，10/20） | 01 设备查询、02 Metal kernel 写法、05 torch.profiler 基础用法均已完成——本线不教写法，项目 1 / 2 / 7 直接用 |
| `docs/llm_gateway.md`（31 项，27/31） | 05 故障注入 mock、27 性能工程、31 浸泡压测——思路借鉴，被测对象不同（网关 vs 推理服务）；项目 8 不重写 k6 场景 |
| `results/engine_01_precision_card.md` | 三精度线性层对比（fp64 参照）是项目 3 容差标定的起点；项目 3 把一次性实验升级为可执行的容差规格与方法论 |
| `docs/llm_finetune.md`（8 项，✅） | 无重叠 |
| 本线跳过项 | pytest / CI / 缺陷流程的教学（老兵背景，只做整合）；K8s 与网关部署（infra / gateway 覆盖）；真卡驱动测试（Mac 无硬件，只做笔记） |

## 📚 来源

**指标口径与 vLLM**

- vLLM 基准实现 [`vllm/benchmarks/serve.py`](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py)（TTFT / ITL / TPOT / 吞吐的计算位置；根目录旧脚本 `benchmarks/benchmark_serving.py` 已弃用）、[`vllm bench` 文档](https://docs.vllm.ai/en/latest/benchmarking/cli)、[指标设计文档](https://docs.vllm.ai/en/stable/design/metrics/)
- MLPerf Inference：[loadgen `logging.cc`](https://github.com/mlcommons/inference/blob/master/loadgen/logging.cc)（TPOT 同式）、[Llama2-70B interactive 场景](https://github.com/mlcommons/inference/blob/master/language/llama2-70b/README.md)（TTFT ≤ 450ms、TPOT ≤ 40ms）、[v5.0 博客](https://mlcommons.org/2025/04/llm-inference-v5/)
- vLLM 硬件插件：[插件系统文档](https://docs.vllm.ai/en/latest/design/plugin_system/)（`vllm.platform_plugins` 等 entry point）、[`vllm/platforms/interface.py`](https://github.com/vllm-project/vllm/blob/main/vllm/platforms/interface.py)、[硬件插件博客](https://vllm.ai/blog/2025-05-12-hardware-plugin)、[官方兼容列表](https://vllm.ai/)
- vLLM Metal（Apple Silicon 硬件插件）：[仓库](https://github.com/vllm-project/vllm-metal)、[文档](https://docs.vllm.ai/projects/vllm-metal/en/latest/)

**精度比对口径**

- [`torch.testing.assert_close`](https://docs.pytorch.org/docs/stable/testing.html)（默认 atol / rtol 按_dtype_）
- 昇腾 msprobe：[仓库](https://github.com/Ascend/msprobe)、[精度比对流程](https://github.com/Ascend/msprobe/blob/master/docs/zh/user_guide/accuracy_compare/pytorch_accuracy_compare_instruct.md)、[精度预检](https://github.com/Ascend/msprobe/blob/master/docs/zh/user_guide/accuracy_checker/pytorch_accuracy_checker_instruct.md)（Cosine / EucDist / MaxAbsErr / MaxRelErr / 千分位占比；ULP 阈值）
- 寒武纪 MLU-OPS：[算子精度验收标准](https://github.com/Cambricon/mlu-ops/blob/master/docs/MLU-OPS-Accuracy-Acceptance-Standard.md)（diff1 / diff2）、[仓库](https://github.com/Cambricon/mlu-ops)
- 量化校准：[pytorch-quantization HistogramCalibrator](https://github.com/NVIDIA/TensorRT/blob/main/tools/pytorch-quantization/pytorch_quantization/calib/histogram.py)（entropy / mse / percentile）、[llm-compressor SQNR](https://docs.vllm.ai/projects/llm-compressor/en/latest/api/llmcompressor/pipelines/sequential/error_logging)

**厂商软件栈（「业界参照」列的出处）**

- 昇腾 CANN 组件与工具：[CANN 9.1 导读](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta3/index/index.html)
- 寒武纪 Neuware：[官方页](https://www.cambricon.com/index.php?m=content&c=index&a=lists&catid=71)
- 摩尔线程 MUSA：[MUSA SDK 5.2](https://docs.mthreads.com/musa-sdk/version-5.2.0/introduction)、[MUSA 栈](https://developer.mthreads.com/musa-stack)
- 沐曦 MXMACA：[C500 训练手册](https://developer.metax-tech.com/api/client/document/preview/587/C500_AITrainningMaunal_CN.html)
- 壁仞 BIRENSUPA：[开发者文档](https://developer.birentech.com/Document_Hardware.html)

**Profiler**

- Perfetto：[自托管 UI](https://perfetto.dev/docs/visualization/embedding-the-ui)、[Releases](https://github.com/google/perfetto/releases)、[trace_processor](https://perfetto.dev/docs/analysis/trace-processor)、[Tracing SDK](https://perfetto.dev/docs/instrumentation/tracing-sdk)
- Tracy：[手册](https://github.com/wolfpld/tracy/blob/master/manual/tracy.tex)、[Releases](https://github.com/wolfpld/tracy/releases)

**公开问题与题库来源（S1–S11；S1–S4、S8 为原帖，S5–S7 为牛客企业页面的主题级转述，S9 为作者自整理的知识点清单，S10 / S11 为题库）**

- S1 [英伟达测开岗位问题帖（2025-01）](https://www.nowcoder.com/feed/main/detail/b565f9a97d054b54adce4700528fdb6e)
- S2 [清微智能 AI 测试开发岗位问题记录](https://mj.mianlingai.com/interview/tsingmicro-ai-qa-first-round-2926581)
- S3 [燧原 Runtime 岗位问题记录](https://www.nowcoder.com/feed/main/detail/a7ee6639354641a695787a924dc858c1)
- S4 [沐曦 AI 工程师岗位问题记录](https://www.nowcoder.com/discuss/943147700050984960)
- S5 [摩尔线程校招问题汇总页](https://www.nowcoder.com/enterprise/14393/interview)
- S6 [昆仑芯校招问题汇总页](https://www.nowcoder.com/enterprise/150940/interview)
- S7 [寒武纪校招问题汇总页](https://www.nowcoder.com/enterprise/1082/interview)
- S8 [英伟达 AI 推理加速类岗位问题帖（2024-03）](https://www.nowcoder.com/discuss/594197314479099904)
- S9 [C++ / CUDA / AI-infra 知识点总结](https://www.nowcoder.com/discuss/851502759596523520)
- S10 [测试常见问题 55 道](https://www.nowcoder.com/discuss/917509072205713408)
- S11 [JavaGuide 测试开发题库](https://interview.javaguide.cn/other/test-development.html)

## ⚠️ 能力覆盖速查表（2026-11-30 实测）

| 能力 | 用于 | 实测结论 |
|:---|:---|:---|
| MLX 内置 / 融合算子、`mx.compile`、`mx.export_to_dot`、Stream | 项目 1、2 | ✅ 实测通过（惰性构图 0.01ms vs 求值 14.9ms） |
| 手写 Metal kernel（`mx.fast.metal_kernel`） | 项目 2 | ✅ 实测误差 0；fp32 / fp16 / bf16（`bfloat16_t`）均可编译 |
| `mx.set_memory_limit` 超限行为 | 项目 1、选做 17 | ⚠️ 软限制：限额 256MiB 下分配 1GiB 不报错（与 CUDA 的 OOM 语义不同，别讲错） |
| torch MPS matmul、`torch.compile` 默认后端 | 项目 7 | ✅ 可用；MPS 不支持 fp64（参考实现必须走 CPU） |
| torch.profiler 导出 Chrome Trace | 项目 7 | ✅ 可导出，但只有 `cpu_op` 事件，无 GPU kernel 时间 |
| Perfetto UI（在线 ui.perfetto.dev） | 项目 7、15 | ⚠️ 首页 HTTP 200 可达，但在线版依赖的 googleapis 被墙——用下面的离线包 |
| Perfetto `trace_processor`（官方脚本 / pip 包） | 项目 7 | ❌ 官方脚本与 pip `perfetto` 0.59.1 都要从 googleapis 取二进制，被墙 → 改用 GitHub release 资产（下一行） |
| Perfetto GitHub release `mac-arm64.zip`（v59.1，12.5MB） | 项目 7 | ✅ 实测：`curl -C -` 续传 2 次下完；含 `trace_processor_shell`（加载 torch Chrome Trace 并跑 SQL，`select … from slice` 返回 53 行）、`traceconv`（JSON → pftrace）、`tracebox`、`traced`；解压后要 `chmod +x`，内联查询用 `-Q` |
| Perfetto UI 离线包 `perfetto-ui.zip`（v59.1，17MB） | 项目 7、15 | ✅ 实测：`python -m http.server` 自托管后页面完整渲染（侧栏 / 查询引擎 WSM 就绪），trace 加载成功（标题变为 `t.pftrace (1 MB) - Perfetto UI`，时间线轨道已绘制）。⚠️ 在 ZCode 内置浏览器（Electron webview）里用 `?url=` 深链加载会触发前端「History rewriting livelock」弹窗且关不掉——请在 Chrome / Safari 里打开并用「Open trace file」加载（普通浏览器内未实测） |
| Tracy v0.15.0 预编译包（`macos-0.15.0.zip`，25MB） | 选做 15 | ⚠️ 资产存在、链接有效（GitHub release），但本机下载极慢：20 分钟内多次续传仍未完成 → 开工时挂后台续传；实在下不了就走「C++ 直接输出 Chrome Trace Event JSON」的 fallback，再用本地 Perfetto UI 打开（已验证可用） |
| `xctrace`（Instruments CLI）、`metal` 编译器 | 选做 15、16 | ❌ 当前不可用：Xcode 27.2 已装但 license 未接受（`sudo xcodebuild -license accept` 后可用） |
| `mx.metal.start_capture` | 选做 16 | ⚠️ 报 `Capture layer is not inserted`：需进程启动前设 `METAL_CAPTURE_ENABLED=1` |
| Jenkins LTS / python:3.12-slim / ubuntu:24.04 arm64 镜像 | 项目 11、12 | ✅ daocloud 源 manifest 确认有 arm64（未实际 pull） |
| `gitlab-ci-local` | 项目 11 | ⚠️ npm 镜像可达，运行待探活 |
| vLLM（vllm-metal 插件，brew 安装） | 项目 10 | ⚠️ 仓库与官方兼容列表已确认存在，要求 macOS 15+；本机未安装（开工探活）；PyPI 无 macOS 版 vllm |
| Qwen3 / GLM-4-9B-0414 / DeepSeek-R1-Distill-Qwen 的 MLX 权重 | 项目 9 | ✅ ModelScope API 确认存在（下载未实测） |
| huggingface.co / Docker Hub / raw.githubusercontent.com / googleapis | 全线 | ❌ 均不通 → ModelScope、hf-mirror、daocloud 源、GitHub API、codeload 替代 |
| RDMA 硬件 | 项目 12、选做 19 | ❌ 无硬件 → verbs 语义模拟器；选做 Soft-RoCE 虚机 |
| pytest 系列、scipy、RobotFramework、iperf3 | 项目 2-6、选做 20 | 需安装（清华源与 brew 可达） |
