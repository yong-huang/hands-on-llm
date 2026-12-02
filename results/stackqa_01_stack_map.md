# stackqa 01 · 替身芯片栈地形图（六层探查）

- 机器：Apple M5 Pro，64.00 GiB 统一内存，macOS 27.2（Darwin 27.2.0 arm64）
- 软件：Python 3.12.13，MLX 0.32.2，mlx-lm 0.31.3，torch 2.14.0（MPS），numpy 2.5.3
- 被测模型：`~/models/mlx/Qwen3-0.6B-4bit`（64 token，temperature 0）
- 断言：24/24 通过；生成时间 2026-12-02 19:51:26

## 一、断言账本

| 层 | 探针 | 观测值 | 判据 | 结果 |
|:---|:---|:---|:---|:---:|
| 引擎层 | 服务就绪 | 2.0s 后 /v1/models 登记 2 个模型 | 120s 内返回模型列表 | ✅ |
| 引擎层 | 对话请求 | HTTP 200，4.09s，回复 55 字：显存（GPU显存）是指GPU中用于处理图… | HTTP 200 且回复非空（model 字段取自 /v1/models） | ✅ |
| 编译器层 | 编译前后等价 | max|Δ| = 0.0e+00 | allclose atol=1e-05 | ✅ |
| 编译器层 | 首调编译开销 | 首调 0.181ms / 稳态 0.023ms = 8.0×（稳态 eager 0.021ms） | 首调/稳态 ≥ 3.0× | ✅ |
| 编译器层 | 变 shape 触发重编译 | 换形状后首调/稳态 = 2.40× | ≥ 1.5× | ✅ |
| 编译器层 | shapeless 免重编译 | shapeless 版换形状后首调/稳态 = 1.27× | ≤ 默认版 × 0.8 | ✅ |
| 编译器层 | 计算图导出 | 7 个算子节点 → graph.dot | 含 digraph 且节点 ≥ 4 | ✅ |
| 算子层 | torch MPS 三种精度 | matmul fp32 5.7e-07 / fp16 3.6e-04 / bf16 2.9e-03；softmax fp32 1.0e-07 / fp16 4.9e-04 / bf16 4.0e-03；rms_norm fp32 6.3e-08 / fp16 3.6e-04 / bf16 2.9e-03 | 全部低于各精度容差 | ✅ |
| 算子层 | MLX 非 matmul 算子 | fp32 softmax 1.0e-07 rms_norm 6.3e-08；fp16 softmax 7.2e-04 rms_norm 4.1e-04；bf16 softmax 5.5e-03 rms_norm 3.3e-03 | 全部低于各精度容差 | ✅ |
| 算子层 | MLX fp32 matmul 误差反常 | 相对误差 7.7e-04（torch MPS 5.7e-07），误差不随 K 增长 | ≥ 0.0001（降精度乘法的证据） | ✅ |
| 算子层 | fp16 可表示输入下误差骤降 | 相对误差 2.9e-07 | ≤ 1e-06 | ✅ |
| 算子层 | MLX CPU 的 fp32 matmul | 相对误差 5.7e-07（GPU 的是 7.7e-04） | ≤ 1e-05（说明误差只在 GPU kernel） | ✅ |
| 算子层 | MPS 不支持 fp64 | 分配 fp64 MPS 张量抛 TypeError | 必须抛错——参考实现只能走 CPU fp64 | ✅ |
| Runtime 层 | 惰性求值 | 构图 0.002ms vs 求值 18.93ms = 7970× | 求值/构图 ≥ 100×（未 eval 就没算） | ✅ |
| Runtime 层 | 内存计数器 | 基线 128.0 → 分配 384.0 → del 后 384.0 → synchronize 后 128.0 MiB | 分配后增长 ≥ 200 MiB，synchronize 后回落到基线 ±10 MiB | ✅ |
| Runtime 层 | 释放是延迟的 | del 之后、synchronize 之前计数器仍停在 384.0 MiB | del 后未同步时计数不回落（测泄漏前必须先同步） | ✅ |
| Runtime 层 | 双 Stream 并发 | 两条 stream 各写各的，结果与串行一致 | 两条 stream 的输出 allclose 串行结果 | ✅ |
| Runtime 层 | set_memory_limit 是软限制 | 限额 256 MiB 下分配 1024 MiB 未报错 | 不抛错（文档：guideline，RAM 与 swap 耗尽才异常） | ✅ |
| 互联层 | 设备枚举 | MLX 读到 1 颗 GPU，torch MPS 读到 1 颗 | 两框架都是 1 颗（单 GPU，没有互联） | ✅ |
| 互联层 | 多进程共享 GPU | 2 进程并发与串行结果逐位一致；并发墙钟 0.74s（含进程启动） | 并发结果 == 串行结果（逐位） | ✅ |
| Driver 层 | 内存容量交叉验证 | mx.device_info 64.00 GiB == sysctl hw.memsize 64.00 GiB | 两路读数相等 | ✅ |
| Driver 层 | GPU 可锁定内存上限 | MLX 51.84 GiB == torch.mps.recommended_max_memory 51.84 GiB | 两框架读到同一个驱动上限 | ✅ |
| Driver 层 | IOKit 驱动条目 | 驱动类 AGXAcceleratorG17X，model = Apple M5 Pro，当前 111 个 AGXDeviceUserClient 连接 | 类名存在且 model == MLX device_name | ✅ |
| Driver 层 | system_profiler 图形档案 | Apple M5 Pro，20 核，Metal 4 | 芯片名 == MLX device_name | ✅ |

## 二、关键读数

- 引擎层：服务 2.0s 就绪；首请求 4.09s，回复「显存（GPU显存）是指GPU中用于处理图像和视频数据的显存，通常用于深度学习任务」
- 编译器层：编译版稳态 0.023ms，eager 稳态 0.021ms（0.9×）；计算图 7 个算子节点
- 算子层（相对 L2 误差，参考 = torch CPU fp64）：

| 算子 | MLX fp32 | torch MPS fp32 | MLX fp16 | torch MPS fp16 | MLX bf16 | torch MPS bf16 |
|:---|---:|---:|---:|---:|---:|---:|
| matmul | 7.7e-04 | 5.7e-07 | 3.6e-04 | 3.6e-04 | 2.9e-03 | 2.9e-03 |
| softmax | 1.0e-07 | 1.0e-07 | 7.2e-04 | 4.9e-04 | 5.5e-03 | 4.0e-03 |
| rms_norm | 6.3e-08 | 6.3e-08 | 4.1e-04 | 3.6e-04 | 3.3e-03 | 2.9e-03 |

- MLX GPU fp32 matmul：输入可被 fp16 精确表示时误差 2.9e-07，一般 fp32 输入 7.7e-04；MLX CPU fp32 matmul 误差 5.7e-07
- Runtime 层：构图 0.002ms / 求值 18.93ms；active memory 基线 128.0 → 分配后 384.0 → del 后 384.0 → synchronize 后 128.0 MiB
- 互联层：2 进程并发墙钟 0.74s，结果 [27330.2578125, -1643.693115234375]
- Driver 层：Apple M5 Pro（applegpu_g17s），驱动类 AGXAcceleratorG17X，20 核，Metal 4，内存上限 51.84 GiB，单个 buffer 上限 38.88 GiB，resource_limit 499000

## 三、四个要记住的事实

1. **同名 dtype 不等于同精度**：MLX 的 GPU fp32 matmul 误差 7.7e-4 量级，与 fp16 路径同量级，比 torch MPS 的 fp32 差三个数量级；输入能被 fp16 精确表示时误差降到 3e-7——说明它是「fp16 精度乘 + fp32 累加」。精度测试的参考实现必须用 CPU fp64，容差必须按（算子，实现）标定。
2. **释放是延迟的**：`del` 之后 `mx.get_active_memory()` 不回落，要到下一次 `synchronize()` 才更新；不同步就判断泄漏会误判。
3. **`set_memory_limit` 是指导值**：文档原话 guideline，限额 256 MiB 下分配 1 GiB 不报错；只有 RAM 与 swap 都耗尽才抛异常——与 CUDA 的 OOM 语义不同。
4. **MPS 没有 fp64**：参考实现在 GPU 上跑不了双精度，只能走 CPU；GPU 只负责被测实现。

## 四、真机栈 ↔ MacBook 替身 ↔ 业界参照

| 栈层 | 真机上是什么（业界参照） | MacBook 替身 | 测什么 | 怎么测 | 真机才有的风险 |
|:---|:---|:---|:---|:---|:---|
| **SDK / 推理引擎** | vLLM 硬件插件、TensorRT-LLM、MindIE、MagicMind | mlx_lm.server（OpenAI 兼容 HTTP 服务） | 接口契约、流式行为、错误码、并发与长稳 | 起服务 → 打 /v1/models 与 /v1/chat/completions → 断言状态码与内容 | 多卡张量并行、PD 分离、分布式 KV 传输；Mac 单卡单进程 |
| **图编译器** | nvcc / NVRTC、昇腾毕昇编译器 + GE 图引擎、沐曦 mxcc | MLX 惰性计算图 + mx.compile（内核融合）+ export_to_dot（导出图） | 编译前后等价、首调编译开销、变 shape 重编译 | 同一函数 eager / compile 双跑 allclose；首调 vs 稳态计时；shapeless 对照 | 产物是设备指令，有编译耗时与 tiling 策略；MLX 是即时编译的 Metal 内核 |
| **算子库** | cuBLAS / cuDNN、昇腾算子库（Ascend C）、寒武纪 CNNL、摩尔 muDNN、沐曦 mcDNN | PyTorch MPS 后端算子 + MLX 内置算子 + mx.fast.* 融合算子 + 手写 Metal kernel | 对标 fp64 参考的正确性与精度、输入布局 / 广播 / 边界值 | matmul / softmax / rms_norm 在 MLX 与 torch MPS 上各跑一遍，对 CPU fp64 求相对 L2 误差 | 厂商算子多为手写汇编，缺陷密度远高于框架内置算子 |
| **Runtime** | CUDA Runtime（cudaMalloc / cudaStream）、CANN Runtime、沐曦 mcr | MLX runtime（惰性求值 / eval / Stream / 内存计数器 / set_memory_limit）+ torch.mps | 异步语义、多 Stream 并发正确性、内存上限、泄漏计数 | 构图 vs 求值计时；分配 / 释放前后读 active memory；双 Stream 写不相交区域 | 显存 HBM、host↔device 拷贝、多卡设备上下文；Mac 是统一内存，无拷贝 |
| **通信 / 互联** | NCCL / HCCL / MCCL / CNCL、NVLink + NVSwitch、RDMA（IB / RoCE） | 单 GPU：多进程共享同一设备（无互联）；RDMA 用 verbs 语义模拟器 | 设备枚举、多进程并发正确性 | 两框架各查设备数；2 进程并发算同一矩阵，与串行结果逐位比对 | 8 卡 NVLink 全互联 + PCIe Switch + NIC 亲和 + NUMA；集合通信的正确性与性能 |
| **Driver / 固件 / 硬件** | nvidia-smi / mx-smi、内核驱动、固件、dmesg 设备日志 | IOKit 注册表（ioreg）+ system_profiler + Metal 设备信息（mx.device_info） | 设备枚举、内存容量、资源上限、驱动连接数 | ioreg 读驱动类名与 user client；两框架读到的推荐内存上限交叉验证 | 驱动安装 / 升级 / 卸载、驱动↔运行时↔固件版本矩阵、设备 reset、ECC 与降频 |
