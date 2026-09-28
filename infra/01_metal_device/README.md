# 01 · Metal 设备查询与计算环境：AI Infra 的第一课

> 这台 Mac 没有 N 卡，本 infra 系列把 CUDA 教程的概念**平行迁移到 Metal（Apple 的 GPU 编程接口）与 MLX（Apple 官方的数组计算框架，类似 NumPy 但跑在 GPU 上）**：每个实验附 CUDA↔Metal 对照表，概念一个不少，平台换成你手里这台。本篇完成三件事：查明设备与内存上限、建立 CUDA↔Metal 概念映射、实测这台机器的有效带宽基线。

## Background

经典 AI Infra 教程的第一课几乎都是 CUDA：用 nvcc（NVIDIA 的 CUDA 编译器）编译、用 `cudaGetDeviceProperties`（设备属性查询接口）查设备、实测显存带宽。这套课程在 Apple Silicon 上没有条件照搬——没有 NVIDIA 卡，也没有独立显存。

但 AI Infra 的核心素养（带宽计算、归约、tiling、profiler 归因）与 CUDA 语法无关，与硬件模型强相关。Mac 上有完整的对应物：Metal（Apple 的 GPU 编程接口）与统一内存。

本系列的做法是平行迁移：每个 CUDA 概念找到 Metal/MLX 对应物，对照表随实验给出。与 CUDA 世界最大的差异是统一内存——没有独立显存，CPU/GPU 共享同一块内存，这深刻影响后面所有实验（免拷贝、内存上限 = 系统内存）。

## What

本篇建立三样东西：设备档案（架构、名称、内存与 GPU 可锁定上限）、CUDA↔Metal 概念对照表、双框架有效带宽基线。

可以把统一内存想象成 CPU 和 GPU 合住的一套房子：没有「搬进显存」这回事，谁的东西都放在客厅。但和合住不同的是，GPU 能锁定的空间有上限（wired limit，约内存的 75%~81%）——超了不是慢，是被系统拒绝。

| 概念 | CUDA | Metal/MLX |
|---|---|---|
| 设备查询 | cudaGetDeviceProperties | `mx.device_info()` |
| 计算单元 | CUDA cores / SM | Apple GPU 核心数（family 决定） |
| 显存 | 独立 VRAM | 统一内存（wired limit 封顶） |
| 数据搬运 | cudaMemcpy H2D/D2H | 免拷贝：mx.array 直接在统一内存 |
| 线程组织 | `<<<grid, block>>>` | threadgroupsPerGrid × threadsPerThreadgroup |
| 编译 | nvcc 编译 .cu | .metal 源码运行时编译 |

## When to Use

典型场景：

- 开始 Mac 上的 GPU 编程学习：先知道设备的名字、内存天花板、真实带宽；
- 从 CUDA 迁移概念：用对照表把已有知识平移到 Metal；
- 建立性能对照组：后续归约、GEMM、Profiler 实验都回头对照本篇的带宽。

何时不用它：

- 有 CUDA 服务器可用 → 直接按 CUDA 原版教程走，迁移表仍有参考价值；
- 只做上层应用（调 LLM API）→ 设备细节由框架兜底，不必先学。

| 工具 | 定位 | 本系列用途 |
|---|---|---|
| MLX | Apple 官方数组计算框架 | 主力：算子与自定义 Kernel |
| torch MPS | PyTorch 的 Metal 后端 | profiler（实验 05）与对照 |
| Metal API | 底层 GPU 接口 | MLX 之下的执行层 |

## Quick Start

前置条件：Apple Silicon Mac；实验 01 的 uv venv（推理系列）或等价 Python 环境可用。

```bash
cd infra/01_metal_device
./metal_device.sh          # 默认 all：环境校验 → 设备查询 + 对照表 + 冒烟（smoke test：最小验证性运行）
./metal_device.sh observe  # 可重复重跑
./metal_device.sh clean    # 清 tmp/
```

设备查询（真实输出，对照 cudaGetDeviceProperties）：

```
architecture                    : applegpu_g17s
device_name                     : Apple M5 Pro
memory_size                     : 68,719,476,736 B（64 GiB）
max_recommended_working_set_size: 55,662,788,608 B（52 GiB）
```

GPU 可锁定上限 52GiB（约内存的 81%）——这就是本系列所有「能跑多大」问题的天花板。验证方法：`mx.device_info()` 逐字段打印。

诚实预期：设备字段随机器而异；冒烟带宽是「有效带宽」（实测值）而非厂商标称——同一操作 MLX 与 torch MPS 差了近一倍（见下），实测值才是优化的起点。

## How It Works

### GPU 冒烟：实测有效带宽（双框架对照，真实数据）

```
MLX        : 67.40 ms/次 | 有效带宽 ≈ 48 GB/s
torch MPS  : 34.07 ms/次 | 有效带宽 ≈ 95 GB/s
```

256M 个 fp32 元素（fp32 即 32 位单精度浮点数，每元素 4 字节，共 1GB）×3 次读写。厂商标称带宽是理论上限，元素级加法的实测有效带宽受调度、内核效率与时钟策略影响——同一台机器、同一个操作，两条路径差了近一倍。

### 这个基线怎么用

后续每个性能实验（归约、GEMM、Profiler）都回头对照这条带宽：实测达到它的多少百分比，决定了优化空间还有多少。

### YAML 关键字段

`configs/device_probe.yaml`：

```yaml
smoke:
  n_elements: 268435456   # 256M 元素（1GB fp32）：数组要够大，
                          # 否则调度开销淹没真实带宽（16M 时实测仅 27 GB/s）
  iterations: 20          # 取平均：单次计时噪声太大
```

## Pitfalls & Q&A

真实踩过的坑：

- 冒烟数组太小（如 16M 元素）时，启动开销占比过半，带宽严重失真；
- `mx.metal.device_info` 已废弃，用 `mx.device_info`（旧版回退已封装）。

**Q1：为什么这套课程用 Metal 而不是等 CUDA？**
AI Infra 的核心素养（带宽计算、归约、tiling、profiler 归因）与 CUDA 语法无关，与硬件模型强相关。Metal 上练熟概念，上 CUDA 服务器只是换语法——反过来不成立：没碰过 GPU 编程的人直接读 CUDA 会卡在概念。

**Q2：统一内存对 AI Infra 意味着什么？**
三个词：免拷贝（H2D/D2H 消失）、共享上限（大模型与系统抢内存）、容量即显存（64GB 档能跑 30B 级量化模型）。实验 02 会实测「免拷贝」的带宽表现。

**Q3：wired limit 为什么是 52GiB 而不是 64GB？**
系统保留一部分内存供自身与外设使用，GPU 可锁定的上限由系统策略决定。生产推理服务的「并发容量」估算就以此为天花板（推理系列实验 09 同款账本）。

**Q4：MLX 和 torch MPS 都是 Metal 上的封装，选哪个？**
两条都测了：MLX 的 API 面向 LLM/训练更顺手，torch MPS 生态更全。本系列主用 MLX，torch 用于 profiler（实验 05）与对照实验。

**Q5：实测带宽为什么只有标称的一半不到？**
元素级加法 kernel 的实测带宽受发射开销、内核效率与时钟策略影响；fp16 会更好，专用归约内核更高（实验 03 实测）。**测量方法就是实验本身**。
