# 02 · 第一个 Metal Kernel：向量加法三方对垒

> CUDA 教学的第二课永远是向量加法——最小但完整的 GPU Kernel。本篇手写 Metal Shading Language（Apple GPU 的着色语言，用来写运行在 GPU 上的函数）并对照 CUDA（NVIDIA 的 GPU 编程平台）写法，再让 CPU / MLX 内置算子 / 手写 Kernel 三方同台竞技：**手写 Kernel 与框架内置算子同速（44 vs 47 GB/s），比 CPU 快 44 倍**。

## Background

GPU 编程的入门书总有一章向量加法：它最小，却包含 Kernel 的全部要素——发射配置、线程映射、数据读写。跳过它直接用框架，就永远不知道 `a + b` 背后发生了什么。

对框架使用者的常见心理障碍是「内置算子是魔法」：不敢碰、也不会碰。治它的办法是手写一个与内置算子同款的 elementwise kernel（逐元素计算的 GPU 函数），跑到与框架同速——魔法消失，剩下的只有带宽。

Mac 上做这件事还少一个环节：统一内存免拷贝，CPU 与 GPU 读同一份数据，没有 cudaMemcpy（CUDA 里的主机到设备数据搬运）。

## What

向量加法 Kernel 的全部逻辑：发射（launch，主机命令 GPU 开始执行 Kernel）时给定网格配置（threadgroups × threads，即线程组数 × 每组线程数，≈ CUDA 的 grid × block），GPU 上百万个线程各算一个元素，用线程号换算自己负责的下标。

可以把 Kernel 想象成给全场观众发编号任务卡：每人凭卡号算出自己负责的座位（元素），互不重叠、无人闲置。但和发卡不同的是，任务卡（线程号）是硬件内建变量直接提供的，不需要谁来逐个发放。

| 角色 | 对应 CUDA | 本篇取值 |
|---|---|---|
| threads_per_threadgroup | blockDim.x | 256 |
| threadgroups | gridDim.x | 256M ÷ 256 = 1,048,576 |
| 线程号 | blockIdx*blockDim+threadIdx | `thread_position_in_grid` |

## When to Use

典型场景：

- 学习 GPU Kernel 编程的第一课：发射配置、线程映射、正确性验证一次走完；
- 理解框架算子的真实成本：手写同速证明 elementwise 已被带宽榨干；
- 统一内存的实测体验：无拷贝语义与 CUDA 的对照。

何时不用它：

- 只想用高层算子、不打算写 Kernel → 直接用 MLX/PyTorch；
- 计算有跨元素依赖（如求和）→ 那是实验 03 的归约问题。

| 实现 | 耗时 | 有效带宽 | 定位 |
|---|---|---|---|
| NumPy (CPU) | 2351.08 ms | 1 GB/s | 对照组 |
| MLX 算子 (GPU) | 67.68 ms | 47 GB/s | 框架上限 |
| 手写 Metal Kernel | 72.78 ms | 44 GB/s | 与框架同速 |

## Quick Start

前置条件：实验 01 的环境与带宽基线就绪；脚本幂等可重复跑。

```bash
cd infra/02_vector_add_kernel
./vector_add.sh           # 默认 all：能力校验 → 三方对垒 → 正确性验证
./vector_add.sh observe   # 可重复重跑
./vector_add.sh clean     # 清 tmp/
```

三方对垒（真实数据，256M 元素 fp32）：

| 实现 | 耗时 (ms) | 有效带宽 |
|---|---|---|
| NumPy (CPU) | 2351.08 | 1 GB/s |
| MLX 算子 (GPU) | 67.68 | 47 GB/s |
| **手写 Metal Kernel** | 72.78 | **44 GB/s** |

手写 Kernel 与框架内置算子**同速**（差 5%）——元素级计算早已榨干带宽，框架没有额外魔法。验证方法：最大误差 0.00e+00（逐元素全等）。

诚实预期：三方数字在你的机器上会随带宽比例浮动；正确性断言必须全等，否则是 Kernel 写错了。

## How It Works

### Kernel 源码（Metal Shading Language，逐行对照 CUDA）

```metal
// 与 CUDA 的 vecAdd kernel 一一对应：每个线程负责一个元素
uint i = thread_position_in_grid.x;   // ≈ blockIdx.x * blockDim.x + threadIdx.x
// 注：本实验 n % 256 == 0，网格恰好全覆盖，无需边界保护；
//     非整除场景应在源码里加 if (i >= n) return;
out[i] = a[i] + b[i];
```

与 CUDA 的区别只在：线程号由 Metal 内建变量提供（`thread_position_in_grid`），而不是手算 `blockIdx * blockDim + threadIdx`。**语义完全一致**。

### 启动配置：网格数学

```
threads_per_threadgroup = 256        # ≈ blockDim.x
threadgroups = ceil(256M / 256) = 1,048,576   # ≈ gridDim.x
总线程 = threadgroups × 256 = 268,435,456     # 恰好 = 元素数
```

每个线程用自己的线程号换算出负责的元素下标——上亿个线程，一个不闲，一个不重叠。

### 统一内存免拷贝的实测意义

CUDA 教程里 cudaMemcpy 的 H2D（Host-to-Device，主机内存到显存）拷贝是必做步骤；这里 `mx.array` 直接在统一内存上创建，Kernel 直接读写——数据「拷贝」这整个教学环节在 Mac 上消失了，但它在 CUDA 服务器上是真实成本（推理系列实验 09 的账本思维）。

### YAML 关键字段

`configs/vector_add.yaml`：

```yaml
n_elements: 268435456      # 256M = 2²⁸，被 256 整除：网格全覆盖免边界保护
threads_per_threadgroup: 256   # Metal 推荐 256/512：一个线程组调度为一个整体
iterations: 20
verify_tolerance: 1.0e-5
```

## Pitfalls & Q&A

真实踩过的坑：

- 本版本 mlx 的 `metal_kernel` **不注入 `out_shape`**，边界保护要自己传形状或保证整除（实测踩过：`use of undeclared identifier 'out_shape'`）；
- `inputs` 是**列表**（按 `input_names` 顺序），不是字典（实测踩过）；
- 别用 `sh` 跑：POSIX 模式没有进程替换（全系列脚本已 sh 兼容，但语义上推荐 `./xxx.sh`）。

**Q1：为什么手写 Kernel（44 GB/s）比 torch MPS（PyTorch 的 Apple GPU 后端；实验 01 实测 95 GB/s）慢？**

不同的测量上下文：torch 的 102 GB/s 口径用的是 MPS 端自己的加法内核（实验 01 报告的 95 GB/s 为另一轮测量），手写 Kernel 与 MLX 内置算子（47 GB/s）同速——说明 MLX 的 elementwise kernel 已接近这条路径的上限，进一步要调内核本身。

**Q2：threads_per_threadgroup 为什么选 256？**
Metal 建议线程组大小为 32 的倍数（warp 对齐；warp 是 GPU 线程调度的最小单元，NVIDIA 架构 32 个线程一组同步执行，Metal 中对应 simdgroup）。

256/512 是调度效率与占用率的甜点：太小组并行度不足，太大可能超寄存器限制。

**Q3：CPU 的 NumPy 为什么只有 1 GB/s？**
NumPy 单线程逐元素加，且 1GB 数组超出 L3 缓存——纯内存带宽瓶颈加上 CPU 单核的发射速率。GPU 上百万线程并行，这就是差距的全部来源。

**Q4：边界保护为什么可以不加？**
268435456 % 256 == 0，网格恰好全覆盖。工程实践里必须加 `if (i >= n) return;`——除非你能像本实验一样静态保证整除。

**Q5：`--verbose` 里能看到什么？**
Metal 源码编译日志、实际发射的网格配置。调试手写 Kernel 时先开它。
