# 02 · 第一个 Metal Kernel：向量加法三方对垒

> CUDA 教学的第二课永远是向量加法——最小但完整的 GPU Kernel。本实验在手写
> Metal Shading Language 的同时对照 CUDA 写法，并让 CPU / MLX 内置算子 /
> 手写 Kernel 三方同台竞技：**手写 Kernel 与框架内置算子同速（44 vs 47
> GB/s），比 CPU 快 44 倍**。

## 1. 为什么需要它

- **Kernel 启动配置是 GPU 编程的第一道门**：threadgroups × threads 的网格
  数学（≈ CUDA 的 grid × block）在真实硬件上跑一遍才算学会；
- **框架内置算子不是魔法**：`a + b` 背后就是一个 elementwise kernel——手写
  一个同款并跑到同速，"框架恐惧症"就治好了；
- **统一内存的实测体验**：CPU 与 GPU 读同一份数据，无 cudaMemcpy。

## 2. 总览：核心机制一图看懂

![向量加法 Kernel 执行流](images/kernel-flow.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/infra/02_vector_add_kernel/images/kernel-flow.html)
> （或本地打开 [`images/kernel-flow.html`](images/kernel-flow.html)）。

**怎么看这张图**：Host 侧准备缓冲（统一内存免拷贝），发射 Kernel 时给定
网格配置，GPU 上百万个线程**各算一个元素**，最后回读验证。

**心智模型一句话**：Kernel = "给每个线程一段相同代码，用线程号算出自己管
哪个元素"。

## 3. 快速开始

```bash
cd infra/02_vector_add_kernel
./vector_add.sh           # 默认 all：能力校验 → 三方对垒 → 正确性验证
./vector_add.sh observe   # 幂等重跑
./vector_add.sh clean     # 清 tmp/
```

## 4. 核心概念

### 4.1 Kernel 源码（Metal Shading Language，逐行对照 CUDA）

```metal
// 与 CUDA 的 vecAdd kernel 一一对应：每个线程负责一个元素
uint i = thread_position_in_grid.x;   // ≈ blockIdx.x * blockDim.x + threadIdx.x
// 注：本实验 n % 256 == 0，网格恰好全覆盖，无需边界保护；
//     非整除场景应在源码里加 if (i >= n) return;
out[i] = a[i] + b[i];
```

与 CUDA 的区别只在：线程号由 Metal 内建变量提供（`thread_position_in_grid`），
而不是手算 `blockIdx * blockDim + threadIdx`。**语义完全一致**。

### 4.2 三方对垒（真实数据，256M 元素 fp32）

| 实现 | 耗时 (ms) | 有效带宽 |
|---|---|---|
| NumPy (CPU) | 2351.08 | 1 GB/s |
| MLX 算子 (GPU) | 67.68 | 47 GB/s |
| **手写 Metal Kernel** | 72.78 | **44 GB/s** |

手写 Kernel 与框架内置算子**同速**（差 5%）——元素级计算早已榨干带宽，
框架没有额外魔法。**验证方法**：最大误差 0.00e+00（逐元素全等）。

### 4.3 启动配置：网格数学

```
threads_per_threadgroup = 256        # ≈ blockDim.x
threadgroups = ceil(256M / 256) = 1,048,576   # ≈ gridDim.x
总线程 = threadgroups × 256 = 268,435,456     # 恰好 = 元素数
```

每个线程用自己的线程号换算出负责的元素下标——一亿个线程，一个不闲，
一个不重叠。

### 4.4 统一内存免拷贝的实测意义

CUDA 教程里 `cudaMemcpy` H2D 是必做步骤；这里 `mx.array` 直接在统一内存
上创建，Kernel 直接读写——数据"拷贝"这一整个教学环节在 Mac 上消失了，
但它在 CUDA 服务器上是真实成本（推理系列实验 09 的账本思维）。

## 5. YAML 关键字段

`configs/vector_add.yaml`：

```yaml
n_elements: 268435456      # 256M = 2²⁸，被 256 整除：网格全覆盖免边界保护
threads_per_threadgroup: 256   # Metal 推荐 256/512：一个线程组调度为一个整体
iterations: 20
verify_tolerance: 1.0e-5
```

**坑清单**：
- 本版本 mlx 的 `metal_kernel` **不注入 `out_shape`**，边界保护要自己传
  形状或保证整除（实测踩过：`use of undeclared identifier 'out_shape'`）；
- `inputs` 是**列表**（按 `input_names` 顺序），不是字典（实测踩过）；
- 别用 `sh` 跑：POSIX 模式没有进程替换（全系列脚本已 sh 兼容，但语义上
  推荐 `./xxx.sh`）。

## 6. 文件结构

```
infra/02_vector_add_kernel/
├── README.md                        # 本文件
├── vector_add.sh                    # 主演示脚本（apply|observe|clean|all）
├── demo_vector_add.py               # 三方对垒 + Metal Kernel + 正确性
├── configs/
│   └── vector_add.yaml              # 规模与启动配置（声明式）
├── images/
│   ├── kernel-flow.dataflow.json    # 图源（Typed JSON IR）
│   ├── kernel-flow.html             # 交互版数据流图
│   └── kernel-flow.svg              # 双主题矢量版（README 内嵌）
```

## 7. 深入要点

**Q1：为什么手写 Kernel（44 GB/s）比 torch MPS（95 GB/s，实验 01）慢？**
不同的测量上下文：torch 的 102 GB/s 用的是 MPS 端自己的加法内核。手写
Kernel 与 MLX 内置算子（47 GB/s）同速——说明 MLX 的 elementwise kernel
已接近这条路径的上限，进一步要调内核本身。

**Q2：threads_per_threadgroup 为什么选 256？**
Metal 建议线程组大小为 32 的倍数（warp 对齐），256/512 是调度效率与占用
率的甜点。太小组并行度不足，太大可能超寄存器限制。

**Q3：CPU 的 NumPy 为什么只有 1 GB/s？**
NumPy 单线程逐元素加，且 1GB 数组超出 L3 缓存——纯内存带宽瓶颈加上
CPU 单核的发射速率。GPU 上百万线程并行，这就是差距的全部来源。

**Q4：边界保护为什么可以不加？**
268435456 % 256 == 0，网格恰好全覆盖。工程实践里必须加
`if (i >= n) return;`——除非你能像本实验一样静态保证整除。

**Q5：`--verbose` 里能看到什么？**
Metal 源码编译日志、实际发射的网格配置。调试手写 Kernel 时先开它。

## 8. 总结

第一个 Kernel 手写成功、验证通过、与框架同速。GPU 编程的入门门槛跨过去了。
下一实验处理"有依赖"的计算——求和不能各算各的：实验 03：
[并行归约](../03_reduction/README.md)。
