# 01 · Metal 设备查询与计算环境：AI Infra 的第一课

> 清单原版是 CUDA 教程（nvcc + cudaGetDeviceProperties），但这台 Mac 是
> Apple Silicon——没有 N 卡。按本仓库"真机可跑"的原则，整个 infra 系列
> 将 CUDA 概念**平行迁移到 Metal/MLX**：每个实验附 CUDA↔Metal 对照表，
> 概念一个不少，平台换成你手里这台。

## 1. 为什么需要它

- **认识你的"GPU"是一切优化的起点**：设备名、内存上限、带宽，决定了
  能跑什么、能跑多快；
- **Mac 与 CUDA 世界的最大差异是统一内存**：没有独立显存，CPU/GPU 共享
  同一块内存——这深刻影响后面所有实验（免拷贝、内存上限 = 系统内存）；
- **建立算力基线**：实测有效带宽是后续所有性能实验的对照组。

## 2. 总览：核心机制一图看懂

![Metal 计算栈](images/metal-stack.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/infra/01_metal_device/images/metal-stack.html)
> （或本地打开 [`images/metal-stack.html`](images/metal-stack.html)）。

**怎么看这张图**：Python/PyTorch 调 MLX 算子，MLX 向 Metal API 提交命令，
GPU 在统一内存上直接读写——没有 cudaMemcpy，这是与 CUDA 栈最大的差异。

**心智模型一句话**：CUDA 世界的"显存"在 Mac 上就是"内存"。

## 3. 快速开始

```bash
cd infra/01_metal_device
./metal_device.sh          # 默认 all：环境校验 → 设备查询 + 对照表 + 冒烟
./metal_device.sh observe  # 幂等重跑
./metal_device.sh clean    # 清 tmp/
```

## 4. 核心概念

### 4.1 设备查询（对照 cudaGetDeviceProperties，真实输出）

```
architecture                    : applegpu_g17s
device_name                     : Apple M5 Pro
memory_size                     : 68,719,476,736 B（64 GiB）
max_recommended_working_set_size: 55,662,788,608 B（52 GiB）
```

GPU 可锁定上限 52GiB（约内存的 81%）——这就是本系列所有"能跑多大"问题的
天花板。**验证方法**：`mx.device_info()` 逐字段打印。

### 4.2 CUDA↔Metal 概念对照表

| CUDA | Metal/MLX |
|---|---|
| CUDA cores / SM | Apple GPU 核心数（family 决定） |
| 独立显存 VRAM | 统一内存（wired limit 封顶） |
| cudaMemcpy H2D/D2H | 免拷贝：mx.array 直接在统一内存 |
| nvcc 编译 .cu | .metal 源码运行时编译 |
| `<<<grid, block>>>` | threadgroupsPerGrid × threadsPerThreadgroup |

### 4.3 GPU 冒烟：实测有效带宽（双框架对照，真实数据）

```
MLX        : 67.40 ms/次 | 有效带宽 ≈ 48 GB/s
torch MPS  : 34.07 ms/次 | 有效带宽 ≈ 95 GB/s
```

256M 元素 fp32（1GB）×3 次读写。**厂商标称带宽是理论上限**，元素级加法的
实测有效带宽受调度、内核效率与时钟策略影响——同一台机器、同一个操作，
MLX 与 torch MPS 差了近一倍，**实测值才是优化的起点**。

### 4.4 这个基线怎么用

后续每个性能实验（归约、GEMM、Profiler）都回头对照这条带宽：实测达到它的
多少百分比，决定了优化空间还有多少。

## 5. YAML 关键字段

`configs/device_probe.yaml`：

```yaml
smoke:
  n_elements: 268435456   # 256M 元素（1GB fp32）：数组要够大，
                          # 否则调度开销淹没真实带宽（16M 时实测仅 27 GB/s）
  iterations: 20          # 取平均：单次计时噪声太大
```

**坑清单**：
- 冒烟数组太小（如 16M 元素）时，启动开销占比过半，带宽严重失真；
- `mx.metal.device_info` 已废弃，用 `mx.device_info`（旧版回退已封装）。

## 6. 文件结构

```
infra/01_metal_device/
├── README.md                        # 本文件
├── metal_device.sh                  # 主演示脚本（apply|observe|clean|all）
├── demo_device_query.py             # 设备查询 + 双框架带宽冒烟
├── configs/
│   └── device_probe.yaml            # 冒烟参数（声明式）
├── images/
│   ├── metal-stack.architecture.json  # 图源（Typed JSON IR）
│   ├── metal-stack.html               # 交互版架构图
│   └── metal-stack.svg                # 双主题矢量版（README 内嵌）
```

## 7. 深入要点

**Q1：为什么这套课程用 Metal 而不是等 CUDA？**
AI Infra 的核心素养（带宽计算、归约、tiling、profiler 归因）与 CUDA 语法
无关，与硬件模型强相关。Metal 上练熟概念，上 CUDA 服务器只是换语法——
反过来不成立：没碰过 GPU 编程的人直接读 CUDA 会卡在概念。

**Q2：统一内存对 AI Infra 意味着什么？**
三个词：免拷贝（H2D/D2H 消失）、共享上限（大模型与系统抢内存）、容量即
显存（64GB 档能跑 30B 级量化模型）。实验 02 会实测"免拷贝"的带宽表现。

**Q3：wired limit 为什么是 52GiB 而不是 64GB？**
系统保留一部分内存供自身与外设使用，GPU 可锁定的上限由系统策略决定。
生产推理服务的"并发容量"估算就以此为天花板（推理系列实验 09 同款账本）。

**Q4：MLX 和 torch MPS 都是 Metal 上的封装，选哪个？**
两条都测了：MLX 的 API 面向 LLM/训练更顺手，torch MPS 生态更全。本系列
主用 MLX，torch 用于 profiler（实验 05）与对照实验。

**Q5：实测带宽为什么只有标称的一半不到？**
元素级加法 kernel 的实测带宽受发射开销、内核效率与时钟策略影响；fp16 会
更好，专用归约内核更高（实验 03 实测）。**测量方法就是实验本身**。

## 8. 总结

计算环境立起来了：Metal 设备、统一内存、双框架带宽基线全部入账。下一个
实验写你人生第一个 GPU Kernel——实验 02：[向量加法](../02_vector_add_kernel/README.md)。
