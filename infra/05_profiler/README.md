# 05 · 性能分析：torch.profiler 解剖 Transformer Block

> 优化前必须先**看见**瓶颈。本篇用 torch.profiler 采样一个 Transformer Block 的前向传播（MPS 后端），导出 Chrome trace（一种标准的时间线 JSON 格式，可被浏览器工具可视化）并按耗时排出热点算子表——实测数据印证了实验 01-04 的结论：linear/bmm（GEMM，General Matrix-Matrix Multiplication，通用矩阵乘）占大头，LayerNorm/softmax 是访存密集型。

## Background

优化的第一个问题是「哪里慢」。没有工具时全靠猜；猜错的代价是把精力花在不慢的地方。CUDA 世界有 Nsight Systems 做硬件级剖析，但它是 NVIDIA 专属。

Apple Silicon 的官方等价路径是 torch.profiler + MPS（PyTorch 的 Metal 后端）+ Chrome trace 导出：每个算子的耗时、调用次数、CPU/设备侧时间分离，一张表回答「瓶颈在计算还是在调度」。

本篇剖析的对象是一个标准 Transformer Block——Transformer 网络中的一层标准积木，内部含自注意力（让每个位置互相看一遍的子层）与前馈网络（FFN，两层全连接）两大部分。

## What

Profiler 的流程四环节：预热（kernel——GPU 上执行的一个个计算函数——的编译挡在采样窗口外）→ 开窗采样前向若干次 → 导出 Chrome trace → 按设备耗时排序归因。

可以把 profiler 想象成给程序做体检报告：每个算子一行，耗时是「指标异常值」，归因是「诊断」。但和体检不同的是，报告里每一行都可以反推回代码结构（见 Q1 的调用次数反推）。

| 环节 | 作用 | 本篇设置 |
|---|---|---|
| 预热 | 排除 kernel 编译噪声 | 3 次 |
| 采样窗口 | 收集算子级耗时 | 前向 ×5 |
| trace 导出 | 时间线可视化 | Chrome/Perfetto |
| 热点排序 | 归因瓶颈 | Top 8 |

## When to Use

典型场景：

- 优化前定位瓶颈：哪个算子吃掉了设备时间，先看表再动手；
- 验证成本模型：用实验 01-04 的带宽/GEMM 知识解释热点表的构成；
- CPU/设备侧分离归因：判断瓶颈在计算还是调度，决定优化方向。

何时不用它：

- 代码还没稳定 → 先把功能跑对，再谈性能剖析；
- MLX 原生模型（Apple 官方的另一套机器学习框架）→ torch.profiler 只覆盖 torch 算子（见 Q5）。

| 工具 | 深度 | 平台 |
|---|---|---|
| torch.profiler + trace（本篇） | 算子级 | 跨平台 |
| Nsight Systems | SM 占用/warp/功耗 | NVIDIA 专属 |
| mx.eval 前后计时 | 手工分层 | MLX 侧 |

## Quick Start

前置条件：实验 01-04 的环境与成本模型知识；脚本幂等可重复跑。

```bash
cd infra/05_profiler
./profiler.sh            # 默认 all：校验 → 采样 → trace → 剖析卡
./profiler.sh observe    # 可重复重跑
./profiler.sh clean      # 清 tmp/
```

热点算子表（真实数据，MPS 后端，Top 8）。表中的 `aten::` 前缀是 PyTorch 底层 C++ 算子库的名字；算子即一个独立的计算步骤（如一次矩阵乘、一次归一化）：

| 算子 | 设备耗时 (μs) | 调用次数 |
|---|---|---|
| aten::linear | 1171.4 | 20 |
| aten::bmm | 994.3 | 10 |
| aten::_softmax | 494.3 | 5 |
| aten::where | 352.3 | 5 |
| aten::copy_ | 348.3 | 20 |
| aten::native_layer_norm | 322.8 | 10 |
| aten::isneginf | 258.7 | 5 |
| aten::_scaled_dot_product_attention_math | 189.5 | 5 |

诚实预期：产物为 `results/profiler_card.md` + Chrome trace JSON（可拖入 chrome://tracing 或 [Perfetto](https://ui.perfetto.dev) 可视化）；绝对耗时随机器浮动，但 linear/bmm 占前两名的形态应稳定。

## How It Works

### 逐条归因（全是前四个实验的老朋友）

- **linear / bmm** = GEMM（实验 04）——占据设备耗时前两名，合情合理；
- **softmax / layer_norm** = 归约 + 访存密集型（实验 03 的归约、01 的带宽账本）；
- **copy_** = 内存搬运——统一内存（Apple Silicon 上 CPU/GPU 共享同一块内存）虽免拷贝，算子间的显式搬运仍在。

### 预热：把 kernel 编译挡在窗口外

首次 MPS 运行触发 kernel 编译与内存池初始化，单次耗时可能是稳态的数十倍。先跑 3 次预热再开采样窗口——与实验 01 的冒烟、推理系列的基线方法同源。

### Chrome trace：时间线的正确打开方式

导出的 JSON 拖入 `chrome://tracing`（Chrome 浏览器地址栏输入即可打开的内置时间线查看页）或 Perfetto（Google 开源的时间线追踪查看器，网页版），能看到 CPU 侧发射与 MPS 侧执行的时间线交错。

**CPU 发射太快、MPS 排队执行**的形态一目了然，这正是「GPU 受限」的视觉证据。

### YAML 关键字段

`configs/profiler.yaml`：

```yaml
d_model: 512       # 标准小模型配置：规模够小跑得快，够大 profile 有信号
seq_len: 512
steps: 5           # 采样窗口内的前向次数：多几次让热点更稳定
top_k: 12          # 热点表行数
```

## Pitfalls & Q&A

真实踩过的坑：

- torch **没有** `ProfilerActivity.MPS` 枚举——用 CPU activity 即可（MPS 算子同样被记录），脚本已做自动回退：检测到无该枚举时改用 CPU activity（实测踩过）；
- 预热不能省：不预热的表会被编译耗时污染；
- `mx.eval` / `torch.mps.synchronize()` 的位置决定计时的真实性（实验 04 踩过惰性求值——计算不立即执行、只在要结果时才跑——的 0.00ms 假数据）。

**Q1：为什么 linear 的调用次数是 20？**
Block 有 4 个 linear（QKV 三个投影合并 1 + 注意力输出 1 + FFN 2）× 前向 5 次 = 20。数调用次数可以反推模型结构——profiler 也是理解模型的工具。

**Q2：`aten::where` 和 `isneginf` 是哪来的？**
MultiheadAttention 内部的因果掩码（让每个位置只能看到自己之前的词；masked_fill → where）与 isinf 检查。它们耗时不大，但说明每个算子都有成本——层数 × 序列长度放大后不可忽略。

**Q3：CPU 侧耗时间为什么也被记录？**
kernel 发射、算子调度都在 CPU 上。CPU 侧占比高说明瓶颈在调度——这是「要不要上 bigger GPU」之前先要回答的问题。

**Q4：Nsight Systems 比 torch.profiler 强在哪？**
Nsight 能看到 GPU kernel 的 SM 占用、warp 状态与功耗——硬件级深度。torch.profiler + trace 覆盖 80% 的应用层归因需求，且跨平台。

**Q5：这套方法对 MLX 模型也适用吗？**
torch.profiler 只覆盖 torch 算子。MLX 侧用 mx.eval 前后计时 + 分层拆解（实验 03/04 的方法）——或等 MLX 生态的 profiler 成熟。
