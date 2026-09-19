# 03 · 并行归约：有依赖的计算如何在 GPU 上并行

> 加法可以每线程独立算，求和不行——每个元素的结果依赖前面所有元素。本实验
> 手写**两段式归约**（跨步部分和 + 收尾归约），结果正确，但比框架内建
> mx.sum **慢约 100 倍**——这个差距本身就是本实验最重要的教学内容。

## 1. 为什么需要它

- **归约是 GPU 编程的分水岭**：加法是" embarrassingly parallel"（谁都会），
  归约需要处理线程间依赖——从这里开始才是真正的 GPU 工程师；
- **LLM 推理到处是归约**：softmax、layer_norm、loss 计算全是它；
- **理解框架的价值**：手写版慢 100 倍的差距，就是框架内建树形归约
  （warp 原语 + 共享内存）的工程价值。

## 2. 总览：核心机制一图看懂

![两段式归约](images/two-pass-reduction.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/infra/03_reduction/images/two-pass-reduction.html)
> （或本地打开 [`images/two-pass-reduction.html`](images/two-pass-reduction.html)）。

**怎么看这张图**：第一段 65536 个线程并行跨步累加（每线程负责一小段），
产出 65536 份部分和；第二段用内建 mx.sum 把部分和压成 1——数据量缩小
4096 倍后，串行成本可忽略。

**心智模型一句话**：并行归约 = 先各自干一部分，再分一次工把部分结果合起来。

## 3. 快速开始

```bash
cd infra/03_reduction
./reduction.sh             # 默认 all：三方对比（NumPy / mx.sum / 手写两段）
./reduction.sh observe     # 幂等重跑
./reduction.sh clean       # 清 tmp/
```

## 4. 核心概念

### 4.1 手写两段归约（Metal 源码核心）

```metal
uint tid = thread_position_in_grid.x;
float acc = 0.0f;
for (uint i = tid; i < (uint)n_elements; i += TOTAL_THREADS) {
    acc += x[i];                 // 跨步访问：连续线程访问连续地址（合并访存）
}
out[tid] = acc;                  // 每线程一份部分和
```

跨步访问保证**合并访存**（coalescing）：同一 warp 的 32 个线程访问连续
地址，合并成一次内存事务。TOTAL_THREADS 经 header 注入为编译期常量。

### 4.2 三方对比（真实数据，16.7M 元素 fp32）

| 实现 | 耗时 (ms) | 有效带宽 | 和 |
|---|---|---|---|
| NumPy (CPU) | 3.88 | 18 GB/s | 1800.49 |
| mx.sum (GPU) | 1.60 | 42 GB/s | 1800.49 |
| 手写两段归约 | 158.77 | ~0 GB/s | 1800.49 |

正确性：mx.sum 相对误差 2.03e-07、手写两段 1.29e-06——**浮点求和顺序不同
导致微小差异，正确性判定必须用相对误差**（实验 02 的精确相等在这里不适用）。

### 4.3 为什么手写版慢 100 倍（诚实解读）

- **依赖链太长**：每线程串行累加 256 次（16.7M/65536），acc 是一条串行
  依赖链，无法并行化；
- **框架的树形归约**：把依赖树压平到 log 级步数，用 warp 内归约原语和
  共享内存一次处理一个线程组；
- 手写版的定位是**理解原理**：它正确、可复现，但生产永远用内建算子。

### 4.4 验收即教训

本实验原验收线是"性能达到理论峰值 50% 以上"——那是 CUDA 版本的目标。
Mac 实测给了更诚实的一课：**手写 naive 版达不了标，恰恰证明了框架内建
归约的工程含金量**。原理用实验理解，生产用内建——两者不矛盾。

## 5. YAML 关键字段

`configs/reduction.yaml`：

```yaml
n_elements: 16777216          # 16.7M 元素（64MB fp32）
threads_per_threadgroup: 512  # 线程组大小（warp 对齐的倍数）
partial_group_size: 65536     # 部分和线程数：GPU 需要十倍于核数的并行度
verify_tolerance: 1.0e-2      # 求和顺序不同 → 用相对误差判定
```

**坑清单**：
- mlx 0.32 的 `metal_kernel` **不支持 `template` 参数**——编译期常量改用
  `header` 注入（实测踩过）；
- kernel 返回的是**输出列表**，单输出取 `[0]`（实测踩过）；
- 起初 4096 线程的版本慢（GPU 并行度不足），提到 65536 后反而更慢——
  真正的瓶颈是跨步串行依赖，加线程救不了，换算法才行。

## 6. 文件结构

```
infra/03_reduction/
├── README.md                        # 本文件
├── reduction.sh                     # 主演示脚本（apply|observe|clean|all）
├── demo_reduction.py                # 三方归约对比 + 相对误差判定
├── configs/
│   └── reduction.yaml               # 规模与线程参数（声明式）
├── images/
│   ├── two-pass-reduction.dataflow.json  # 图源（Typed JSON IR）
│   ├── two-pass-reduction.html           # 交互版数据流图
│   └── two-pass-reduction.svg            # 双主题矢量版（README 内嵌）
```

## 7. 深入要点

**Q1：为什么浮点求和的顺序会改变结果？**
浮点加法不满足结合律：(a+b)+c ≠ a+(b+c)。不同归约顺序的舍入误差累积
不同，所以"相对误差 ~1e-6"不是 bug，是浮点的宿命。判定正确性要用
相对误差 + 容忍度，不是精确相等。

**Q2：warp shuffle 是什么，快在哪？**
warp 内 32 个线程直接交换寄存器值，不经过共享内存。树形归约的最后一级
（32→1）用 shuffle 几条指令完成，避免了共享内存的读写延迟。

**Q3：为什么最初 4096 线程的版本慢，65536 也慢？**
4096：并行度不足（M5 Pro GPU 有数百个 ALU 核心可同时跑数万线程）；
65536：跨步依赖链更长。真正的答案是**换算法**——树形归约把串行依赖
变成 log 步并行，这正是框架内建实现的做法。

**Q4：这个实验与 LLM 推理有什么关系？**
softmax、layer_norm、RMSNorm、loss——LLM 前向里到处是归约。它们通常不是
瓶颈（大 GEMM 才是），但批小时就是。理解归约的成本模型，才能解释
"为什么 batch 小的时候 GPU 利用率低"。

**Q5：atomic 操作能用来做归约吗？**
可以（atomic_add 到全局累加器），但万级线程竞争一个地址会串行化成灾难。
部分和 + 收尾（本实验的结构）或共享内存树形归约才是正解。

## 8. 总结

归约实验交出了双份答案：原理上手写两段式完全正确，性能上框架内建快 100 倍
——**理解原理与使用工具同样重要**。下一实验处理 LLM 最大的计算原语：
实验 04：[GEMM 优化](../04_gemm_tiling/README.md)。
