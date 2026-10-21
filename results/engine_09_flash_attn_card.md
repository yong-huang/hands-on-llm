# engine 09 · 分块 Attention 报告（FlashAttention 思想教学版）

- 形状：16 头 × seq 8192 × head_dim 128，fp32，block_q=block_k=1024
- 理论分数矩阵：朴素 4.29 GB vs 分块 0.54 GB/块

## 验收 ①：8K 峰值内存对照（CPU · torch profiler 事件时间线）

| 实现 | 实测峰值 | 与朴素版之比 |
|:---|---:|---:|
| 朴素全矩阵 | 8.66 GB | 100% |
| 分块 online-softmax | 344 MB | **4.0%** |

- 阈值 <33.3%：✅ 达标（朴素版的巨物是 scores+softmax 两份 4.3 GB；分块版任何时刻只持有一个 67 MB 的块）

## 验收 ②：分块版 vs 朴素版 allclose（fp32 atol=1e-4）

- CPU：max_abs_diff = 4.694e-07，✅
- MPS：max_abs_diff = 4.992e-07，✅

## 验收 ③：8K 延迟对照（MPS · fp32 · 3 次取中位数）

| 实现 | 中位延迟 | 相对 SDPA |
|:---|---:|---:|
| 朴素全矩阵 | 167 ms | 1.4× |
| 分块教学版 | 286 ms | 2.4× |
| torch SDPA（融合内核） | 121 ms | 1.0× |

- 教学版与 SDPA 的差距就是「融合内核」的价值：SDPA 把分块循环压进一个 Metal/CUDA kernel，省掉中间块的显存往返与调度开销。
- 本篇目标是把「为什么省内存、为什么数值等价」写成看得见的代码；生产速度属于融合内核（llama.cpp/MLX/SDPA 已内置）。
## 结论

✅ 全部断言通过
- online softmax 的恒等性：softmax 按行归一化，行可任意分块增量累算，运行最大值重标定保证中途不溢出、结果与全矩阵版本数值等价。
