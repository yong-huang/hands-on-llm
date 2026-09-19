# 04 · GEMM 优化：访存模式决定一切

> 矩阵乘（GEMM）是大模型算力的代名词——训练与推理的算力消耗 90% 以上是它。
> 本实验用四种实现做同一道 1024³ 矩阵乘：朴素三重循环比 CPU BLAS 慢 2 万倍，
> **GPU 朴素广播版比 CPU BLAS 还慢**，分块内核快 110 倍——"上了 GPU 不等于
> 快"，访存模式决定一切。

## 1. 为什么需要它

- **GEMM 是 LLM 算力的代名词**：Transformer 前向的耗时大头（实验 05 的
  热点表为证），它的性能模型是所有推理优化的地基；
- **tiling 是 GPU 性能优化的第一性原理**：理解"为什么分块"，才能理解
  mx.matmul / cuBLAS / FlashAttention 的共同内核；
- **实验 04 有一道反直觉的题眼**：GPU 朴素版比 CPU BLAS 还慢——为什么？

## 2. 总览：核心机制一图看懂

![GEMM 四种实现](images/gemm-compare.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/infra/04_gemm_tiling/images/gemm-compare.html)
> （或本地打开 [`images/gemm-compare.html`](images/gemm-compare.html)）。

**怎么看这张图**：同一道矩阵乘的四种实现——朴素三重循环（0.01 GFLOPS）→
CPU BLAS（238）→ GPU 无分块广播（21.6）→ GPU 分块内核（2371）。最后一步
的 110 倍提升，全部来自访存模式的改变。

**心智模型一句话**：计算快到可以忽略时，性能 = 访存模式的效率。

## 3. 快速开始

```bash
cd infra/04_gemm_tiling
./gemm.sh            # 默认 all：四种实现对比（约 3 分钟）
./gemm.sh observe    # 幂等重跑
./gemm.sh clean      # 清 tmp/
```

产物写入 `results/gemm_card.md`。

## 4. 核心概念

### 4.1 实验卡（真实数据）

| 实现 | 耗时 (ms) | 吞吐 (GFLOPS) |
|---|---|---|
| CPU BLAS 256³（对照） | 0.14 | 238.1 |
| 朴素三重循环（同尺寸） | 2613.99 | 0.01 |
| GPU 朴素广播(无分块) | 99.22 | 21.6 |
| GPU mx.matmul(分块内核) | 0.91 | 2371.1 |

三个数量级的教训：
1. **朴素循环比 BLAS 慢 2 万倍**：每步乘加都重新从内存取数；
2. **GPU 朴素版比 CPU BLAS 还慢**：无分块的中间张量 512³ fp32 = 512MB，
   被带宽掐死——"上了 GPU"不解决访存问题；
3. **分块内核 2371 GFLOPS**：一次取数做满一整块乘加，计算/访存比陡增。

### 4.2 tiling 为什么有效

朴素实现的每个乘加都要从内存重新读 a[i][t] 和 b[t][j]；分块后，把
A 的一块（如 64×64）和 B 的一块一次性装进离计算单元最近的存储（CPU 的
L2/GPU 的共享内存），在这块数据被换出之前做满一整块的乘加——**内存
流量下降一个 block_size 倍数**。

### 4.3 正确性口径

GPU fp32 矩阵乘与 CPU BLAS 的最大误差 0.0565——与归约实验（03）同理：
累加顺序不同导致浮点差异。1024 个数累加的 fp32 误差在这个量级是正常的，
判定用 `allclose` 的相对容差。

## 5. YAML 关键字段

`configs/gemm.yaml`：

```yaml
naive_size: 256    # 朴素三重循环的尺寸上限：再大是小时级（这就是它的上限证明）
gemm_size: 1024    # GPU 版尺寸：清单验收线 1024×1024
reps: 5            # 取最优：避免系统噪声低估
```

**坑清单**：
- **MLX 惰性求值**：不 `mx.eval(out)` 的 GPU 计算耗时是 0.00ms——假数据
  （实测踩过，第一版实验卡的 GPU 行全是 0）；
- 朴素循环放 `demo_gemm.py` 的纯 Python 三重循环里，256³ 就要 2.6 秒——
  它存在的意义就是被对比。

## 6. 文件结构

```
infra/04_gemm_tiling/
├── README.md                        # 本文件
├── gemm.sh                          # 主演示脚本（apply|observe|clean|all）
├── demo_gemm.py                     # 四种实现 + GFLOPS 实验卡
├── configs/
│   └── gemm.yaml                    # 尺寸与重复次数（声明式）
├── images/
│   ├── gemm-compare.dataflow.json   # 图源（Typed JSON IR）
│   ├── gemm-compare.html            # 交互版数据流图
│   └── gemm-compare.svg             # 双主题矢量版（README 内嵌）
└── （结果写往 results/gemm_card.md）
```

## 7. 深入要点

**Q1：为什么 GPU 朴素广播版比 CPU BLAS 还慢？**
广播版为每个输出元素生成 N 份中间乘积（512³ fp32 = 512MB 中间张量），
读写流量是输入的数百倍。CPU BLAS 虽然也朴素，但缓存行恰好能装下小规模
数据的整行。**访存模式错了，任何硬件都救不了**。

**Q2：mx.matmul 的 2371 GFLOPS 到顶了吗？**
远没有。它等效 fp32 精度下的 ~1.2 TFLOPS，而 Metal 的理论峰值是它的数倍
（cuBLAS 在 H100 上 fp32 可达 50+ TFLOPS）。差距来自 kernel 调优程度——
Apple 的 Accelerate/MPS 内核还有优化空间，这本身就是 AI Infra 的职业空间。

**Q3：tiling 与实验 03 归约的关系？**
同一件事的两面：都为了让"离计算单元最近的存储"（寄存器/共享内存/L2）
在数据被换出前做满计算。归约用树形压平依赖，GEMM 用分块提高复用。

**Q4：LLM 推理里 GEMM 在哪？**
Transformer 前向的 QKV 投影、注意力得分、输出投影、FFN——全部是 GEMM。
实验 05 的 profiler 热点表里 aten::linear/bmm 就是它们的真身。

**Q5：fp32 误差 0.0565 会不会太大？**
1024 个数累加的 fp32 相对误差在 1e-4 量级是正常的（累加顺序不同）。
生产推理用 fp16/bf16 累加或在关键路径用 fp32 累加，由框架和硬件决定，
应用层无需干预。

## 8. 总结

GEMM 实验给出了本阶段最锋利的一把刀：**计算不是瓶颈，访存才是**——朴素
循环、无分块广播、分块内核的 5 个数量级差距全部源于访存模式。下一实验
用 profiler 在真实 Transformer 上验证这个结论：实验 05：[性能分析](../05_profiler/README.md)。
