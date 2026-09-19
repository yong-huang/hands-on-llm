# 05 · 性能分析：torch.profiler 解剖 Transformer Block

> 优化前必须先**看见**瓶颈。本实验用 torch.profiler 采样一个 Transformer
> Block 的前向传播（MPS 后端），导出 Chrome trace 并按耗时排出热点算子表
> ——实测数据完美印证了实验 01-04：linear/bmm（GEMM）占大头，
> LayerNorm/softmax 是访存密集型。

## 1. 为什么需要它

- **Profiler 是优化的眼睛**：没有它，"哪里慢"全靠猜；有了它，每个算子的
  耗时、调用次数一目了然；
- **Nsight 是 NVIDIA 专属**，Apple Silicon 的官方等价路径是
  torch.profiler + MPS 后端 + Chrome trace（Perfetto 可视化）；
- **CPU/设备侧时间分离**：瓶颈在计算还是在调度？一张表回答。

## 2. 总览：核心机制一图看懂

![Profiler 分析流程](images/profiler-flow.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/infra/05_profiler/images/profiler-flow.html)
> （或本地打开 [`images/profiler-flow.html`](images/profiler-flow.html)）。

**怎么看这张图**：先预热（kernel 编译挡在窗口外）→ 开窗采样前向 ×5 →
导出 Chrome trace → 热点排序归因。四个环节缺一不可。

**心智模型一句话**：Profiler 把"感觉慢"变成"哪个算子慢了多少微秒"。

## 3. 快速开始

```bash
cd infra/05_profiler
./profiler.sh            # 默认 all：校验 → 采样 → trace → 剖析卡
./profiler.sh observe    # 幂等重跑
./profiler.sh clean      # 清 tmp/
```

产物：`results/profiler_card.md` + Chrome trace JSON（可拖入
chrome://tracing 或 [ui.perfetto.dev](https://ui.perfetto.dev) 可视化）。

## 4. 核心概念

### 4.1 热点算子表（真实数据，MPS 后端，Top 8）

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

逐条归因（全是前四个实验的老朋友）：
- **linear / bmm** = GEMM（实验 04）——占据设备耗时前两名，合情合理；
- **softmax / layer_norm** = 归约 + 访存密集型（实验 03 的归约、01 的
  带宽账本）；
- **copy_** = 内存搬运——统一内存虽免拷贝，算子间的显式搬运仍在。

### 4.2 预热：把 kernel 编译挡在窗口外

首次 MPS 运行触发 kernel 编译与内存池初始化，单次耗时可能是稳态的数十倍。
先跑 3 次预热再开采样窗口——与实验 01 的冒烟、推理系列的基线方法同源。

### 4.3 Chrome trace：时间线的正确打开方式

导出的 JSON 拖入 `chrome://tracing` 或 [Perfetto](https://ui.perfetto.dev)，
能看到 CPU 侧发射与 MPS 侧执行的时间线交错——**CPU 发射太快、MPS 排队
执行**的形态一目了然，这正是"GPU 受限"的视觉证据。

## 5. YAML 关键字段

`configs/profiler.yaml`：

```yaml
d_model: 512       # 标准小模型配置：规模够小跑得快，够大 profile 有信号
seq_len: 512
steps: 5           # 采样窗口内的前向次数：多几次让热点更稳定
top_k: 12          # 热点表行数
```

**坑清单**：
- torch **没有** `ProfilerActivity.MPS` 枚举——用 CPU activity 即可
  （MPS 算子同样被记录），脚本已做优雅回退（实测踩过）；
- 预热不能省：不预热的表会被编译耗时污染；
- `mx.eval` / `torch.mps.synchronize()` 的位置决定计时的真实性
  （实验 04 踩过惰性求值的 0.00ms 假数据）。

## 6. 文件结构

```
infra/05_profiler/
├── README.md                        # 本文件
├── profiler.sh                      # 主演示脚本（apply|observe|clean|all）
├── demo_profiler.py                 # Transformer Block + profiler + 热点表
├── configs/
│   └── profiler.yaml                # 模型配置与采样参数（声明式）
├── images/
│   ├── profiler-flow.workflow.json  # 图源（Typed JSON IR）
│   ├── profiler-flow.html           # 交互版工作流图
│   └── profiler-flow.svg            # 双主题矢量版（README 内嵌）
└── （结果写往 results/profiler_card.md 与 transformer_block_trace.json）
```

## 7. 深入要点

**Q1：为什么 linear 的调用次数是 20？**
Block 有 4 个 linear（QKV 合并 1 + 输出 1 + FFN 2）× 前向 5 次 = 20。
数调用次数可以反推模型结构——profiler 也是理解模型的工具。

**Q2：`aten::where` 和 `isneginf` 是哪来的？**
MultiheadAttention 内部的因果掩码（masked_fill → where）与 isinf 检查。
它们耗时不大，但说明每个算子都有成本——层数 × 序列长度放大后不可忽略。

**Q3：CPU 侧耗时间为什么也被记录？**
kernel 发射、算子调度都在 CPU 上。CPU 侧占比高说明瓶颈在调度——
这是"要不要上 bigger GPU"之前先要回答的问题。

**Q4：Nsight Systems 比 torch.profiler 强在哪？**
Nsight 能看到 GPU kernel 的 SM 占用、warp 状态与功耗——硬件级深度。
torch.profiler + trace 覆盖 80% 的应用层归因需求，且跨平台。

**Q5：这套方法对 MLX 模型也适用吗？**
torch.profiler 只覆盖 torch 算子。MLX 侧用 mx.eval 前后计时 + 分层
拆解（实验 03/04 的方法）——或等 MLX 生态的 profiler 成熟。

## 8. 总结

第一阶段（CUDA/Metal 计算基础）收官：设备认知 → 第一个 Kernel → 归约 →
GEMM → Profiler，五个实验构成完整的"GPU 性能素养"闭环，全部在 Metal 上
真机跑通。下一阶段进入第二阶段：Kubernetes 编排（KWOK 模拟路线）。
