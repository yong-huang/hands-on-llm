# 09 · 分块 Attention：online softmax 把 8K 分数矩阵从 8.66 GB 压到 344 MB

> 注意力是长上下文的内存杀手：朴素实现的分数矩阵随长度平方增长，8K 上下文、16 头、fp32 就是 8.66 GB 峰值。本篇把 FlashAttention 的核心思想写成看得见的 PyTorch 代码（`minivll/flash_attn.py`）——按块计算分数、用运行最大值增量重标定（online softmax）——实测峰值 **344 MB（朴素版的 4.0%）**，输出与朴素版 allclose（差异 ~5e-07），并给出与 torch SDPA 的延迟对照表。

## Background

实验 04 的注意力是「朴素全矩阵」：先把全部 `seq × seq` 的分数算出来、遮掉未来、再整行 softmax。

上下文短时无事，但分数矩阵随长度**平方**增长——8192 token、16 头、fp32 的分数矩阵是 4.29 GB，softmax 还要再造一份同大的，峰值 8.66 GB。128K 上下文则直接不可计算（1.1 TB）。

融合内核（fused kernel，把多步计算合并进单个 GPU kernel 的实现，如 FlashAttention）的解法不是「更快地算大矩阵」，而是**根本不物化它**（物化＝真的把整块矩阵算出来、写进内存）：softmax 的归一化按「行」进行，一行分数可以切成任意多块、增量地累算。

每块用「当前运行最大值」重标定已累积的部分，这个技巧名为 online softmax，它把峰值内存从平方级压到线性级。

inference 线实验 07/08（llama.cpp 与 MLX server 的长上下文实测）背后都有这个机制；本篇把它从融合内核里拆出来，用纯 PyTorch 循环写一遍，让「为什么省内存」可以被逐行阅读、用 profiler（性能剖析工具）实测。

## What

`flash_attn.py` 两个实现，数学上恒等：

- **naive_attention**：全矩阵参照。三步——`scores = q@kᵀ`、整行 softmax、加权求和 v。它的存在意义是当「慢而正确」的基准；
- **flash_attention_blockwise**：外层扫 query 块（1024 行），内层扫 key/value 块。每个 query 块维护三个运行量：行最大值 `m`（指数防溢出的锚）、行和 `l`（分母）、加权累积 `acc`（分子）。新块的 max 更大时，旧的 `l` 和 `acc` 整体乘 `exp(m_old − m_new)` 重标定——归一化推迟到最后，中途只保相对正确。

可以把 online softmax 想象成「边收卷子边累计总分」：每收到一批卷子，先更新最高分，再把之前累计的总分按新旧最高分的比例折算——但和收完再算不同的是，你从不需要把所有卷子同时摊在桌上。

类比只借「增量折算」这一层：softmax 真实算的是指数加权和，不是算术平均分。

| 实现 | 峰值额外内存（8K/16头/fp32） | 速度来源 |
|---|---|---|
| naive_attention | 8.66 GB（scores+softmax 两份）| 大矩阵一次算 |
| **flash_attention_blockwise** | **344 MB**（一块 67 MB ×2）| 内存省、循环开销大 |
| torch SDPA（PyTorch 内置的缩放点积注意力） | 线性（融合内核） | 分块循环压进单 kernel |

![分块 attention 数据流](images/flash-attn.dataflow.svg)

> 🌐 **交互版**：本地打开 [`images/flash-attn.dataflow.html`](images/flash-attn.dataflow.html)。左列是朴素版的一步式大矩阵，右列是分块版的 q 块外循环 + k 块内循环与三个运行量。

## When to Use

典型场景：

- **读懂生产内核**：llama.cpp 的 flash-attn kernel、MLX 的 `fast_attention`、SDPA 的 mem-efficient 后端，核心都是本篇的 online softmax 循环——读懂教学版再读 kernel，差异只在并行调度；
- **长上下文的可行性判断**：判断「这个长度算不算得动」，第一性问题是分数矩阵的平方账（本篇 ① 的理论行给出算式）；
- **自定义注意力的正确性基准**：改任何注意力变体（滑窗、ALiBi、GQA 组合），朴素版与本篇分块版互为对照。

何时不用：真要速度时直接用 SDPA/融合内核——本篇实测教学版比 SDPA 慢 2.4×（纯 Python 循环 + 无融合），教学目标是机制不是性能。

| 实现路线 | 峰值内存 | 相对速度（本篇实测） |
|---|---|---|
| 朴素全矩阵 | 平方级（8.66 GB @8K） | 1.4× |
| **分块教学版（本篇）** | **线性（344 MB）** | 2.4× |
| SDPA 融合内核 | 线性 | 1.0×（基准） |

## Quick Start

前置：实验 05 的环境即可（本篇不加载模型，只需 torch；独立张量实验）。

```bash
cd engine/09_flash_attn
./flash_attn.sh            # 默认 all：8K 内存对照 + 双设备 allclose + 延迟表（约 1~2 分钟）
./flash_attn.sh observe    # 重跑断言
./flash_attn.sh clean      # 删除报告
```

真实输出（apply 阶段，节选自仓库根的落盘报告 `results/engine_09_flash_attn_card.md`；报告的 `##` 小节标题在引文中改写为【】，`……（中略）……` 为裁剪标记）：

```
# engine 09 · 分块 Attention 报告（FlashAttention 思想教学版）

- 形状：16 头 × seq 8192 × head_dim 128，fp32，block_q=block_k=1024
- 理论分数矩阵：朴素 4.29 GB vs 分块 0.54 GB/块

【验收 ①：8K 峰值内存对照（CPU · torch profiler 事件时间线）】

| 实现 | 实测峰值 | 与朴素版之比 |
|:---|---:|---:|
| 朴素全矩阵 | 8.66 GB | 100% |
| 分块 online-softmax | 344 MB | **4.0%** |

- 阈值 <33.3%：✅ 达标（朴素版的巨物是 scores+softmax 两份 4.3 GB；分块版任何时刻只持有一个 67 MB 的块）

……（中略：验收 ② 的 CPU/MPS diff 数值行，全文见报告）……

【验收 ③：8K 延迟对照（MPS · fp32 · 3 次取中位数）】

| 实现 | 中位延迟 | 相对 SDPA |
|:---|---:|---:|
| 朴素全矩阵 | 167 ms | 1.4× |
| 分块教学版 | 286 ms | 2.4× |
| torch SDPA（融合内核） | 121 ms | 1.0× |

……（中略：验收 ③ 下方两行口径说明，全文见报告）……

【结论】

✅ 全部断言通过
```

验证方法：`observe` 重跑全部 ✅（内存比恒定 <5%，diff 在 1e-7 量级，延迟小幅漂移）。诚实预期：

- 内存对照在 **CPU** 上用 torch profiler 实测——MPS 无公开峰值内存接口；算法收益与设备无关，理论矩阵大小同表列出；
- 教学版延迟**慢于**朴素版也慢于 SDPA——省内存的代价是 Python 循环开销，GPU 上大矩阵一次算反而快；SDPA 融合内核才兼得两者；
- 8K 朴素版 CPU 峰值 ~8.7 GB，64 GB 机器无压力，16 GB 机器请勿照跑 naive 段。

## How It Works

### online softmax：三个运行量一支笔

对每个 query 块，循环中只维护 `m`（已见块的最大分数）、`l`（exp 分数的行和）、`acc`（加权 v 的累积）。新块到来：算块内最大 `m_new`，旧累积乘 `exp(m − m_new)` 折算到新锚点，本块权重 `exp(s − m_new)` 直接累加。

任何时刻，`(acc, l)` 都严格等于「已见所有块的完整 softmax 分子/分母」——这是循环不变量，也是数值等价性的证明核心。你在验收 ② 看到的 ~5e-07 差异，仅来自浮点求和顺序（分块 vs 整行）。

### 内存账：两份 4.3 GB 换一块 67 MB

每 token 的账先放一边，矩阵的账才是主角：朴素版的峰值不是 4.29 GB 而是 8.66 GB——scores 和 softmax 输出同时活着。

分块版任何时刻只有「当前块分数 + 未归一化权重」两个块大小（67 MB ×2），加上三个运行量（~2 MB）。

口算块占比 0.54/4.29≈12.5%，实测只有 4.0%——分母不是单份 4.29 GB 而是双份 8.66 GB（朴素版 scores+softmax 同时活着），profiler 还把输入张量与临时块一并计入两侧。口算的两处近似哪个都修不回真实值，这正是「实测优先于口算」的原因。

### 为什么分块版反而更慢（以及谁解决了它）

朴素版是「一次巨大但高度并行的 GPU matmul」；教学版是「几百次小 matmul 的 Python 循环」，每次循环都有内核启动与调度开销，且中间块要在显存里往返。

FlashAttention 的真正工程贡献是把整个循环**压进一个 GPU kernel**：块驻留在片上内存（SRAM），循环由 kernel 内部完成，既保住线性内存、又拿回融合速度。SDPA 的 121 ms（冻结卡实测）就是这个形态。教学版让循环可见，融合内核让循环消失——两者共享同一套数学。

### 与引擎的关系

实验 04 的朴素注意力（模型内）与本篇 naive 是同一算法。

换装点是把 `Attention.forward` 里 `scores → mask → softmax → 加权 v` 这段（attention.py 的内联部分）替换为 `flash_attention_blockwise`——GQA repeat、RoPE 等前置步骤保持不动。

但 Qwen3-0.6B 的 40K 上限在本系列用不到 8K，且换装会改变算子形状、破坏与 HF 的逐位对齐——生产引擎（llama.cpp/MLX）已在内核层内置 flash-attn，这就是 inference 线实验 12《选型笔记》里它们长上下文表现好的原因之一。

## Pitfalls & Q&A

真实踩过的坑：

- **峰值内存没有直接接口**：MPS 无公开峰值统计，CPU 的 `torch.memory_allocated` 也不给峰值。解法是 torch profiler 的事件时间线——按时间序累积 `self_cpu_memory_usage` 取最大，小规模探针先验证方案（naive 138 MB vs 分块 22 MB，开发期探针实测、未入冻结卡，比例合理）再上 8K；
- **理论值 ≠ 实测值**：口算「块占比 12.5%」，实测 4.0%——profiler 把输入张量、临时块、运行量一并计入，朴素版还有 softmax 的第二份巨物。实测是唯一可信口径；
- **`exp(m − m_new)` 的首块特判**：m 初始为 -inf，`exp(-inf − m_new) = 0` 恰好把空累积正确置零——这是 -inf 初始化的数学巧合而非特判代码，改动初始化时要重推这一步。

**Q1：分块为什么不影响 softmax 的正确性？** softmax 的分母是整行之和、分子是逐元素指数——两者都能按块增量累算，唯一障碍是「先要知道最大值才能算 exp 不溢出」。

online softmax 用运行最大值 + 重标定解决：即使后续块出现更大的 max，之前的累积也能被 `alpha` 一笔折算回来。循环不变量「(acc, l) 恒等于已见块的完整分子分母」是正确性的完整证明。

**Q2：为什么教学版比朴素版还慢，FlashAttention 却比两者都快？** 教学版的分块循环跑在 Python 层：几百次小 matmul 各自有内核启动、调度与显存往返开销。

FlashAttention 把这个循环编译进单个 GPU kernel，块数据驻留片上 SRAM（静态随机存取内存，GPU 芯片内的快速存储），循环不离开芯片——同样省内存，但没有循环开销。教学版与它的差距（286 vs 121 ms）就是「一个 kernel」的价值。

**Q3：block_q=block_k=1024 是最优的吗？** 不是，是教学配置（块 67 MB，数值一目了然）。块越大越接近朴素版（快但费内存），越小越省内存但循环次数越多。

生产 kernel 按 GPU SRAM 容量精调块大小（FA2 论文的主题）。本篇报告的理论行列出了算式，改 block 参数重跑即可自行测绘。

**Q4：因果 mask 在分块版里去哪了？** 本篇为聚焦 online softmax，张量是无 mask 的自注意力教学场景（朴素「全矩阵」同样不含因果，两者可比）。

真实因果分块只需在内循环跳过 `ks > qe` 的块、对角块内加 -inf——FlashAttention kernel 的 `is_causal` 参数即此。加 mask 不改变 online softmax 的机制，属于实验 04 mask 逻辑的平移。
