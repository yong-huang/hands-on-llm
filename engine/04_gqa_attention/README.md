# 04 · GQA Attention：手写注意力子层，与 transformers eager 逐位对齐

> 注意力是 Transformer 里唯一「token 之间互相看」的算子，也是推理引擎优化的主战场。本篇把 Qwen3 的注意力子层纯 torch 手写成朴素全矩阵版（`minivll/attention.py`）：QKV 投影 → QK-Norm → RoPE → GQA 分组 → causal mask → softmax → 加权求和 → o_proj。端到端对照 transformers eager 路径（eager：显式按「算分数 → 遮未来 → 归一」三步执行、不做内核融合（把多步计算合并成单个底层算子的优化）的参照实现），最大绝对差 **0.000e+00**，并验证 decode 单步（带 KV 过去）与 prefill 对应行自洽。

## Background

实验 03 把每层里的「每 token 独算」部分（归一化、旋转、门控）逐位对齐了，但模型真正「理解上下文」的能力不在那里——在注意力：每个位置的 q 向量去和所有位置的 k 向量算相似度，再按相似度加权汇聚 v 向量。跳过注意力直接拼 28 层，模型只会输出无意义的噪声。

手写注意力有两个声名在外的难点。一是维度：Qwen3 的 Q 投影输出是 16 头 × head_dim 128 = 2048 维，而 hidden 只有 1024——「头维度 × 头数 ≠ hidden」这个坑踩一次就是 reshape 错乱、权重形状炸裂。

二是 GQA（Grouped-Query Attention，分组查询注意力）：16 个 Q 头共享 8 个 KV 头，分组规则错一点点，输出就是另一种模型。

对照方法与实验 03 同源：同一份第 0 层真实权重灌进两边的注意力模块，同一输入、4D 加性因果 mask（形状 [1, 1, q_len, k_len]：批量维与头维各占 1，是 transformers 的约定形状），比输出。这次连参照都不用加载 28 层全模型——单层的注意力模块就能独立对照。

## What

`Attention` 类的组装顺序（每一步都对应一处会被对照钉死的实现细节）：

1. **投影与分头**：`x @ W.T` 后 `view(seq, 头数, head_dim)`——q 是 16 头，k/v 只有 8 头；
2. **QK-Norm**：q/k 各过一次 RMSNorm（实验 03 的类直接复用），顺序在 RoPE **之前**；
3. **RoPE 旋转**：实验 03 的 RoPE 类原样接入；
4. **GQA repeat**：把 8 个 KV 头各复制 2 份对齐 16 个 Q 头（相邻 Q 头共享同一 KV）；
5. **score → mask → softmax → 汇聚**：`q·kᵀ/√head_dim`，未来位置加 -∞，softmax（把一排分数按指数归一成总和为 1 的权重）固定 fp32，再对 v 加权求和、拼回 hidden、过 o_proj。

可以把 GQA 想象成一间 16 座的教室只配了 8 个助教，每两个学生共用一位；但和随机结对不同的是，共享必须按「相邻两座」分组——分组错了，等于给模型换了一套没人训练过的连接方式，输出立刻对不上参照。

| 部件 | 权重 | 形状（本模型） |
|---|---|---|
| Q 投影 | wq | [2048, 1024]（16 头 × 128）|
| K/V 投影 | wk, wv | [1024, 1024]（8 头 × 128）|
| o_proj | wo | [1024, 2048]（消费拼回后的 2048）|

![Attention 数据流](images/gqa-attention.dataflow.svg)

> 🌐 **交互版**：本地打开 [`images/gqa-attention.dataflow.html`](images/gqa-attention.dataflow.html)。从左到右是 x 进注意力子层的完整流水，QK-Norm 与 RoPE 两个实验 03 的积木以浅色节点出现，GQA 分叉处是本篇新主角。

## When to Use

典型场景：

- **实验 05 组装 28 层**：`Attention` 是 `Qwen3ForCausalLM` 手写版的注意力件，端到端 logits 对不上时，本篇的对照脚本用来单独审它；
- **读懂推理优化**：PagedAttention（实验 11）、FlashAttention（实验 09）改的都是本篇朴素版的不同侧面——内存布局或分块方式，「算什么」没变，先有朴素版才有改动基准；
- **跨引擎读码**：llama.cpp 的 `build_attn`、vLLM 的 attention backend，核心五步与本篇一一对应。

何时不用：需要跑实际负载时——朴素版每步生成整行重算，无 KV cache 管理（实验 07 的事），性能差几个量级；本篇只负责把「对」钉死。

| 实现路线 | 改什么 | 本系列位置 |
|---|---|---|
| 朴素全矩阵（本篇） | 无——正确性基准 | 实验 04 |
| + KV cache | 只算新 token 的 k/v，旧的不动 | 实验 07 |
| 分块 attention | scores 分块算，省峰值内存 | 实验 09 |
| PagedAttention | KV 内存按块管理 | 实验 11 |

## Quick Start

前置：实验 01 的环境与 Qwen3-0.6B 权重；`transformers` 仅由对照脚本使用（引擎模块不依赖）。若本机没有权重，apply 会先经 ModelScope 自动下载（需网络）。

```bash
cd engine/04_gqa_attention
./gqa_attention.sh            # 默认 all：三项对照 + 报告落盘仓库根 results/
./gqa_attention.sh observe    # 重跑对照（秒级）
./gqa_attention.sh clean      # 删除报告
```

真实输出（apply 阶段，节选自仓库根的落盘报告 `results/engine_04_attention_card.md`；报告的 `##` 小节标题在引文中改写为【】，防止与本文目录混淆，`……（中略）……` 为裁剪标记）：

```
# engine 04 · GQA Attention 对照报告（手写 naive vs transformers eager，fp32 atol=1e-4）

- 结构：hidden 1024，16 Q 头 / 8 KV 头（GQA 1:2），head_dim 128，rope_theta 1000000
- 参照：transformers Qwen3Attention（eager 路径，第 0 层真实权重，4D 加性因果 mask）

【验收 ②：投影维度 reshape 单测】

| 断言 | 结果 | 实际 |
|:---|:---:|:---|
| q_proj 权重 [nh*hd, hidden] | ✅ | (2048, 1024) |
| nh*hd ≠ hidden（坑就在这） | ✅ | 16×128=2048 vs 1024 |
| o_proj 消费 [.., nh*hd] | ✅ | (1024, 2048) |
| k/v_proj 权重 [nkv*hd, hidden] | ✅ | (1024, 1024) |

……（中略：验收 ① 端到端对照与验收 ③ decode 自洽两节，全文见报告）……

【结论】

✅ 全部断言通过
- prefill vs HF 为 0.000e+00（同权重同输入同算式）；decode 自洽为 ~1e-5 量级，来源是「12 键带 mask 求和」与「9 键直接求和」的浮点顺序差，1e-4 阈值内
- 以上均为 fp32 CPU
```

验证方法：`observe` 秒级复现全部 ✅。诚实预期：验收 ① 是 0.000e+00（同权重同输入同算式），验收 ③ 的自洽差 ~1e-5 不是误差隐患——它是「带 mask 对 12 键求和」与「直接对 9 键求和」的浮点顺序差，量级远低于 1e-4 阈值。

## How It Works

### 维度坑：2048 从哪来，到哪去

hidden 1024 是「每一层进出的通道宽度」，注意力头内部另有自己的工作宽度 head_dim=128，两者只通过投影矩阵相连：q_proj 把 1024 拉升到 16×128=2048，o_proj 再从 2048 压回 1024。

单测把这条链逐环断言（报告验收 ② 表）：任何一环 shape 想当然（比如以为 q_proj 是 [1024, 1024]），权重加载当场就炸——这正是实验 01 期望清单「从 config 推算」的用意。

### GQA：8 个 KV 头怎么服务 16 个 Q 头

`repeat_kv` 用 `repeat_interleave(2, dim=1)` 把 [seq, 8, 128] 变成 [seq, 16, 128]：顺序是 [k0,k0,k1,k1,…]，即第 0、1 号 Q 头共享 k0。

为什么是 interleave 而不是 repeat？因为 HF 的分组约定就是相邻共享——对照 0.000e+00 同时验证了这一点：分组错的话，q·kᵀ 的每一项都换了搭档，输出必然对不上。

KV 头减半的直接收益是 K/V 投影参数与 KV cache 内存都省一半（Qwen3-4B 是 32Q/8KV，省 4 倍）——这是实验 09 KV cache 账本里 GQA 项的来源。

### causal mask：让第 i 个 token 看不见未来

训练与 prefill 都要求因果性：位置 i 的 q 只能对位置 ≤ i 的 k 打分。实现用加性 mask——未来位置加 -∞，softmax 后权重精确为 0。

与「算完再置零」等价，但省掉无效分数的计算吗？恰恰不省——朴素版全矩阵照算，只是 softmax 前遮掉，这正是它「朴素」的部分（实验 09 的分块法才真正跳过无效块）。

### decode 自洽：KV 增量的两条性质

验收 ③ 验证两件事：prefill 8 token 得到的 K/V，与全量 12 token prefill 的前 8 行**完全相同**（0.000e+00）——旧 K/V 不因新 token 而变。

带上这 8 行 KV 单步 decode 第 9 个 token，输出与全量 prefill 的第 9 行一致（~1e-5，浮点顺序差）。

这两条就是 KV cache 的全部正确性依据：实验 07 的缓存管理器只要保证「拼接顺序正确」，注意力层无需任何改动。

### 对照参照怎么搭：不加载全模型

`Qwen3Attention(config, layer_idx=0)` 可以独立实例化，手工灌入 safetensors 里第 0 层的 6 个权重（实验 01 的映射表再次兑现），配 `Qwen3RotaryEmbedding` 提供 cos/sin、一个 4D 加性 mask 模拟模型的 causal 约束。

两个坑已实测：transformers 4.57.6 起（含本机当前 5.17.0）构造函数吃 `config` 对象；`config._attn_implementation` 要显式设 `"eager"`，否则走 SDPA 内核，与朴素实现就不是「同算式」了。

## Pitfalls & Q&A

真实踩过的坑：

- **mask 构造的全局位置**：带 KV 过去时，新块的因果边界是「全局位置 ≤ past+i」而不是块内下标——写错会让 decode 能看见未来或看不见过去；本实现把 keys 的下标统一对齐全量序列；
- **解包笔误**：`d3, ok3 = diff(...), None` 把元组赋给了 d3、ok3 拿到 None，后续 `ok3[1]` 直接 TypeError——首跑即炸，改为正常解包；
- **`view` 与 `reshape` 之争**：投影后张量连续，`view` 足够；但若未来在中间插了转置，`view` 会报错而 `reshape` 会静默拷贝——引擎里保留 `view`，让不连续当场暴露。

**Q1：为什么参照用 eager 而不是 SDPA？** eager 是显式的「scores → mask → softmax」三步，与朴素实现算式同构，逐位可比；SDPA 是融合内核，内部分块与数值顺序不同——逐位一致不再成立（差异量级取决于内核实现，本系列未实测 SDPA 对照）。

且失去「钉死每一步」的能力。教学基准要的是可解释的同构，不是快。

**Q2：einsum 里 `qhd,khd->hqk` 为什么把头维提前？** 多头并行：把 [nh, q_len, k_len] 放在一起，softmax 沿最后一维（k）做，各头互不干扰。等价写法是给每个头循环——结果相同，但 einsum 一次完成，也强迫实现者想清三个维度各是什么。

**Q3：0.000e+00 说明什么、不说明什么？** 说明在 fp32、同权重、同输入、同算式下，两个实现是同一函数——投影、归一化顺序、分组、mask、scaling 全对。

它不说明性能（朴素版毫无优化）、不说明 bf16 下也对（精度问题实验 01 已交代）、不说明分块实现也对（那是实验 09 的新实现，需另立对照）。

**Q4：GQA 分组为什么是「相邻共享」而不是「隔位共享」？** 这是模型训练时就定死的连接方式——预训练时 Q 头 0/1 的梯度都流回 KV 头 0，权重学到的是这套分工。推理端换成别的分组等于把训练好的线路重接，输出必然与参照不符。对照脚本存在的意义就是守住这类「约定」。
