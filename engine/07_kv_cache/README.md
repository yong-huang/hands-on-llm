# 07 · KV Cache v1 与生成循环：缓存是推理引擎的第一生产力

> 没有缓存的世界里，每生成一个 token 都要把全部历史重算一遍（O(n²) 总量）；KV cache 把它变成每步只算 1 个新 token（O(n)）。本篇交付 `minivll/cache.py`（逐层追加式缓存）与 `minivll/generate.py`（TTFT/TPOT 计时的生成循环）：fp32 下有/无缓存两条路径贪心输出**逐位一致**，CPU 档缓存收益比 **8.5%**（阈值 ≤20% 达标），GPU 档实测 51.3% 并诚实解读。

## Background

实验 05 的引擎每步都在「重新理解整段对话」：生成第 100 个 token 时，前 99 个 token 的 K/V（每个 token 经过注意力时的键与值，注意力打分的依据）被第 12 次重算。

这不是假设的浪费——实验 04 已经证明旧 K/V 永不改变、新 K/V 拼上就能算，那两性质如果不用，就只是论文里的注脚。

代价随长度平方增长：生成 512 个 token，无缓存路径的算量约等于 512 次平均 280 token 的完整前向。inference 线实验 09 **测过**现成引擎的缓存账本（KV 内存随上下文线性膨胀）；本篇亲手实现缓存本体，并把「省了多少时间」第一次变成自己引擎里的实测数字。

实现上还清了一笔概念债：TTFT（Time To First Token，首 token 延迟，主要就是 prefill 整段 prompt 的时间）与 TPOT（Time Per Output Token，每 token 平均解码耗时）从此有了官方定义处——实验 15 的 API 服务直接复用这套计时。

## What

两个新模块，分工明确：

- **`minivll/cache.py`——KVCache**：n_layers 层、每层一对 (k, v) 的存储体，张量布局 `[1, n_kv, seq, head_dim]` 沿 seq 维增长（实验 04 的约定）。内存账本一目了然：每 token = 28 层 × 2(k/v) × 8 头 × 128 维 × 2 字节 = **112 KB**（`KVCache.n_bytes` 实测）——2K 上下文就是 224 MB；
- **`minivll/generate.py`——生成循环**：`generate_cached()`（正路：prefill 建缓存 + decode 增量）与 `generate_nocache()`（对照路：每步全量重算），统一返回 TTFT/TPOT/吞吐的 `GenStats`。

可以把 KV cache 想象成会议纪要：没有它，每个新发言者都要把之前所有发言重听一遍才能接话；有了它，新发言者只说自己的部分、纪要追加一页。但和真纪要不同的是，这份纪要的「页数」就是显存——每 token 112 KB 是实打实的内存账，不是比喻。

| 路径 | 每步算什么 | 总量 | 用途 |
|---|---|---|---|
| generate_cached | 1 个新 token 的 K/V + 注意力 | O(n) | 引擎正路（08-20 全用） |
| generate_nocache | 全部历史的完整前向 | O(n²) | 正确性对照 + 收益基线 |

![生成循环数据流](images/kv-loop.dataflow.svg)

> 🌐 **交互版**：本地打开 [`images/kv-loop.dataflow.html`](images/kv-loop.dataflow.html)。上半是缓存正路（prefill 一次、decode 增量），下半是无缓存对照路（每步全量重算），两路在 fp32 层级对照输出。

## When to Use

典型场景：

- **一切后续实验的地基**：prefix 复用（08）在缓存上叠加前缀命中、分页（11）替换它的内存策略、投机解码（16-17）在它的循环里插验证步——接口从此不变；
- **性能归因**：TPOT 突然变大时，先看缓存路 profile（实验 18），再怀疑模型；
- **容量规划**：112 KB/token 乘以最大上下文就是单请求的 KV 内存下限，并发容量用它除。

何时不用：一次性短问答（几十 token 内缓存与重算差距小）；或者反过来——GPU 上批量长 prefill 场景，缓存收益的重心移向 TTFT 与显存而非每步耗时（本篇 MPS 实测 51.3% 的解读，见 Quick Start）。

| 设备 | 缓存收益比（实测） | 主导因素 |
|---|---|---|
| CPU（128 token） | **8.5%** | 每步全量重算是纯串行浪费 |
| MPS/GPU（512 token） | 51.3% | prefill 高度并行，重算只慢 ~2× |

## Quick Start

前置：实验 05/06 的环境与 Qwen3-0.6B 权重（引擎计算模块不依赖 transformers；QwenTokenizer 封装层懒加载）。若本机没有权重，apply 会先经 ModelScope 自动下载（需网络）。

```bash
cd engine/07_kv_cache
./kv_cache.sh            # 默认 all：fp32 一致性 + MPS 512 计时 + CPU 128 断言档（约 5 分钟）
./kv_cache.sh observe    # 重跑完整断言（约 3 分钟）
./kv_cache.sh clean      # 删除报告
```

真实输出（apply 阶段，节选自仓库根的落盘报告 `results/engine_07_cache_card.md`；报告的 `##` 小节标题在引文中改写为【】，`……（中略）……` 为裁剪标记）：

```
# engine 07 · KV Cache 基线卡（有 cache vs 无 cache 全量重算）

……（中略：模型与 prompt 说明行，全文见报告）……

- KV 内存账本：每 token 28 层 × 2(k/v) × 8 头 × 128 维 × 2B = **112 KB**

【验收 ②：两路 greedy 输出一致（fp32）】

- 自然停止 @ 74 token：✅ 逐位一致
- bf16 下两路会在近平局处分岔（实测 MPS 第 45 步翻转，1e-5 级数值差
被半精度放大）——一致性是数学性质，在 fp32 层级断言；计时才用 bf16。

……（中略：MPS 档 512 token 与 CPU 档 128 token 的两列计时表，全文见报告）……

- 缓存收益比：有 cache / 无 cache = **51.3%**（GPU 实测口径，解读见文末结论）
- 缓存收益比：有 cache / 无 cache = **8.5%**（阈值 ≤20%），✅ 达标

【结论】

✅ 全部断言通过
……（中略：另两条结论 bullet，全文见报告）……
- **GPU 口径的诚实说明**：主档实测 51%，达不到 CPU 世界的 1/5——prefill 在
GPU 上高度并行，全量重算 n 个 token 的耗时远小于 n 倍单步，decode 又受限于
读全部 KV（两路都要读），比例收敛到 ~2×。
```

验证方法：`observe` 重跑应复现 ✅（计时数值允许小幅漂移，比例量级稳定）。诚实预期：

- 一致性断言在 **fp32** 下做出——bf16 下两条路径会在近平局处分岔（实测 MPS 第 45 步翻转），那是半精度数值学不是缓存 bug；
- MPS 档的收益比达不到 CPU 世界的 1/5（原因见引文），1/5 断言挂在 CPU 档；
- 计时前有预热（MPS 首次调用含内核编译，实测会把 TTFT 抬高到 691ms）。

## How It Works

### update 的语义：一个字节都不能多

本篇最贵的一课藏在 `KVCache.update` 的一行签名注释里：它接收的是**本步拼好的全量 K/V**，拼接发生在 `Attention.forward` 内——它知道历史，缓存只负责存储。

首跑版本让 update 再 cat 一次，缓存每步翻倍、内容重复：注意力读到「同一段历史出现两遍」的垃圾，输出立刻分岔（eos@5 vs eos@74），且缓存长度指数膨胀把 TPOT 炸到 238ms。

修复后 CPU TPOT 53.6ms（事故轮独立实测，与基线卡的 49.9ms 分属两轮）、输出与 fp32 对照逐位一致——「谁负责拼接」必须是单点职责。

### 一致性在 fp32 断言，计时在 bf16

两路径算子形状不同（decode 是单 query，重算是整段），浮点累积顺序必然有别：fp32 下差异 ~1e-5、argmax 链完全一致（本篇实测 74 token 逐位相同）；bf16 下这点差异足以在近平局处翻转一个 argmax（实测第 45 步），之后蝴蝶效应。

把一致性放 fp32、计时放 bf16，是「数学性质用精确层级验证、工程数据用生产 dtype 测量」的分工——混在一起要么假绿要么假红。

### GPU 口径：prefill/decode 不对称

CPU 档 8.5% vs MPS 档 51.3%，差距不是测量误差而是架构：CPU 上重算 n 个 token ≈ n 倍单步时间（串行）。

GPU 上 prefill 高度并行，重算 280 个 token 只比解码一步慢 ~2×，且无论缓存与否注意力都要读全部 KV（访存是大头）。

所以 GPU 上缓存的价值重心移向 TTFT（27ms vs 30ms 虽接近，长 prompt 下差距指数拉开）、显存占用与能耗。

这个不对称正是 vLLM（主流开源推理引擎）做 chunked prefill（长 prompt 分块进模型）、做 prefill/decode 分离部署的动机——本篇用一台 Mac 把它量了出来。

### 112 KB/token：缓存的内存账

每 token 的 KV = 层数 × 2 × KV 头数 × head_dim × 字节数。GQA 的省钱效果在这里显形：如果是 16 个 KV 头（MHA），账本翻倍到 224 KB/token。

实验 09 会把这本账与 inference 线的实测对上；实验 11 的 PagedAttention 解决的是「账本按页记账」——本页的 112 KB/token 数字不变。

## Pitfalls & Q&A

真实踩过的坑：

- **缓存双倍拼接**（本篇最贵的一课）：`Attention` 已返回拼接后的全量 K/V，`KVCache.update` 又 cat 一次——缓存每步翻倍，输出分岔且 TPOT 爆炸。修复即改一行语义：update 只存储、拼接单点负责；
- **MPS 首调编译污染计时**：cached 路先跑，TTFT 被内核编译抬高到 691ms（实际 ~27ms）。计时前先跑一次 3-token 预热；
- **自然 eos 让 512 断言落空**：回答 74 token 就停，比较的其实是 74 token 的账。`min_new_tokens` 强制跑满才是真「512 token 生成」；
- **observe 的短档陷阱**：32 token 的 CPU 档比例失真（序列太短，重算相对不亏）——断言档位不能为省时间无限缩短。

**Q1：为什么不用 HF 的 DynamicCache 对照，而要自己写 generate_nocache？** DynamicCache 与本引擎缓存是同一机制，对照它验证的是「缓存 vs 缓存」；`generate_nocache` 是机制的反事实——「如果没有任何缓存会怎样」。

验收①要回答的是后者的代价，前者的对齐已在实验 05 完成（bf16 逐位一致）。

**Q2：TPOT 35ms 距 llama.cpp 还有多远，瓶颈在哪？** 本引擎 TPOT ~29-35ms（MPS），llama.cpp 同模型 ~7-10ms。差距在每步都做的小操作常数：逐层 cat（v1 朴素策略，分页可减）、Python 循环开销、未融合的算子——全部是实验 18 性能工程的清单。

模型计算本身（实验 03-05 已逐位对齐）不是瓶颈。

**Q3：缓存为什么不存 attention 输出，只存 K/V？** 下一步只需要：新 token 的 q 与全部历史的 k/v。历史的 attention 输出已折进 residual 流（逐层传递），重复存它只费内存不省计算；K/V 则是「重算唯一需要的历史状态」——最小充分集合。

验证：`generate_nocache` 不带任何缓存也能算对，说明缓存只是「重算结果的记忆化」。

**Q4：prefix 复用（实验 08）与本篇缓存是什么关系？** 本篇缓存是「单请求内、沿时间追加」；prefix 复用是「跨请求、按前缀共享」——相同 system prompt 的第二个请求直接继承第一份 KV，只算新增部分。数据结构本篇已就位（缓存可复制、可按长度截断），08 加的是命中查找。
