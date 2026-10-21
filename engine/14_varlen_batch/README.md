# 14 · Varlen 批前向：8 条不同长度序列，一次 forward

> 批量 decode 的收益来自「权重读取一次服务 B 个请求」——decode 是访存受限的，批越大每 token 摊到的权重搬运越薄。本篇交付 `minivll/model_runner.py`：把 B 条**不同长度**序列拼成一次 padding-free 前向，实测批 8 decode 耗时只有串行的 **10.8%**（阈值 <50%），fp32 下批/逐条 teacher-forced 逐位一致（**48/48 argmax 一致**）。

## Background

实验 13 的调度器决定了「批里是谁」，但批怎么算还是空白：逐条 forward 一次只服务一个请求，8 个并发请求要过 8 遍模型——每遍都把 1.2 GB 权重从显存读一遍。decode 阶段是访存受限的（每生成 1 个 token 都要读全部权重），批 8 的理想耗时应该接近单请求而不是 8 倍。

把不同长度的序列拼成一批有两个障碍。其一，算子层面：注意力让每行「看」的对象不同——解法是把 B 条序列的 K 沿序列维拼接，用**块对角掩码**让每行只看自己那段的 key（段间 -inf）。

其二，工程层面：批路径与逐条路径的 GEMM 形状不同，fp32 累积顺序不同，「正确」的判定口径需要从逐位一致调整为数值等价——本篇把这条边界第一次量了出来。

## What

`ModelRunner` 两个公开方法，共用一个 `_varlen_forward`：

- **prefill_batch**：B 条不同长度 prompt 拼接（Σn 行）→ 段间 -inf、段内因果的块对角掩码 → 每段 K/V 落各自的缓存 → 每序列返回末行 logits；
- **decode_batch**：B 个新 token（每序列 1 行）→ K 用各缓存的全部历史 + 各自新 key → 掩码行 b 看自己的历史段 + 自己的新 key → 批量前进一 token。

可以把 varlen 想象成拼桌吃饭：8 桌客人拼成一张长桌（一次前向），每桌只聊自己的话题（块对角掩码保证互不干扰）——但和物理拼桌不同的是，这里没有任何「隔板」损耗：掩码的 -inf 让别桌的权重在 softmax 里恰好为零，数学上与分桌完全等价。

| 路径 | 一次 forward 的行数 | keys |
|---|---|---|
| prefill_batch | Σ prompt 长度 | 批内新 token（段间 -inf、段内因果） |
| decode_batch | B（每序列 1 行） | 各缓存历史 + 各自新 key |

![varlen 批前向数据流](images/varlen-batch.dataflow.svg)

> 🌐 **交互版**：本地打开 [`images/varlen-batch.dataflow.html`](images/varlen-batch.dataflow.html)。请求 ids 按 cu_seqlens 切段进同一前向，QK-Norm/RoPE 沿用实验 03/05 的实现，分段 K/V 落回各自缓存。

## When to Use

典型场景：

- **实验 15 的 AsyncEngine 计算核**：调度器（13）每步给出的 running 列表，由 decode_batch 一次算完——API 服务的吞吐直接来自这里；
- **prefill 合批**：多个请求同时到达时，prefill_batch 把它们的 prompt 一次算完（GPU 上长 prefill 高度并行，合批几乎免费）；
- **离线批量处理**：对一批独立文本做 embedding/生成，varlen 是标准的 padding-free 方案。

何时不用：单请求（批 1 退化为逐条）；或序列长度极度悬殊时——拼接 attention 的 key 数 = Σ长度，最长序列会拉长所有 query 行的分数计算（vLLM 用 flash-attn varlen kernel 按块跳过解决）。

| 方案 | 一次 forward 服务 | key 数 |
|---|---|---|
| 逐条 × B | 1 | 各自 L |
| padding 对齐批 | B（补 pad） | B × max(L)（pad 被掩码挡住但参与计算）|
| **varlen 拼接（本篇）** | **B** | **Σ L（无 pad）** |

## Quick Start

前置：实验 05 的环境与 Qwen3-0.6B 权重（QwenTokenizer 封装层懒加载 transformers）。若本机没有权重，apply 会先经 ModelScope 自动下载（需网络）。

```bash
cd engine/14_varlen_batch
./varlen_batch.sh            # 默认 all：fp32 正确性 + MPS 吞吐（约 1 分钟）
./varlen_batch.sh observe    # 重跑断言
./varlen_batch.sh clean      # 删除报告
```

真实输出（apply 阶段，节选自仓库根的落盘报告 `results/engine_14_varlen_card.md`；报告的 `##` 小节标题在引文中改写为【】，`……（中略）……` 为裁剪标记）：

```
# engine 14 · Varlen 批前向报告（padding-free · 8 序列一次 forward）

- 序列长度：[20, 14, 26, 14, 30, 15, 18, 14]（Σ = 151，自然长度非对齐）

【验收 ①a：批 prefill vs 逐条 prefill（fp32，批/逐条形状不同）】

- 8 条不同长度（自然长度，非对齐）：末行 logits max diff = 1.011e-04，
阈值 ≤5e-4，✅ 数值等价

……（中略：验收 ①b 的逐步 diff 与 argmax 一致率、全文见报告）……

【验收 ②：批 8 decode 单步耗时（MPS bf16 · 9 次取中位）】

| 实现 | 中位耗时 | 相对「串行 8 次」 |
|:---|---:|---:|
| 逐条 × 8（朴素路径） | 382.5 ms | 100% |
| **批 8 一次前向** | 41.4 ms | **10.8%** |

- 阈值 <50%（批吞吐 ≥2×）：✅ 达标

【结论】

✅ 全部断言通过
```

验证方法：`observe` 重跑全部 ✅（数值在噪声地板内稳定）。诚实预期：

- 批/逐条形状不同，fp32 差异 ~1e-4（28 层 GEMM 形状累积），断言阈值 5e-4 而非逐位一致——同形状路径（exp04/05/11）是逐位一致，跨形状路径不是；
- 「teacher-forced 6 步」两边喂同一 token 轨迹断言每步数值等价；若放开喂各自 argmax，链式分岐会出现（1e-4 噪声在近平局翻转后放大）——那是贪心的属性，不是批处理的错误。

## How It Works

### 块对角掩码：拼接序列的注意力等价性

把 B 条序列的 K 沿序列维拼成 K_cat，query 行（属于序列 s）只允许看 s 段的列：scores + mask，非本段 = finfo.min，softmax 后恰为零。

段内因果用三角掩码（prefill）或「历史全可见」（decode）。数学上：每行的 softmax 是按行归一化的，别段列的权重为零等价于那些列不存在——这与实验 09 的 online softmax 是同一个「按行可分解」性质的两处应用。

### 分段缓存更新：cu_seqlens 切片

投影出的 K/V 是整批拼接的 [1, nkv, Σn, hd]，按 cu_seqlens 切片落回各请求自己的缓存（`cache.update(i, k[:, :, cu[b]:cu[b+1]], ...)`）。

注意 KVCache.update 是**替换语义**（实验 07 教训）：decode 步传入的全量 = cat(历史 gather，新段)——先 gather 再拼接再替换。

### 提取 bug：argmax 恒为 0 的教训

首跑批 decode 全部输出 token 0，而逐步 logits diff 只有 ~8e-05——数值等价却 argmax 全错，问题必然在提取。

真相：logits 形状是 [1, B, vocab]（decode 步没有位置维），提取写成 `logits[0, b, -1]` 的 `-1` 落在 vocab 维上取了标量，`argmax()` 对标量恒返回 0。

修为 `logits[0, b].argmax()`。教训：**形状里多出来的维会让「看似无害」的索引变成静默 bug**，argmax 恒定是它的指纹。

### 数值口径：同形状逐位一致，跨形状数值等价

同形状路径（exp04/05/11 的对照）逐位一致；批/逐条 GEMM 形状不同，fp32 累积顺序不同，28 层后末行 diff 实测 1.011e-04——恰在「数值等价」的量级。断言口径据此定为 5e-4。

并在 ①b 用 teacher-forced（两边喂同一 token 轨迹）隔离链式放大：每步 diff 8e-05~1.3e-04 稳定，48/48 argmax 一致；若放开各喂各的 argmax，链式分岐会出现——那是贪心的属性。

## Pitfalls & Q&A

真实踩过的坑：

- **argmax 恒为 0**（本篇最隐蔽的 bug）：`logits[0, b, -1]` 在 decode 形状下取到标量——数值 diff 只有 8e-05 与「argmax 全错」并存，说明错在提取不在计算。凡 argmax 恒定，先查索引维度；
- **GQA repeat 遗漏**：拼接 K/V 是 8 头（nkv），直接与 16 头 q 做 matmul 报维度错——`repeat_kv(kcat, n_rep)` 补齐（与 attention.py 同款）；
- **teacher-forced 的喂入错位**：把嵌套 tokens 列表整个传给 decode_batch（每行 token 数随步数增长），形状与语义双重错误——每行只喂最后一个 token；
- **warmup 缺失**：MPS 首调含内核编译，第一次 prefill 慢一个量级——计时前先跑一遍预热。

**Q1：批 attention 的 key 为什么不含新 token 自己？** 自注意力的 query 需要与自己的 key 做点积（因果包含自身），decode 步的新 token 的 K 必须在 keys 里——首跑漏掉它导致输出全错（argmax 恒 0）。

prefill 路径新 token 的 K 天然在批内 ✓。

**Q2：varlen 与 PagedAttention（实验 11）什么关系？** 互补的两层：分页管「KV 存储在物理块里」（内存布局），varlen 管「多请求拼一次前向」（计算组织）。

vLLM 两者都有：paged KV + varlen flash kernel。本篇的 decode_batch 在读取侧 gather（教学简化）——接入真实 paged kernel 是后续工程。

**Q3：批 8 只有 10.8%，为什么不是理论上的 12.5%（1/8）？** 43ms 里除权重读取外还有：注意力对 ΣL=151 个 key 的计算（8 倍于单请求）、Python 循环与 kernel 启动开销。

序列越长权重占比越高、越接近 1/8 极限。

prefill 合批的收益逻辑同理（GPU 并行使长 prefill 合批几乎免费）。

**Q4：fp32 差 1e-4 会影响实验 15 的输出质量吗？** 不会超过 bf16 推理本身的噪声（实验 01：bf16 相对误差 ~2e-3，比跨形状 fp32 差异大 20 倍）。

用户感知的「同一请求不同回答」主要来自采样随机性——固定种子的连续批处理与逐条在单步层面一致率 48/48，链式分歧只在近平局。
