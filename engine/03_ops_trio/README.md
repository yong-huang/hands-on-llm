# 03 · 算子三件套：手写 RMSNorm / RoPE / SwiGLU，与 transformers 逐位对齐

> Transformer 每一层里，注意力之外的计算就三个算子：RMSNorm（归一化）、RoPE（位置编码）、SwiGLU（前馈门控）。本篇把三个算子纯 torch 手写（`minivll/layers.py`），加载 Qwen3-0.6B 的同名权重后与 transformers 对应模块逐一对照——结果全部 **0.000e+00 逐位一致**，并验证 RoPE 的 prefill（整段输入一次前向算完）与 decode（逐 token 生成时的单步前向）两条调用路径自洽。

## Background

要看懂 LLM 在算什么，最直接的路径是把每一层拆开。Qwen3 的一个解码层（decoder layer）只有两大块：注意力子层与前馈子层，配上两处归一化。

注意力本篇先不动（实验 04 的主角），剩下被反复调用的就是三件套：进层先过 RMSNorm，q/k 向量（注意力对每个位置算出的 Query/Key 投影向量，实验 04 展开）按位置旋转（RoPE），前馈块用 SwiGLU 门控。

只看框架文档或图解博客，得到的往往是「大致流程」：知道有归一化，但不知道它内部固定用 fp32（32 位浮点）；知道位置编码「注入位置信息」，但不知道它是逐频率的复数旋转。

等到实验 05 亲手组装 28 层、与 HF（Hugging Face）的 logits（模型对每个候选 token 的打分，softmax 前的原始输出值）对齐时，任何一处算子写错都会让最终输出对不上——届时在 28 层里排查，不如现在在 3 个算子里逐位对齐。

transformers 的对应实现就是现成的「标准答案」：加载同名权重、喂同一输入、比对输出。这个对照方法本身也是本篇的交付物——实验 04、05 的数值验收全部复用它。

## What

三件套各管一件事，合起来覆盖注意力之外的全部计算：

- **RMSNorm**：归一化。可以把 `mean(x²)` 想象成量一下这批数的「平均功率」，再按功率缩回 1——但与 LayerNorm 不同的是它不减均值，只缩放，少一次统计、少一分漂移。
- **RoPE**（旋转位置编码）：把 head_dim 维向量（每个注意力头内部的向量维度，本模型为 128）看成 head_dim/2 个复数，位置 p 对每个复数旋转角度 p·θᵢ（每个复数有自己的频率 θᵢ）。内积因此只看「位置差」——两个 token（模型处理文本的最小单位，如一个字或子词）隔多远，注意力分数就知道。
- **SwiGLU**：门控前馈。`down( silu(gate(x)) ⊙ up(x) )`（silu 是激活函数，silu(z) = z·sigmoid(z)；⊙ 表示逐元素相乘）——gate 决定「放多少」，up 决定「放什么」，down 投影回原维。

| 算子 | 权重 | 出现位置（每层） |
|---|---|---|
| RMSNorm | 1 个向量 | 层首 ×2 + QK-Norm ×2（对 q/k 先各做一次 RMSNorm，Qwen3 特有）|
| RoPE | 无（θᵢ 从 rope_theta 推出）| 注意力内 q/k 各一次 |
| SwiGLU | 3 个矩阵 | 前馈块 |

![算子对照架构](images/ops-trio.architecture.svg)

> 🌐 **交互版**：本地打开 [`images/ops-trio.architecture.html`](images/ops-trio.architecture.html)。左列是手写实现（`minivll/layers.py`），右列是 transformers 参照，中间的同名权重与同种子输入汇入对照器。

## When to Use

典型场景：

- **组装自己的模型**（实验 05）：`Qwen3ForCausalLM` 手写版直接 import 这三类算子，28 层里的非注意力计算全部来自这里；
- **读引擎源码时的对照表**：llama.cpp 的 `rms_norm` / `rope` kernel、vLLM 的 `RMSNorm` custom op，结构与本篇一一对应——手写过一遍再读 CUDA/Metal 版，差异只剩调度；
- **排查生成质量异常**：logits 突然不对时，先跑本篇的对照脚本确认算子层干净，把问题域压缩到注意力或采样。

何时不用：直接调用 API 做应用；对模型做纯服务化改造（属于本系列推理服务主题的实验，见 inference 线）。

| 归一化选型 | 计算量 | 备注 |
|---|---|---|
| LayerNorm | 减均值 + 除标准差 | 早期 GPT/BERT |
| **RMSNorm** | 只除均方根 | Llama/Qwen 现行选择 |
| DeepNorm 等 | 缩放系数变体 | 深层稳定化场景 |

## Quick Start

前置：实验 01 的环境与 Qwen3-0.6B 权重；`transformers` 仅由对照脚本使用（引擎模块不依赖）。若本机没有权重，apply 会先经 ModelScope 自动下载（需网络）；资源或环境报错时，先完成实验 01 的 Quick Start 再回来。

```bash
cd engine/03_ops_trio
./ops_trio.sh            # 默认 all：三算子对照 + RoPE 一致性，报告落盘仓库根 results/
./ops_trio.sh observe    # 重跑对照（秒级，不重训）
./ops_trio.sh clean      # 删除报告
```

真实输出（apply 阶段，节选自仓库根的落盘报告 `results/engine_03_ops_card.md`；报告的 `##` 小节标题在引文中改写为【】，防止与本文目录混淆，`……（中略）……` 为裁剪标记，末行 `[ops_trio_lab] …` 为脚本控制台输出、不在报告文件内）：

```
# engine 03 · 算子三件套对照报告（手写 vs transformers，fp32 atol=1e-5）

- 底座：Qwen3-1024h×28L，head_dim=128，rope_theta=1000000，rms_norm_eps=1e-06
- 对照对象：transformers 加载的 Qwen3 第 0 层模块与 rotary_emb（fp32，CPU）

【验收 ①a：RMSNorm / QK-Norm】

| 用例 | 最大绝对差 | allclose |
|:---|---:|:---:|
| RMSNorm prefill [4,32,h] | 0.000e+00 | ✅ |
| RMSNorm 任意 [8,h] | 0.000e+00 | ✅ |
| QK-Norm（q_norm，head_dim 维）| 0.000e+00 | ✅ |

……（中略：验收 ①b SwiGLU 表（0.000e+00 ✅）、验收 ①c RoPE prefill 对照
   （0.000e+00 ✅），全文见报告）……

【验收 ②：RoPE decode 单步 vs prefill 逐位】

- 16 个位置逐个单步旋转后与 prefill 输出对比：最大绝对差 0.000e+00，✅ 完全一致
- 含义：解码时拿着「当前绝对位置」查同一张 cos/sin 表，结果与整段 prefill 逐位对齐——KV cache 增量更新（实验 07）的正确性前提

【结论】

✅ 全部断言通过
（容差依据：实验 01 精度卡；本对照全部在 fp32 CPU 上进行，1e-5 是「实现正确」级别的阈值）

[ops_trio_lab] ✅ 全部断言通过
```

验证方法：`observe` 秒级复现全部 ✅；数值对照全部为 0.000e+00——同一权重、同一种子、同一算式，任何一次重跑都应逐位相同。

诚实预期：若你在 **bf16**（16 位低精度浮点，实验 01 的主角）下重做对照，最大绝对差会变为 ~1e-2 量级（实验 01 精度卡的预测），不再是 0——fp32 是本对照「实现正确」结论的前提。

## How It Works

下面按三个算子加对照方法共四小节，逐个讲实现要点与验收含义。

### RMSNorm：一条「精度纪律」的诞生

公式只有一行：`y = x / sqrt(mean(x²) + eps) · weight`。实现的关键不在公式，在精度：`mean(x²)` 对一整行（hidden 1024 维）求和，在 bf16 下累加误差会吃掉方差，输出跟着抖。

所以本实现固定内部 fp32（`x.to(torch.float32)` 算完再转回），这与 HF 的 `Qwen3RMSNorm` 完全同款——对照 0.000e+00 就是这条纪律的验收。QK-Norm 不用另写：它就是对每个注意力头的 head_dim 维做 RMSNorm，换一个权重复用同一个类。

### RoPE：一张 cos/sin 表，两条路径

频率只有 head_dim/2 个：θᵢ = theta^(-2i/head_dim)（i = 0..63），高频的 θ 接近 1（转得快、管近距离），低频接近 0（转得慢、管远距离）。

每个位置 p 的角度就是 p·θᵢ——`cos_sin()` 查表得到 [seq, head_dim] 的 cos/sin，用 neox 约定的 `rotate_half`（[x₁,x₂] → [-x₂,x₁]）完成旋转。

prefill 与 decode 不是两套算式，是同一张表的两种问法：prefill 一次问 16 个位置，decode 拿着当前位置标量问一次。

验收 ② 让 16 个位置逐个 decode、与 prefill 输出逐位比——这一自洽性是实验 07 KV cache 增量更新的正确性前提：缓存里的旧位置永不重算，新位置单独算，拼起来必须等于一次性算完整段。

### SwiGLU：门控为什么不是矩阵乘完就完

标准前馈是 `W₂·act(W₁·x)` 两层；SwiGLU 改成三条腿：gate 与 up 各把 hidden 投到 3072 维，`silu(gate(x))` 逐元素地给 `up(x)`「开闸」，down 再投回 1024 维。

参数量与两层版相当，但梯度流更平滑（silu 处处可导且负半轴不硬截断）——这是 Llama 族集体换装的原因。实现里注意 HF 权重存的是 `Linear` 的 [out, in] 布局，手写侧用 `x @ W.T`，别 transpose 错方向。

### 对照方法：三要素同源

「0.000e+00」成立的三个前提：权重同源（从 safetensors——HF 的权重文件格式——按名取出，同一 fp32 张量喂两边，实验 01 的映射表在这里兑现）、输入同源（固定种子的生成器）、算式同源（实现前先读 HF 源码，按同一运算顺序写）。

三者缺一，对照就从「逐位一致」退化为「误差范围内一致」，排查能力随之下降。

## Pitfalls & Q&A

真实踩过的坑：

- **transformers 接口按版本漂移**：`Qwen3MLP` 与 `Qwen3RotaryEmbedding` 自 4.57.6 起（含本机当前 5.17.0）构造函数吃 `config` 对象，旧教程的 `(hidden_size, intermediate_size)` 签名直接 TypeError；`rotary_emb` 的 `position_ids` 还必须是 `[batch, seq]` 二维。解法：`inspect.signature` 现查现用，不照抄网帖；
- **fp32 内部计算写在类里而不是实验里**：若等对照失败再补精度，排查面是「算式 vs 精度」两个维度；先把纪律固化进 `layers.py`，对照失败就只剩算式一个嫌疑；
- **生成器复用要显式**：多个输入共用一个 `torch.Generator(seed)`，每次 `randn` 都推进内部状态——想复现同组输入，必须按相同顺序调用，这也是 observe 能秒级复现的原因。

**Q1：对照结果是 0.000e+00，是不是「照抄 HF」了？** 算式相同（RMSNorm 的 rsqrt 式——即 1/sqrt、RoPE 的 neox 约定、SwiGLU 的三段式都是模型定义的一部分，不是 HF 的私有设计），实现是独立写的。

逐位一致来自「同权重 + 同输入 + 同算式顺序」三个同源条件，恰恰说明实现与参照**都**忠实于模型定义。若照抄 API 内部优化（如 SDPA——torch 的融合注意力实现、fused kernel——多步算术合并的 GPU 核函数），逐位一致反而难成立。

**Q2：为什么 RoPE 要验证 decode 与 prefill 一致，而不是直接对照 HF？** HF 的对照（验收 ①c）只证明「整段算是对的」；decode 单步是推理引擎自己引入的调用形状（HF 推理也走 prefill 路径），没有现成参照——它的「标准答案」就是 prefill 的对应位置。

这是「自洽性验收」：两条路径出同一答案，才敢在 KV cache 里只算增量。

**Q3：rope_theta=1000000 怎么影响模型？** 它是频率的底数：越大，低频 θᵢ 越接近 1，远距离的相位差越细腻——Qwen3 用 1M（0.6B 档）到 5M（4B 档）支撑 32K~256K 上下文。本篇从 config 读取而不是写死，实验 05 换 4B 底座时对照脚本零改动。

**Q4：QK-Norm 为什么值得单独点名？** 它是 Qwen3 相对 Llama 的结构差异：q/k 在进 RoPE 之前先各过一个 RMSNorm（head_dim 维）。实验 01 的对账报告里 `q_norm/k_norm` 两个 (128,) 向量就是它。

对齐 HF 时漏掉这两个小算子，实验 05 的 logits 会对不上，而且错得很隐蔽。
