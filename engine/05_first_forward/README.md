# 05 · ⛓️ 完整前向与第一句话：28 层组装成手写 Qwen3ForCausalLM

> 前四个实验的零件（权重对账、分词器、三件套、注意力）在本篇装配成完整模型：residual 流贯穿 28 个解码层，tied embedding 一权两用，贪心循环吐出第一句中文——「你好！有什么可以帮助你的吗？」。与 HF transformers 端到端对照，bf16 logits **max_abs_diff = 0.000e+00**，强制 100 token 贪心序列**逐位一致**。

## Background

零件都对不代表机器能转。RMSNorm、RoPE、SwiGLU、GQA 注意力各自与参考实现逐位一致（实验 03/04），但组装顺序错一处——残差直连（residual，子层输出加回主干的直通通路）加在哪、归一化放层首还是层尾、lm_head 用不用 tied 权重——28 层放大之后就是完全不同的模型。

框架用户从不需要关心这些，因为 `from_pretrained` 封装了全部接线；写引擎的人必须亲手接对每一根线。

组装的验收只有两个硬问题：**logits 一样吗**（前向正确性）和**生成一样吗**（端到端行为）。本篇用 bf16（引擎与 HF 的实际运行精度）回答：两者都与 HF eager 逐位一致。

第一句话是整个系列的里程碑时刻：从这一篇起，`minivll` 不再是「零件集合」，而是一台能对话的推理引擎——后续的 KV cache（07）、API 服务（15）、投机解码（16-17）全部踩在这个地基上。

## What

`minivll/model.py` 的三件套装配线：

- **load_weights()**：读全部 safetensors 分片，按实验 01 的映射表改名（`self_attn→attn`、`input_layernorm→input_norm`…），丢弃 tied 冗余的 `lm_head.weight`——实验 01 对账的两种存法（0.6B 冗余照存 / 4B 不存）在此收敛为「永远以 embed_tokens 为准」；
- **DecoderLayer × 28**：`x = x + attn(input_norm(x))`，再 `x = x + mlp(post_norm(x))`——residual 流贯穿全层，每层返回全量 K/V 给上层当缓存；
- **Model + generate()**：embedding 查表 → 28 层 → final_norm → tied lm_head（`F.linear(x, embed)`），贪心循环（每步取词表打分最高的下一个 token，即 argmax）在 `<|im_end|>` 停止。

可以把组装想象成把 28 个相同的放大器串成一根信号链：每个放大器（解码层）自己不放大主信号，而是把「注意力修正量」和「前馈修正量」**加回**主干（residual）——但和普通串联电路不同的是，任何一层接线反了，误差不是变小而是被后面 27 层反复放大，logits 立刻面目全非。

| 组件 | 来源实验 | 装配位置 |
|---|---|---|
| 权重映射表 | 实验 01 | load_weights 的改名与对账 |
| chat 模板/编解码 | 实验 02 | generate 的输入构造 |
| RMSNorm / RoPE / SwiGLU | 实验 03 | 每层内 ×2 norm、注意力内、前馈块 |
| GQA 注意力 | 实验 04 | 每层的注意力子层 |

![完整前向组装](images/first-forward.architecture.svg)

> 🌐 **交互版**：本地打开 [`images/first-forward.architecture.html`](images/first-forward.architecture.html)。左列是四个前序实验的零件，中间是 28 层的层内结构（residual 用回环边表达），右侧是生成循环与验收。

## When to Use

典型场景：

- **引擎的地基验收**：实验 07-20 任何优化（KV cache、量化、投机解码）改动前向后，都重跑本篇的对照脚本确认「算的还是同一个模型」；
- **排查生成异常**：输出乱码或复读时，先跑本篇对照把问题域切成两半——logits 对 = 生成策略问题，logits 不对 = 前向问题；
- **读引擎源码的地图**：llama.cpp 的 `llm_build_qwen3`、vLLM 的 `Qwen3ForCausalLM` 与本篇的装配线一一对应。

何时不用：只是想本地跑模型对话（用 inference 线的 llama.cpp/MLX 即可——本篇手写引擎贪心约 35 tok/s，HF eager 约 67 tok/s，llama.cpp/MLX 走融合内核，比手写引擎更快）。

| 验收维度 | 断言 | 本篇实测 |
|---|---|---|
| 前向正确性 | bf16 logits max_abs_diff < 1e-3 | **0.000e+00** |
| 端到端行为 | 贪心 100 token 逐位一致 | **逐位一致** |
| 可用性 | CLI 吐出通顺中文 | ✅ |

## Quick Start

前置：实验 01 的环境与 Qwen3-0.6B 权重；`transformers` 由对照脚本与 QwenTokenizer 封装层使用（模型计算模块 model/layers/attention 不依赖）。若本机没有权重，apply 会先经 ModelScope 自动下载（需网络）。

```bash
cd engine/05_first_forward
./first_forward.sh            # 默认 all：CLI 第一句话 + logits 对照 + 生成对照
./first_forward.sh observe    # 重跑（约 10s）
./first_forward.sh clean      # 删除报告
```

单独体验引擎对话（对照脚本之外）：

```bash
cd engine && PYTHONPATH=. python -m minivll.generate_cli --prompt "你好"
# 你好！有什么可以帮助你的吗？
# 注：python 需为实验 01 的 llmlab venv（如 ~/venvs/llmlab/bin/python）；
#     系统 python 缺 torch 会报 ModuleNotFoundError
```

真实输出（apply 阶段，节选自仓库根的落盘报告 `results/engine_05_forward_card.md`；报告的 `##` 小节标题在引文中改写为【】，`……（中略）……` 为裁剪标记）：

```
# engine 05 · 完整前向对照报告（手写 Qwen3ForCausalLM vs HF，bf16）

- 设备 mps · dtype bfloat16 · prompt「你好，用一句话介绍你自己。」· 贪心解码
- HF 侧：attn_implementation=eager（与手写同算式，实验 04 结论）；两侧共用 minivll 的 QwenTokenizer（排除分词差异）

【验收 ②a：logits 对照（bf16）】

- 全序列 19 个位置 × 词表 151,936：max_abs_diff = 0.000e+00（阈值 0.001），✅
- 末位置 argmax：✅ 两侧同 token（104198）

……（中略：②a 的模型加载行、②b 的对照说明行与第 100 token 截断尾部行，全文见报告）……

【验收 ②b：greedy 生成 token 序列一致（双侧同款贪心循环，禁 eos 强制 100 token）】

- 自然停止：手写 12 token（0.4s）——回答「我是AI助手，致力于帮助您解决问题和获取信息。」
- 强制 100：手写 2.8s（35.9 tok/s）vs HF eager 1.5s（67.2 tok/s）
- 前 100 个 token：✅ 逐位一致；长度一致：✅

【结论】

✅ 全部断言通过
- 注意：HF 侧若改回 SDPA 内核，逐位一致将不成立（实验 04 Q1）；本对照的「同算式」前提是 eager。
```

验证方法：`observe` 重跑应逐字复现（固定输入 + 确定性前向）。

诚实预期：

- ①「逐位一致」的前提是两侧**同算式同形状**——HF 侧若用默认 SDPA 内核，差异会出现（实验 04 Q1）；
- ②强制 100 token 时 eos（end of sequence，停止符）被禁，模型进入复读区（「欢迎随时提问！😊✨」循环）——这是去掉停止符的正常行为，两侧仍然一致；
- ③自然回答通常 10-30 token，100 token 的对照靠禁 eos 才能跑满。

## How It Works

### residual 流：修正量加回主干

每个解码层的骨架只有两行：`x = x + attn(input_norm(x))` 与 `x = x + mlp(post_norm(x))`。注意力与前馈都不直接改写主干，而是产出「修正量」加回去——这是 pre-norm 架构（归一化在子层之前）的标志，梯度可以沿 residual 直通 28 层不衰减。

对照时任何一处把 `+` 写丢、或把 norm 放到子层之后，logits 都对不上 HF——本篇的 0.000e+00 同时钉死了装配顺序。

### tied embedding：一权两用

`lm_head` 与 `embed_tokens` 共享同一张 [151936, 1024] 的表：正向查行（token→向量），输出端做 `F.linear(x, embed)`（隐状态→词表打分）。

实验 01 发现 0.6B 的 checkpoint 冗余存了一份 lm_head——装配时直接丢弃，省 297MB 内存且与 HF 权重语义一致（HF 加载 tied 模型时同样忽略冗余）。

### 「同形同序」纪律：bf16 逐位一致的代价

fp32 下本篇第一版（2D `x @ W.T` + einsum attention）就与 HF 逐位一致；bf16 下却差出 1.25——不同形状的 matmul 走不同内核，累积顺序不同。

fp32 无损、bf16 就差出几个 ulp（浮点数最低有效位上的最小间隔，半精度下一次舍入就可能是 1 ulp），28 层放大后不可忽视。

解法是把引擎算子改成与 HF **同形同序**：3D 隐状态 `[1, seq, hidden]`、4D 注意力 `[1, heads, seq, head_dim]`、全部 `F.linear`、RoPE 的 cos/sin 按输入 dtype 收（HF 同款）。

逐层定位的顺序是：先 fp32 组合体对照（0.0 = 接线对），再 bf16 逐层 diff（第一分歧层 = 形状差异所在）。

### 生成循环与对照的口径

贪心循环每次取 argmax；`min_new_tokens` 的语义是**在 logits 里禁用停止符**再 argmax（HF 同款机制），而不是「取了再无视」——后者走出 eos 后两侧路径分岔，对照就失效。

对照也不用 HF 的 `generate()`：它的处理器链（采样参数、停止时机）属「生成策略」而非「模型前向」，两侧用同一套手写贪心循环，才是在对照「模型」本身。

## Pitfalls & Q&A

真实踩过的坑（每个都花掉一轮排查）：

- **chat 模板漏掉 generation prompt**：`build_chat_text` 没传 `add_generation_prompt=True`，输入缺 `<|im_start|>assistant\n`——模型自己「开新一轮」，首 token 变 `<|im_start|>`，回复全是思考腔。最隐蔽的是：两侧同错时对照依然全绿，直到与官方路径比对才暴露；
- **RoPE 的 dtype 纪律**：HF 5.17 把 cos/sin 收到输入 dtype（bf16 旋转在 bf16 里做），我们固定 fp32 提升就在 bf16 下差出 ulp。镜像后一致；
- **MPS（Apple Silicon 的 GPU 加速后端）的 dtype 严格性**：`scores + mask`（fp32 mask）把 scores 提升成 fp32，与 bf16 的 v 做 einsum 直接报错（CPU 会静默提升）——softmax 输出显式 `.to(v.dtype)`；
- **两种张量布局的广播轴**：3D seq-first `[seq, heads, hd]` 与 4D HF 布局 `[b, heads, seq, hd]` 的 cos/sin 广播轴不同，通用 reshape 会静默转置错轴——拆成 `apply_prefill` / `apply_rotary_4d` 两个显式方法。

**Q1：为什么不用 HF 的 `generate()` 做生成对照？** generate 是「生成策略」的集合：采样参数、停止时机、logits 处理器。对照 ②b 要回答的是「两个模型的前向是否相同」，所以要冻结策略——两侧用同一套手写贪心循环 + 相同的 eos 禁用规则，剩下的差异才全部归于前向。

`generate()` 的对照属于实验 15（API 服务）的范畴。

**Q2：0.000e+00 是「抄」出来的吗？** 与实验 03/04 同解：算式是模型定义（公开的 Qwen3 结构），实现是独立的；逐位一致来自「同权重 + 同输入 + 同算式 + **同形状**」四个同源条件。形状这第四个条件是本篇新学到的——它不属于模型定义，属于内核实现，却是 bf16 对照不可回避的前提。

**Q3：35 tok/s 太慢，引擎还有什么意义？** 本篇的实现优先正确性与可读性：纯 Python 循环、无 CUDA graph、无融合内核。vLLM 在同硬件上快 10 倍以上靠的是内核融合与连续批处理——那些优化全部以「不改变前向结果」为前提，而本篇的对照脚本就是那个前提的守护者。

实验 18 的性能工程会回来还这笔债。

**Q4：residual 为什么是「加」而不是「拼接」？** 加法保持通道宽度不变（1024 进 1024 出），拼接会让每层的输入宽度线性增长。加法修正的数学含义是「在残差空间里逐步逼近目标表示」——这也是「residual（残差）」名字的来源。验证方法：本篇对照——加法位置写错 logits 立刻对不上。
