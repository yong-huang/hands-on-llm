# 01 · 工程骨架与权重文件：先摸清家底，再动手造引擎

> 造推理引擎的第一步不是写模型代码，而是搞清楚权重文件里到底有什么：多少个张量、什么形状、什么精度、占多少字节。本篇**零张量加载**——只读文件头（header）就完成全部权重的对账，并实测 fp32/fp16/bf16 三种精度的误差量级，为后续所有数值对齐定容差。同时交付 engine 线的载体骨架：自研引擎包 `minivll`。

## Background

上手一个大模型最常见的起点是一行 `AutoModelForCausalLM.from_pretrained(...)`：框架把「磁盘上的权重文件」变成「内存里能算的模型」，用起来很方便。

代价是这行代码是个黑盒。模型有多少个权重张量（张量即多维数组，模型权重在文件里就是一个个多维数组）、每个多大、落盘多少字节，全部被封装掉了。

平时无感，可当你要**自己写**这个加载过程（实验 05 的事），第一个问题就是「文件里到底有哪些名字、什么形状」。名字拼错、形状想当然、漏算 tied embedding（输出层与输入词表共享权重的机制），都会在加载或前向时炸出难以定位的错误。

safetensors（Hugging Face 的权重存储格式）本身就为「先看清单再开箱」留了口子：它把全部张量的目录放在文件最前面，先读目录不需要碰后面的数据。本篇的对账工具就建在这个特性上。

## What

权重对账（本篇的核心动作）是从每个 `.safetensors` 文件的头部读出张量清单（名字 / 形状 / dtype，即数据类型如 BF16），与 `config.json`（随模型一起分发的 JSON 配置文件，记录层数、头数、词表等结构参数）推算出的期望清单逐项比对，三项检查：缺失、多出、形状不符。

可以把 safetensors 文件想象成带装箱单的集装箱：文件开头是装箱单（header，一段 JSON），后面是货柜（张量数据区）。对账就是先读装箱单、不开箱——成本是 KB 级。失效边界：装箱单对得上不代表箱内货物没坏，数值层面的正确性要等实验 03-05 加载后与参考实现比对。

| 步骤 | 做什么 | 成本 |
|---|---|---|
| 读 header | 8 字节头长 + JSON，得到张量目录 | KB 级 IO |
| config 推算 | 由层数/头数/词表推算期望清单 | 纯计算 |
| 集合比对 | 缺失 / 多出 / 形状不符 三查 | 纯计算 |

![权重对账数据流](images/weights-audit.dataflow.svg)

> 🌐 **交互版**：本地打开 [`images/weights-audit.dataflow.html`](images/weights-audit.dataflow.html)。图上从左到右是三个输入源（分片文件、config.json、映射规则）汇入对账器，产出两份报告。

## When to Use

典型场景：

- **手写加载器之前**：先有家底清单，加载器（实验 05）按清单接线，缺什么一目了然；
- **磁盘/内存预算**：0.75B 参数、BF16 落盘 1.40GB——下之前就知道这个模型吃多少；
- **换模型家族时**：同族不同规格的 checkpoint 差异（本篇实测：0.6B 冗余保存了 `lm_head.weight`，4B 反而没有），对账器直接抓住。

何时不用：只是调用 API 用模型，`from_pretrained` 足够；要验证数值正确性，本篇只核对形状、不核对数值——数值层面的比对由实验 03-05 用 HF 输出对照完成。

| 读法 | 读什么 | 什么时候选它 |
|---|---|---|
| `torch.load` | 整个反序列化 | 老格式 `.bin`，已少用 |
| `safe_open` + `get_tensor` | 按名取单个张量 | 要算的时候（本篇探针用） |
| **header 手解析** | 只读目录不碰数据 | 对账、预算、体检（本篇主角） |

## Quick Start

前置：Python 3.10+ 与 torch（脚本自动使用独立 venv）；模型 Qwen3-0.6B 约 1.4GB，首次运行经 ModelScope（模型托管与下载平台，作用类似 Hugging Face，国内直连快）自动下载。

```bash
cd engine/01_weights_skeleton
./weights_skeleton.sh            # 默认 all：对账 + 精度探针 + 展示产出
./weights_skeleton.sh observe    # 秒级重跑对账摘要（零张量加载）
./weights_skeleton.sh clean      # 删除两份报告，回到实验前状态
```

真实输出（apply 阶段节选，`……（中略）……` 为裁剪标记，全文见 `results/` 两份报告）：

```
=====> [apply] header 只读对账：全部权重的名字/形状/精度 vs config.json 推算值
# engine 01 · Qwen3 权重对账报告（header 只读，零张量加载）

……（中略：模型目录 / 分片 / 结构行，全文见 results/engine_01_weight_inventory.md）……

- 权重总数：311 个张量，参数量 751,632,384（0.75B），dtype 分布 {'BF16': 311}，落盘 1.40 GB
- **tied embedding 的冗余坑**：config 声明 lm_head 与 embed_tokens 共享，但这个 checkpoint 仍把 `lm_head.weight` 冗余落盘了一份（多占 297 MB）。对账按「形状一致即放行」处理，实验 05 加载时仍以 embed_tokens 为准

| 角色 | 数量 | 张量 | minivll 目标模块（示例） |
|:---|---:|:---|:---|
| embedding | 1 | `model.embed_tokens.weight` shape (151936, 1024) | `embed_tokens.weight` |
| 注意力 QKV 投影 | 84 | `0.self_attn.k_proj.weight` shape (1024, 1024) | `layers.N.attn.{q,k,v}_proj.weight` |
| 注意力输出投影 | 28 | `0.self_attn.o_proj.weight` shape (1024, 2048) | `layers.N.attn.o_proj.weight` |
……（中略：QK-Norm 56 / SwiGLU 84 / 层内 RMSNorm 56 / 终层 RMSNorm 1 / lm_head 1 五行，
     以及「逐层清单示例」整表与「对账结论」小节，全文见对账报告）……

[minivll.weights] ✅ 对账 diff=0：310/310 个权重全部命中，参数量 0.75B

=====> [apply] 精度探针：tied 冗余深验证 + fp32/fp16/bf16 同算子对比
……（中略：tied 权重逐元素比对结论，全文见 results/engine_01_precision_card.md）……

| dtype | 设备 | 最大绝对误差 | 相对误差 L2 | 单次矩阵乘 ms |
|:---|:---|---:|---:|---:|
| float32 | cpu | 1.439e-05 | 5.880e-07 | 0.742 |
| float32 | mps | 1.439e-05 | 5.880e-07 | 0.219 |
……（中略：float16 cpu 行）……
| float16 | mps | 3.760e-03 | 2.945e-04 | 0.099 |
……（中略：bfloat16 cpu 行）……
| bfloat16 | mps | 3.784e-02 | 2.354e-03 | 0.088 |
```

精度表五列：dtype（精度格式）｜设备（cpu 或 mps，后者即后文的 MPS）｜最大绝对误差｜相对误差 L2（相对 fp64 参照，越小越准）｜单次矩阵乘耗时。误差列数值每次运行稳定，ms 列会小幅漂移，以你自己的输出为准。

验证方法：`./weights_skeleton.sh observe` 应秒级重现对账结论；`clean` 后 `results/engine_01_*.md` 消失。

诚实预期：对账器按 Qwen3（Llama 族）结构推算期望清单，换 config 字段不兼容的非 Llama 族模型（如 GPT-2）会在 config 检查处直接报错，换同族不同规格的模型才会报缺失——两种报错都是清单在工作，不是脚本出错。

## How It Works

### safetensors 文件布局：装箱单在最前面

```
┌────────────┬────────────────────┬──────────────────────────────┐
│ 8 字节 u64 │ header（JSON 文本） │ 张量数据区（紧凑排列，无分隔符）│
│ = 头部长度  │ 名字→dtype/形状/偏移 │                              │
└────────────┴────────────────────┴────────────────────┘
```

header 是一段 JSON，每个张量一条记录：dtype、shape、`data_offsets`（数据区内的起止偏移）。

解析只有三步：读 8 字节得头长，读头长字节得 JSON，偏移加上「8 + 头长」得到绝对文件位置。你在输出里看到的「落盘 1.40 GB」就是把 311 条记录的 `end - start` 加起来，全程未读任何张量数据。

### 期望清单从 config 推算，不手抄

`expected_inventory()` 用 config.json 的 7 个字段（层数、hidden、Q 头数、KV 头数、head_dim、中间维、词表）逐层展开出全部期望名与形状。这样做一次投入两处回报：本篇对账用它，实验 05 的加载器用同一份清单接线。

注意 head_dim 这一坑：Qwen3 显式声明 `head_dim=128`，而 `hidden_size/num_heads = 1024/16 = 64`——两者不相等。所以 Q 投影的输出维度是 `16×128 = 2048` 而不是 1024，期望清单里写错一处，实验 04 的注意力就会形状炸裂。

### tied embedding：同一件事的两种存法

Qwen3-0.6B 与 4B 都声明 `tie_word_embeddings=true`（输出层直接复用词表嵌入，不学独立矩阵），但 checkpoint 行为不同：

| 模型 | config 声明 | checkpoint 里 `lm_head.weight` |
|---|---|---|
| Qwen3-0.6B | tied | **存在**（冗余落盘，多占 297MB） |
| Qwen3-4B-Instruct-2507 | tied | 不存在（真正共享） |

对账策略：tied 时若发现 `lm_head.weight`，形状与 `embed_tokens.weight` 一致就归入「已知冗余」放行；加载器（实验 05）无论哪种存法都只加载 `embed_tokens` 一份。探针还会做逐元素比对，确认冗余副本内容真的相等。

### 三精度对比：误差从哪来

精度探针取第 0 层真实的 `q_proj` 权重（`safe_open` 按名只读这一个张量，演示选择性加载），同一输入做线性层 `y = x @ Wᵀ`，以 fp64 为参照算相对误差。结论写在输出表里：fp16 相对误差 ~3e-4、bf16 ~2e-3。

这里 fp32/fp16/bf16 指 32/16 位浮点数（fp64 即双精度）。浮点数由指数位（决定能表示的数值范围）和尾数位（决定精度）组成，bf16 的指数位与 fp32 同宽，数值范围一样大，激活值再大也不溢出；fp16 指数位短，一溢出就得到 NaN（Not a Number，计算出错的标记值）。

所以 bf16 更糙却是推理引擎的首选，实验 03-05 的数值容差都以本表为基准。

## Pitfalls & Q&A

真实踩过的坑：

- **MPS（Metal Performance Shaders，Apple 芯片上的 GPU 计算后端）不支持 float64**：误差计算若在 MPS 设备上 `.to(torch.float64)` 直接 TypeError。解法是结果先搬回 CPU 再升精度（探针代码里的注释即此坑）；
- **modelscope ≥1.35 移除了 `__main__`**：老写法 `python -m modelscope download` 报错。公共脚本已改为优先调用 venv 里的 `modelscope` 命令行；
- **tied 不等于「没有 lm_head」**：别按 4B 的行为写死预期，0.6B 就会「多出 1 个权重」。对账器按「形状一致即冗余」处理，两种存法都过。

**Q1：为什么不直接用 safetensors 库读 header？** 库的 `safe_open` 能给同样的信息，但那 20 行手解析换来的是格式本身成为你的知识：头长、JSON、偏移三段式一眼看穿，排查损坏文件时不需要猜库行为。加载张量时（探针里）仍用库——各干各的活。

**Q2：只读 header，数值坏了怎么办？** header 对账的成本是 KB 级 IO，适合每次跑实验前例行执行；数值校验成本是全量加载，交给实验 03-05 用 HF 输出对照兜底。两道关卡分开，各管各的失败模式。

**Q3：标称 0.6B，为什么算出 0.75B 参数？** 311 个张量逐个数出 751,632,384 个参数，其中冗余的 `lm_head.weight` 占 1.556 亿——扣掉它正好约 0.6B。标称数按「去重后的独立参数」计，对账器数的是「实际落盘的参数」，两个口径都真实。

**Q4：`minivll` 目标名为什么把 `input_layernorm` 改成 `input_norm`？** HF 的名字带着历史包袱——LayerNorm 与 RMSNorm 都是 Transformer 里的层归一化组件（用来稳定数值分布），RMSNorm 是去掉均值项的简化变体。

Qwen3 实际用的是 RMSNorm，权重名却留了旧称。自研引擎按实际结构命名，映射表 `to_minivll_name()` 是实验 05 加载器的接线图——磁盘名到内存模块名，一步一对应。
