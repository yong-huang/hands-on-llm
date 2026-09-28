# 02 · 第一个本地模型：从 8GB 权重文件到第一句话

> 「模型」到底是个什么东西？本篇把它下载下来、解剖开、跑起来——同一份 Qwen3 小杯，走 MLX 与 ollama 两条路线各说一次话。读完你会看到：所谓推理，就是把权重文件变成内存数组，再循环采样 token。

## Background

对只用过云端 API 的人，「模型」是个抽象名词：请求发出去、答案回来，中间跑的是什么、多大、长什么样，一概不知。

要在本地跑 LLM，就得先对模型文件建立实体感：一个 4B 模型是什么意思、磁盘上占多少字节、由哪些文件组成、双击能不能跑。没有这份实体感，后面聊内存档位、量化、吞吐都是空对空。

本篇的做法是一路解剖到底：下载同一模型的 bf16 原始精度与 4bit 量化两份权重，读它的配置与分片账本，再用 MLX（Apple 为 Apple Silicon 官方开源的机器学习数组框架，可在 Python 里直接调用）与 ollama（把下载、存储、运行打包成一条命令的本地模型托管工具）各跑一次对话。

## What

模型文件是三件东西的组合：config.json 描述结构（多少层、多少注意力头），safetensors 分片放权重（每参数 2 字节的 bf16 格式），tokenizer.json 管词典（文本与 token 序号的对照表）。

推理只有两个动作：prefill（把整段 prompt 一次性并行算完）与 decode（逐个 token 循环采样直到 EOS 结束符）。token 是模型处理文本的基本单位，通常对应一个词或字片段；

模型读入与吐出的都是 token 序列。可以把整个流程想象成查字典造句：prefill 是读完题干，decode 是一个字一个字往下接。但和人造句不同的是，每接一个字都要过一遍完整的神经网络——所以生成长度直接决定耗时。

| 部件 | 文件 | 作用 |
|---|---|---|
| 结构 | config.json | 层数/头数/词表大小 |
| 权重 | model-0000N-of-00003.safetensors | 约 40 亿个参数 |
| 词典 | tokenizer.json | 文本 ↔ token 序号 |
| 运行时 | mlx_lm 或 ollama | 加载 + 采样循环 |

## When to Use

典型场景：

- 首次在本地跑 LLM：从下载到第一句话，建立对模型文件的完整实体感；
- 为一系列实验准备对照组底座：同一份权重喂给后续量化、压测、服务化实验；
- 对比技术栈：同一个模型在 MLX 与 ollama 下各自的加载与速度表现。

何时不用它：

- 只想聊天、不关心机制 → `ollama run` 一条命令即可，解剖部分可以跳过；
- 非 Apple 平台 → MLX 路线不可用，改走 llama.cpp（跨平台的本地 LLM 推理引擎）加 GGUF（llama.cpp 使用的量化模型文件格式，实验 05 正式介绍）。

| 路线 | 调用方式 | 本篇用途 |
|---|---|---|
| mlx_lm | Python API，直接控制参数 | 精确口径的性能数字 |
| ollama | CLI 托管 + API 服务 | 零门槛托管对话 |
| llama-server | CLI 服务（实验 05 起） | GGUF 路线服务化 |

## Quick Start

前置条件：实验 01 的档位与推理栈就绪。首次 apply 会下载三份权重：ModelScope（国内模型托管站，直连快）的 bf16 约 8GB、hf-mirror（Hugging Face 的国内镜像站）的 MLX 4bit 约 2.1GB、ollama 官方库 `qwen3:4b` 约 2.6GB。

已有缓存则跳过下载。

```bash
cd inference/02_first_model
./first_model.sh          # 默认 all：备齐三份权重 + 解剖 + 双路线对话
./first_model.sh observe  # 只重跑观察段（权重已就绪时秒级）
./first_model.sh clean    # 本实验无临时产物（共享权重保留，见 Q5）
```

模型文件解剖（真实输出）：

```
[1] config.json 里的模型结构（Qwen3 = GQA + RoPE + RMSNorm）
    层数 num_hidden_layers      : 36
    隐维 hidden_size            : 2560
    注意力头 (Q / KV)           : 32 / 8   ← 每 4 个 Q 头共享 1 组 KV（GQA，KV cache 省内存的关键）
    词表 vocab_size             : 151,936
[2] bf16 权重：文件大小 ≈ 参数量 × 2 字节
    model-00001-of-00003.safetensors         3.69 GB
    model-00002-of-00003.safetensors         3.71 GB
    model-00003-of-00003.safetensors         95.02 MB
    合计 3 个分片 = 7.49 GB  → 估算参数量 ≈ 4.02 B（官方口径 4B ✓）
[3] MLX 4bit 权重：同样的模型，4bit（group_size=64）后只要
    2.12 GB  ≈ bf16 的 28%（4 倍压缩，验证 参数量 × 0.50 字节）
```

路线一（mlx_lm 直接对话）的真实输出：

```
==========
大模型推理是指利用已训练好的大型语言模型，输入文本并生成相应输出（如回答问题、写文章等）的过程，而无需重新训练模型。
==========
Prompt: 17 tokens, 25.247 tokens-per-sec
Generation: 36 tokens, 112.941 tokens-per-second
Peak memory: 2.345 GB
```

`--temp 0 --seed 0` 是确定性生成，任何人重跑都得到同一句话。验证方法：`du -sh ~/models/Qwen3-4B-Instruct-2507` 应约 7.5GB；4bit 目录应约 2.1GB——文件大小不会骗人。

注：输出块里的 GQA（多组查询头共享一份 KV 的注意力变体）与 KV cache（解码时缓存的已算过键/值中间结果，避免重复计算）在实验 01/09 展开；RoPE（旋转位置编码）与 RMSNorm（一种归一化方法）是模型结构组件，本篇不展开。

诚实预期：首次运行的大头是下载（10 分钟级取决于网速）；两条路线的 tok/s 数字口径不同、不能直接横比（见 Q4）。

## How It Works

### 路线二：ollama 托管对话

```
大模型推理是已训练好的大型语言模型接收用户输入并生成相应输出的实时计算过程。
total duration:       16.27s     load duration:  2.22ms
prompt eval count:    19 token(s)     prompt eval rate:  45.84 tokens/s
eval count:           1378 token(s)   eval rate:         84.92 tokens/s
```

两点值得注意（都是**活教材**）：

- `qwen3:4b` 是原版混合思考模型：即使 `--think=false`，原始输出里仍有思考残留与 `</think>` 标签（1378 个生成 token 里大部分是隐藏思考）——脚本的展示层已过滤：只显示最后一个 `</think>` 之后的正文；
- 它与本系列主底座 2507-Instruct（纯指令版）同族不同版——对比输出风格时要把这个差异算进去。

### 为什么同一模型有两份权重

bf16 是「原始精度」，训练完什么样就什么样，实验 05 转 GGUF 也要从它出发；4bit 是「推理精度」，占内存 1/4、质量损失换速度与容量。两条路线运行时各取所需，这正是实验 01 那张栈图的「权重与模型文件」层。

### YAML 关键字段

`configs/models.yaml`（全系列对照组的「户口本」）：

```yaml
workhorse:
  name: "Qwen3-4B-Instruct-2507"
  bf16:
    repo: "Qwen/Qwen3-4B-Instruct-2507"   # ModelScope 仓库：国内直连快
    dir: "~/models/Qwen3-4B-Instruct-2507" # 磁盘位置，脚本只认这里
  mlx_4bit:
    repo: "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    dir: "~/models/mlx/Qwen3-4B-Instruct-2507-4bit"
  ollama_ref: "qwen3:4b"                   # 同族不同版，note 字段说明了坑
```

实验脚本只读这份清单，换底座模型 = 只改 YAML，不用去改 13 个脚本。

## Pitfalls & Q&A

真实踩过的坑：

- 实验脚本只读这份清单，**换底座模型 = 只改 YAML**，不要去改 13 个脚本；
- `ollama_ref` 与 `name` 不是同一个权重（原版 vs 2507），写错了对比实验就失去对照意义——note 字段就是防止这种错位。

**Q1：为什么 safetensors 切成 3 个分片？**
单文件超 4GB 会撞部分文件系统的限制，且分片便于并行下载/流式加载。索引在 `model.safetensors.index.json` 里，记录每个权重张量在哪个分片。

**Q2：mmap 加载为什么「不拷贝」？**`mlx_lm.load` 建立磁盘文件的内存映射（mmap），首次访问某权重页时才真正调入物理内存；

配合统一内存，GPU 直接读这份映射，省掉一次显存拷贝。验证：4bit 模型 Peak memory 2.345GB ≈ 文件大小 2.12GB + KV/激活，没有出现 2 倍体积。

**Q3：为什么 ollama 的 eval count 是 935 而回答只有一句话？**
隐藏的思考 token 也计入生成（`--think=false` 只是不显示）。这也是为什么服务端要对思考型模型做思考长度控制——思考是隐形的延迟。

**Q4：两条路线谁的 tok/s 更可信？**
本实验 mlx 112 vs ollama 91 tok/s，都不算「官方数据」：`--verbose` 与 mlx 的统计口径、预热状态不同。要可比数字必须用同一 harness（统一的测试脚本与口径）——这正是实验 04 要做的。

**Q5：clean 为什么不删权重？**
`~/models` 与 ollama 库是实验 03-13 的共享依赖，删了全系列都要重下。clean 只清理临时产物，权重删除给手动命令（`ollama rm qwen3:4b`、`rm -rf ~/models`）。
