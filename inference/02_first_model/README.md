# 02 · 第一个本地模型：从 8GB 权重文件到第一句话

> 上一实验定了档：64GB 统一内存，"4B 全精度随便跑"。但"模型"到底是个什么东西？
> 把它下载下来、解剖开、跑起来——同一份 Qwen3 小杯，走 MLX 与 ollama 两条路线
> 各说一次话，你会看到：所谓推理，就是把权重文件变成内存数组，再循环采样 token。

## 1. 为什么需要它

- **建立"模型文件"的实体感**：配置（config.json）+ 权重（safetensors）+
  分词器（tokenizer.json），所谓 4B 模型 = 约 40 亿个 2 字节参数 = 8GB 文件。
- **跑通两条技术栈的最短路径**：MLX 直接 Python 调用，ollama 一条命令托管，
  后续实验 05-13 全部站在这两条路线上。
- **拿到第一组性能数字**：112 tok/s、峰值 2.3GB——实验 04 的基线卡会系统化它。

## 2. 总览：核心机制一图看懂

![从一个权重文件到第一次对话](images/download-to-chat.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/02_first_model/images/download-to-chat.html)
> （或本地打开 [`images/download-to-chat.html`](images/download-to-chat.html)）。

**怎么看这张图**：主路径从左到右——模型源下载/续传到 `~/models`，`mlx_lm.load`
建立内存映射，Prefill 并行吃掉整段 prompt，Decode 循环逐 token 采样，终端流式
打印；ollama 是虚线旁路，它把下载、存储、运行时打包成一条命令。

**心智模型一句话**：加载不拷贝、prefill 一次算完、decode 循环到 EOS。

## 3. 快速开始

```bash
cd inference/02_first_model
./first_model.sh          # 默认 all：备齐三份权重 + 解剖 + 双路线对话
./first_model.sh observe  # 只重跑观察段（权重已就绪时秒级）
./first_model.sh clean    # 本实验无临时产物（共享权重保留，见 §7）
```

首次 apply 会下载：ModelScope bf16 约 8GB、hf-mirror 的 MLX 4bit 约 2.1GB、
ollama 官方库 `qwen3:4b` 约 2.6GB；已有缓存则秒过。

## 4. 核心概念

### 4.1 模型文件解剖（脚本真实输出）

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

**验证方法**：`du -sh ~/models/Qwen3-4B-Instruct-2507` 应约 7.5GB；4bit 目录
应约 2.1GB——文件大小不会骗人。

### 4.2 路线一：mlx_lm 直接对话

```
==========
大模型推理是指利用已训练好的大型语言模型，输入文本并生成相应输出（如回答问题、写文章等）的过程，而无需重新训练模型。
==========
Prompt: 17 tokens, 25.247 tokens-per-sec
Generation: 36 tokens, 112.941 tokens-per-second
Peak memory: 2.345 GB
```

`--temp 0 --seed 0` 是确定性生成，任何人重跑都得到同一句话。

### 4.3 路线二：ollama 托管对话

```
大模型推理是已训练好的大型语言模型接收用户输入并生成相应输出的实时计算过程。
total duration:       16.27s     load duration:  2.22ms
prompt eval count:    19 token(s)     prompt eval rate:  45.84 tokens/s
eval count:           1378 token(s)   eval rate:         84.92 tokens/s
```

两点值得注意（都是**活教材**）：
- `qwen3:4b` 是原版混合思考模型：即使 `--think=false`，原始输出里仍有思考
  残留与 `</think>` 标签（1378 个生成 token 里大部分是隐藏思考）——脚本的
  展示层已过滤：只显示最后一个 `</think>` 之后的正文；
- 它与本系列主底座 2507-Instruct（纯指令版）同族不同版——对比输出风格时
  要把这个差异算进去。

### 4.4 为什么同一模型有两份权重

bf16 是"原始精度"，训练完什么样就什么样，实验 05 转 GGUF 也要从它出发；
4bit 是"推理精度"，占内存 1/4、质量损失换速度与容量。两条路线运行时各取所需，
这正是实验 01 那张栈图的「权重与模型文件」层。

## 5. YAML 关键字段

`configs/models.yaml`（全系列对照组的"户口本"）：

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

**坑清单**：
- 实验脚本只读这份清单，**换底座模型 = 只改 YAML**，不要去改 13 个脚本；
- `ollama_ref` 与 `name` 不是同一个权重（原版 vs 2507），写错了对比实验就失去
  对照意义——note 字段就是防止这种错位。

## 6. 文件结构

```
inference/02_first_model/
├── README.md                        # 本文件
├── first_model.sh                   # 主演示脚本（apply|observe|clean|all）
├── demo_anatomy.py                  # 模型解剖：config + safetensors → 参数量账本
├── configs/
│   └── models.yaml                  # 对照组底座清单：全系列共用的模型户口本
└── images/
    ├── download-to-chat.workflow.json  # 图源（Typed JSON IR）
    ├── download-to-chat.html           # 交互版工作流图
    └── download-to-chat.svg            # 双主题矢量版（README 内嵌）
```

## 7. 深入要点

**Q1：为什么 safetensors 切成 3 个分片？**
单文件超 4GB 会撞部分文件系统的限制，且分片便于并行下载/流式加载。索引在
`model.safetensors.index.json` 里，记录每个权重张量在哪个分片。

**Q2：mmap 加载为什么"不拷贝"？**
`mlx_lm.load` 建立磁盘文件的内存映射，首次访问某权重页时才真正调入物理内存；
配合统一内存，GPU 直接读这份映射，省掉一次显存拷贝。验证：4bit 模型 Peak
memory 2.345GB ≈ 文件大小 2.12GB + KV/激活，没有出现 2 倍体积。

**Q3：为什么 ollama 的 eval count 是 935 而回答只有一句话？**
隐藏的思考 token 也计入生成（`--think=false` 只是不显示）。这也是为什么服务
端要对思考型模型做思考长度控制——思考是隐形的延迟。

**Q4：两条路线谁的 tok/s 更可信？**
本实验 mlx 112 vs ollama 91 tok/s，都不算"官方数据"：`--verbose` 与 mlx 的
统计口径、预热状态不同。要可比数字必须用同一 harness——这正是实验 04 要做的。

**Q5：clean 为什么不删权重？**
`~/models` 与 ollama 库是实验 03-13 的共享依赖，删了全系列都要重下。clean 只
清理临时产物，权重删除给手动命令（`ollama rm qwen3:4b`、`rm -rf ~/models`）。

## 8. 总结

模型不再是抽象名词：它是 config 描述结构、safetensors 放权重、tokenizer 管词典
的文件组合；跑起来只有两个动作——prefill 吃 prompt、decode 吐 token。下一实验
把「文本 ↔ token」和「概率 → 选择」这两件事彻底打开：实验 03
[Tokenizer 与采样参数](../03_tokenizer_sampling/README.md)。
