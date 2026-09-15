# 05 · GGUF 量化家族：Q4_K_M / Q5_K_M / Q8_0 的体积、速度、质量三角

> 基线卡告诉我们 decode 是带宽受限的——那么把权重压小，速度就该涨。本实验把
> 同一份 Qwen3-4B 压成三档 GGUF，用 llama-bench、固定语料困惑度和同题答案把
> 「量化」从玄学变成三个可以互相印证的数字。看完全部数据，你会明白为什么社区
> 默认推荐 Q4_K_M。

## 1. 为什么需要它

- **量化是 Mac 推理的命根子**：统一内存有限，4bit 让"跑得动"与"跑得快"同时成立。
- **档位选择要有数据背书**：Q4_K_M/Q5_K_M/Q8_0 差别有多大？体积、速度、质量
  三个维度一次量清。
- **困惑度是量化质量的第一道体检**：小语料上的相对比较足以发现"灾难性退化"。

## 2. 总览：核心机制一图看懂

![GGUF 量化家族](images/gguf-family.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/05_gguf_quant/images/gguf-family.html)
> （或本地打开 [`images/gguf-family.html`](images/gguf-family.html)）。

**怎么看这张图**：一条线性管线——bf16 原料（7.5GB）经 k-quants 量化器转换一次，
导出三档产物（唯一变量是档位），再过同一套评测（体积/llama-bench/困惑度/同题
答案）。控制变量法贯穿全实验。

**心智模型一句话**：量化 = 用更少的字节存同一个矩阵，decode 每步少搬字节。

## 3. 快速开始

```bash
cd inference/05_gguf_quant
./gguf_quant.sh            # 默认 all：三档就绪 → 四关评测 → 三角卡
./gguf_quant.sh observe    # 权重已就绪时约 6~8 分钟（bench+困惑度+9 次生成）
./gguf_quant.sh clean      # 清 tmp/；GGUF 供实验 07/10/13 复用，默认保留
```

产物写入仓库根 `results/gguf_quant_card.md`。

## 4. 核心概念

### 4.1 三角卡（本机实测，Apple M5 Pro）

| 档位 | 体积 | prefill (t/s) | decode (t/s) | 困惑度 | 定位 |
|---|---|---|---|---|---|
| Q4_K_M | 2.3G | 2657.63 | 90.96 | 18.21 | 社区甜点 |
| Q5_K_M | 2.7G | 2541.40 | 80.25 | 17.63 | +0.4GB 换更低困惑度 |
| Q8_0 | 4.0G | 2710.87 | 58.06 | 17.75 | 近无损参考档 |

三条结论（先看数字再背口诀）：
- **decode 速度反比于体积**：90.96 → 80.25 → 58.06 t/s，权重多 74% 速度掉 36%；
  prefill 几乎不变（算力瓶颈，搬多少字节都是并行算）。
- **困惑度差异远小于体积差异**：三档 PPL 落在 17.6~18.2，而体积差 74%——
  注意本语料只有 3 个窗口，±2 的标准差意味着**档位间差异在噪声区间内**，
  只能排除"灾难性退化"，不能排 finer 序。
- **prefill 不看量化**：三档 pp512 都在 2500~2700 t/s，量化主要加速 decode。

### 4.2 同题答案对比（temp=0 的活教材）

同一个问题「用一句话解释：什么是 KV cache？」：

- **Q4_K_M** 给出结构清晰的定义（缓存 K/V 向量避免重复计算），甚至主动指出
  「因为最常用所以被广泛使用」这种循环论证（答：存在逻辑问题✓）；
- **Q5_K_M / Q8_0** 在裸 completion 模式下陷入复读循环（「KV cache 是什么？」×N）。

**这不是"Q4_K_M 比 Q8_0 质量好"的证据**——PPL 说它们质量相当。复读循环的真正
成因是：**裸 completion（无对话模板）+ 贪心解码（temp=0、无 repeat penalty）**
一旦踏入循环就无法逃逸，落入哪个循环有随机性。它教的是：裸补全模式下质量评估
必须配合 repeat penalty 或对话模板，否则测的是解码策略不是量化质量。

### 4.3 为什么 Q4_K_M 是社区甜点

- 体积比 Q8_0 小 43%，decode 快 57%——量化收益的大头；
- 质量损失在 PPL 上不可分辨，重要张量（attention 部分）用 6bit 保底；
- k-quant 中块在所有主流推理器上都有优化内核，兼容性比 IQ 系列好。

### 4.4 困惑度怎么读

PPL = 模型在固定语料上预测下一个词的平均"困惑程度"，越低越好。量化会轻微抬高
PPL；本实验用固定 15 段中文技术语料（`configs/ppl_corpus.txt`），三档跑同一份
语料，**只比较相对值**——绝对值依赖语料与窗口大小，没有跨实验可比性。

## 5. YAML 关键字段

`configs/gguf_quants.yaml`：

```yaml
gguf:
  repo: "unsloth/Qwen3-4B-Instruct-2507-GGUF"   # 与主底座完全同版，别混用家族
  quants:
    - name: Q4_K_M
      approx_gb: 2.5
      note: "社区甜点：k-quant 中等块 + 重要张量用 6bit，质量/体积平衡点"
bench:
  pp_tokens: 512      # prefill 段长度：固定才可比
  tg_tokens: 128      # decode 段长度
ppl:
  corpus: "configs/ppl_corpus.txt"
  ctx: 512            # 困惑度窗口；小语料只看相对值
questions: [...]      # 三道固定题，temp=0，逐档生成
```

**坑清单**：
- 新版 llama.cpp 把单次补全拆给了 `llama-completion`——`llama-cli -no-cnv` 会被
  拒绝并落入交互模式（本系列实测踩过：2.9GB 的提示符刷屏）；
- llama.cpp 的统计走 **stderr**，`2>/dev/null` 会把 PPL 一起丢掉；
- `llama-bench` 的模型名是「Q4_K - Medium」带空格写法，grep 别直接用档位名；
- 下载大文件务必加 `--speed-limit/--speed-time` 防连接僵死（实测 curl 挂死 10 分钟）。

## 6. 文件结构

```
inference/05_gguf_quant/
├── README.md                        # 本文件
├── gguf_quant.sh                    # 主演示脚本（apply|observe|clean|all）
├── demo_summary.py                  # 拼装《GGUF 量化三角卡》
├── configs/
│   ├── gguf_quants.yaml             # 档位清单 + 评测参数 + 固定问题
│   └── ppl_corpus.txt               # 困惑度固定语料（15 段中文技术散文）
├── images/
│   ├── gguf-family.dataflow.json    # 图源（Typed JSON IR）
│   ├── gguf-family.html             # 交互版数据流图
│   └── gguf-family.svg              # 双主题矢量版（README 内嵌）
└── （结果写往仓库根 results/gguf_quant_card.md）
```

## 7. 深入要点

**Q1：k-quants 的 K 是什么？**
一种分块量化家族：把权重切成小块，每块一组缩放因子；"重要"的张量（如
attention 的部分投影）用更高比特（6bit）存储。Q4_K_M = 4bit 中块 + mixed 策略，
是体积/质量曲线的拐点。

**Q2：为什么 prefill 速度对量化不敏感？**
prefill 是大矩阵乘，算力密集；量化省的是"搬运量"，对算力受限段帮助有限。
decode 每步只算一个位置，时间全花在读权重上——量化直接命中要害。

**Q3：为什么不用更激进的 IQ2/IQ3？**
本实验的 PPL 数据显示 Q4 档已接近 8bit；IQ 系列在 2~3bit 的区间用更复杂的编码
换体积，但 PPL 明显抬升、内核兼容性差——除非内存极端受限，否则不划算。

**Q4：三档 GGUF 从哪来？自己转不行吗？**
直接下了 unsloth 镜像的同版三档（与主底座完全同权重）。自转换路线是
llama.cpp 的 `convert_hf_to_gguf.py` + `llama-quantize`，需要克隆 llama.cpp
源码仓——实验 06 已经在 MLX 侧演示了等价的自转流程，GGUF 侧原理相同。

**Q5：困惑度 18.2 说明模型好吗？**
不代表好坏，只代表"预测下一个词的平均不确定度"，数值依赖语料。本实验只使用
它的相对比较能力：三档同为 17.6~18.2 ⇒ 量化没有破坏语言建模能力。

## 8. 总结

量化三角有了实证：Q4_K_M 用 43% 的体积换 57% 的速度、质量不可分辨——甜点
名副其实。但 GGUF 不是 Mac 上唯一的量化体系，下一实验自己动手做 MLX 的
affine 量化并与 GGUF 对齐比较：实验 06：[MLX 量化与双格式对比](../06_mlx_quant/README.md)。
