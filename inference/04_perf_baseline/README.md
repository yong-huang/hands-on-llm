# 04 · 性能基线卡：把「快/慢」变成可对照的数字

> 现在你会跑模型、会调采样了，但"我这台 Mac 跑得快不快"还是一句玄学。本实验
> 用同一个 harness 测 3 个模型 × 8 道题，把请求拆成 TTFT（prefill）与
> decode tok/s 两段分别计时，产出你的《性能基线卡》——它是实验 05-13 每个优化
> 的对照组：优化有没有用，拿数字说话。

## 1. 为什么需要它

- **两段式模型是理解一切优化地图的前提**：prefill 决定首字延迟（TTFT），decode
  决定打字速度（tok/s）——两者瓶颈不同（算力 vs 内存带宽），优化手段也不同。
- **没有基线的优化是盲目的**：实验 05 的量化、07 的 prompt cache、11 的投机
  解码，都要回答"和基线比快了多少"，这张卡就是那个"基线"。
- **实测和宣传的差距要自己量过才信**：decode 段 100+ tok/s 的 Mac，prefill 一段
  长文本照样能让你等上几百毫秒。

## 2. 总览：核心机制一图看懂

![Prefill 与 Decode 两段式](images/prefill-decode.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/04_perf_baseline/images/prefill-decode.html)
> （或本地打开 [`images/prefill-decode.html`](images/prefill-decode.html)）。

**怎么看这张图**：主路径是 prompt → Prefill 并行前向（N 个位置一次算完）→
KV Cache 留驻 → Decode 循环（每步 1 token）→ 流式输出；TTFT 挂在 prefill 上，
tok/s 挂在 decode 上，内存账挂在 KV cache 上——三个指标各有归属。

**心智模型一句话**：prefill 是并行计算题，decode 是带宽搬运题。

## 3. 快速开始

```bash
cd inference/04_perf_baseline
./perf_baseline.sh            # 默认 all：3 权重就绪 + 跑基准 + 生成基线卡
./perf_baseline.sh observe    # 只重跑基准（约 2~3 分钟）
./perf_baseline.sh clean      # 基线卡是全系列对照组，默认保留（--force 才删）
```

产物固定写到仓库根 `results/baseline_card.md`（git 提交，数据可追溯）。

## 4. 核心概念

### 4.1 基线卡汇总（Apple M5 Pro / 64GB 实测）

| 模型 | 平均 TTFT (ms) | 平均 decode (tok/s) | 峰值内存 (GB, 长上下文题) |
|---|---|---|---|
| Qwen3-0.6B-4bit | 88 | 467.0 | 0.81 |
| Qwen3-1.7B-4bit | 90 | 225.6 | 1.52 |
| Qwen3-4B-Instruct-2507-4bit | 122 | 107.7 | 2.76 |

三条一眼可见的规律（先记住，实验 09 会算细账）：
- **decode tok/s ≈ 反比于模型大小**：467 → 226 → 108，权重多 4 倍带宽就多搬 4 倍；
- **TTFT 对模型大小不敏感、对 prompt 长度敏感**：0.6B 与 4B 只差 34ms；
- **长上下文抬高峰值内存**：4B 模型 2.15 → 2.76GB，差值基本是 KV cache。

### 4.2 明细数据怎么读（4B 模型行节选）

```
题组              ptok  TTFT(ms)   tok/s    峰值GB
短中文                7        75   109.8    2.16
长中文              230       169   106.9    2.61
长上下文(~2K字符)      489       226   102.3    2.76
```

- TTFT 75ms → 226ms：prompt tokens ×3，prefill 时间 ×3——**线性关系**；
- tok/s 109.8 → 102.3：只降 7%——**decode 对 prompt 长度几乎不敏感**；
- 这就是"为什么长系统提示词伤首字、但不伤打字速度"的实验证据。

### 4.3 指标口径（与服务端一致）

- **TTFT**：从发出 prompt 到收到第一个 token，≈ prefill 全程 + 一次 decode；
- **decode tok/s**：从第二个 token 起平均，排除 prefill 干扰——宣传页的
  "tokens/s" 指的就是它；
- **峰值内存**：mlx 统计的该题峰值，含权重 + KV cache + 激活；
- 每题固定生成 64 token、每模型先预热 1 次：排除装载与首跑抖动。

### 4.4 为什么 8 道题这么配

短/长 × 中/英/代码 + 超短 + 2K 长上下文：短题暴露固定开销，长题放大 prefill 与
KV 账单，代码题检验 tokenizer 对符号的切分（实验 03 的知识在这里变现）。题目
写死在 `configs/bench_prompts.yaml`——基线卡的生命力在于题目永不改变。

## 5. YAML 关键字段

`configs/bench_prompts.yaml`：

```yaml
max_new_tokens: 64     # 固定生成长度：decode 段时间才可跨模型比较
warmup: 1              # 预热排除首次加载抖动：没有它的第一个数字总是虚高
prompts:
  - id: cn_long        # 题目永不改版：改了 = 断了与旧基线卡的可比性
    label: "长中文"
    text: >-
      大语言模型的推理过程分为两个阶段。…
```

**坑清单**：
- **不要在 bench 机器上同时跑别的 GPU 任务**——本实验与实验 02 的 observe 同时
  跑会互相抢 GPU，数字全部作废（harness 串行跑 3 个模型，但外部干扰防不住）；
- `warmup` 别设 0：mlx 首次推理含内核编译/内存池初始化，TTFT 会虚高数十毫秒；
- 笔记本插电跑：电池模式的功率墙能让 tok/s 掉一半，且不可复现。

## 6. 文件结构

```
inference/04_perf_baseline/
├── README.md                        # 本文件
├── perf_baseline.sh                 # 主演示脚本（apply|observe|clean|all）
├── demo_bench.py                    # harness：stream_generate 逐 token 计时
├── configs/
│   └── bench_prompts.yaml           # 8 道固定基准题（永不改版）
├── images/
│   ├── prefill-decode.dataflow.json # 图源（Typed JSON IR）
│   ├── prefill-decode.html          # 交互版数据流图
│   └── prefill-decode.svg           # 双主题矢量版（README 内嵌）
└── （结果写往仓库根 results/baseline_card.md）
```

## 7. 深入要点

**Q1：为什么 decode 是带宽受限，prefill 是算力受限？**
prefill 一次前向算 N 个位置，矩阵乘法规模大，算得越并行越划算；decode 每步只
算 1 个位置，却要把全部权重从内存过一遍——时间花在"搬字节"上。所以 4B 模型
decode 108 tok/s ≈ 内存带宽 ÷ 权重体积 的量级（实验 09 验证）。

**Q2：TTFT 里除了 prefill 还有什么？**
请求排队、tokenizer 编码、输出首 token 的那一次采样与解码。单机直跑时它们都在
几十微秒级；服务化后（实验 07-10）排队会成为 TTFT 的主宰——这也是为什么压测
要分位数据（P99）而不是平均值。

**Q3：为什么用 stream_generate 而不是 generate 计时？**
generate 一次性返回全部文本，你只能拿到总时长，拆不出 TTFT 与 decode；流式
接口每个 token 回调一次，天然给出首 token 时刻——与服务端 SSE 的观测点一致。

**Q4：这卡的数字能代表生产环境吗？**
不能直接代表，但方法完全同构。生产还要叠加：batching（实验 10 的并发）、
网络排队、prefix cache 命中率等。单机基线卡的价值是**控制变量**：模型、题目、
机器固定后，任何优化的收益都能归因。

**Q5：为什么把卡放在仓库根 results/ 而不是实验目录里？**
它是全系列（实验 05-13）的对照组，不属于任何一个实验；固定位置 + git 提交，
让每张历史卡片可追溯——这是实验记录，不是临时输出。

## 8. 总结

至此"地基"阶段完成：机器档位（01）→ 模型实体（02）→ token 与采样（03）→
性能基线（04）。你已经拿到了这台 Mac 的推理账本：0.6B/1.7B/4B 的 TTFT、
tok/s、内存曲线。从下一实验开始进入"量化与双框架"：同一份模型压成 GGUF 的
Q4_K_M/Q5_K_M/Q8_0 三档，用这张卡验证——实验 05：
[GGUF 量化家族](../05_gguf_quant/README.md)。
