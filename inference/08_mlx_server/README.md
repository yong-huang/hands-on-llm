# 08 · MLX server 与双框架对比：同一套实验打两个服务

> 实验 07 见识了 llama-server 的 prompt cache。但 Mac 上的另一条技术栈 MLX 也有
> 自己的服务器。本实验把**同一套实验**（同前缀 cache 四连问 + 4 路并发连发）分别
> 打向两个 OpenAI 兼容服务，产出《双框架服务对比卡》——「日常用哪个、给 agent
> 用哪个」从此有数据背书。

## 1. 为什么需要它

- **选型不能靠信仰**：MLX 与 llama.cpp 各有拥趸，但 cache 行为、并发模型这些
  服务端核心能力，只有同口径实测才可比。
- **并发模型差异是隐藏最深的坑**：同样是"4 个并发请求"，排队策略不同会让
  TTFT 曲线完全不同——本实验的并发表格是全书最直观的一张对比。
- **复用实验 04/07 的口径**：基线卡思维延续到服务层。

## 2. 总览：核心机制一图看懂

![双框架服务对比](images/dual-serving.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/08_mlx_server/images/dual-serving.html)
> （或本地打开 [`images/dual-serving.html`](images/dual-serving.html)）。

**怎么看这张图**：同一个客户端打两个服务——上带 mlx_lm.server（:8933，加载
MLX 4bit），下带 llama-server（:8932，加载 GGUF Q4_K_M，-np 2 + cache-reuse）；
协议都是 OpenAI 兼容，差异全在服务端能力。

**心智模型一句话**：模型能力两家相近，服务能力（缓存/并发/调度）才是分水岭。

## 3. 快速开始

```bash
cd inference/08_mlx_server
./mlx_server.sh            # 默认 all：备权重 → mlx 上半场 → llama 下半场 → 对比卡
./mlx_server.sh observe    # 幂等重跑（约 6~8 分钟）
./mlx_server.sh clean      # 杀残留进程 + 清 tmp/
```

产物写入仓库根 `results/dual_serving_card.md`。

## 4. 核心概念

### 4.1 对比卡（真实数据）

| 指标 | MLX server | llama-server |
|---|---|---|
| cache 命中（Q1→Q4 TTFT） | 222 → 141 → 131 → 141 ms | 134 → 62 → 61 → 60 ms |
| 4 路并发 | 墙钟 2.3s（TTFT: 556, 555, 554, 554 ms） | 墙钟 3.6s（TTFT: 93, 897, 1997, 91 ms） |

### 4.2 读数一：cache 两家都有，但形态不同

两家命中后 TTFT 都显著下降（mlx 222→~140ms，llama 134→~60ms）。llama-server
绝对值更低：Q4_K_M 量化 + Metal 上它的 prefill 更快，且 slot 级缓存命中路径更短。
mlx_lm.server 也做了前缀复用——「简单服务器没有缓存」的刻板印象可以扔掉。

### 4.3 读数二：并发模型是本质差异（本实验最值的图）

同一时刻打 4 个流式请求：

- **mlx_lm.server**：TTFT 556, 555, 554, 554 —— **串行队列**。请求按顺序处理，
  每个都要等前面完成才开始（所以 4 个 TTFT 几乎相等：等待时间 = 排队位置 × 单请求时长）；
- **llama-server**（-np 2）：TTFT 93, 897, 1997, 91 —— **slot 交错**。两个请求
  立即开跑（低 TTFT），后两个排到 slot 才开跑（TTFT 随排队深度上涨）。

**没有谁绝对更好**：mlx 的公平排队让所有请求"均匀地慢"；llama 的 slot 让先来者
极快、后来者极慢。交互场景（用户在等第一个字）和批量场景（吞吐优先）会选择
不同的策略——这正是实验 10 并发压测要量化的东西。

### 4.4 一个真实的坑：model 字段不是随便填的

本实验踩过并修掉的坑：openai SDK 的 `model` 字段填 `"local"` 时，llama-server
直接忽略；**mlx_lm.server 却会拿这个名字去 HuggingFace 解析**——解析不到就
重新拉模型，请求悬挂 20 分钟。两个服务的兜底：
脚本统一从 `GET /v1/models` 之外的**已加载路径**显式传 model id（见
`mlx_server.sh` 的 `mlx_mid`），并把这条写进坑清单。

## 5. YAML 关键字段

`configs/serving.yaml`：

```yaml
mlx_server:
  model_dir: "~/models/mlx/Qwen3-4B-Instruct-2507-4bit"  # 社区 4bit（实验 02 下载）
  port: 8933
llama_server:
  model_quant: Q4_K_M     # 实验 05 的甜点档
  slots: 2                # -np 2：并发 slot，实验 10 的主角
  cache_reuse: 256
concurrency:
  workers: 4              # 4 路连发：足以暴露两种排队模型的差异
  max_tokens: 120
```

**坑清单**：
- **端口被孤儿占用时绝不要硬测**：脚本启动前探测端口，被占则如实报错让你清理
  （本系列实测踩过：上一轮失败的孤儿 server 让新一轮实验对着别人的服务测了
  20 分钟）；
- 服务进程必须有**兜底清理**（`cleanup_servers`），任何中途失败都不能留下孤儿；
- 两服务的 `model` 字段语义不同：llama 忽略、mlx 会解析——客户端要按服务端传。

## 6. 文件结构

```
inference/08_mlx_server/
├── README.md                        # 本文件
├── mlx_server.sh                    # 主演示脚本（apply|observe|clean|all）
├── demo_cache_hit.py                # cache 四连问（同实验 07，加 model_id 参数）
├── demo_concurrency.py              # 4 路并发连发：逐请求 TTFT + 总墙钟
├── demo_summary.py                  # 拼装《双框架服务对比卡》
├── configs/
│   └── serving.yaml                 # 双服务参数 + 两组实验设计
├── images/
│   ├── dual-serving.architecture.json  # 图源（Typed JSON IR）
│   ├── dual-serving.html               # 交互版架构图
│   └── dual-serving.svg                # 双主题矢量版（README 内嵌）
└── （结果写往仓库根 results/dual_serving_card.md）
```

## 7. 深入要点

**Q1：mlx 4 路并发的墙钟（2.3s）比 llama（3.6s）还短，能说 mlx 并发更强吗？**
不能直接比。mlx 是串行队列（4×~0.6s），llama 是 2 slot 交错且每 slot 内还并行——
墙钟受 max_tokens、生成长度、slot 数多个变量影响。可比的是**行为模式**：
公平排队 vs slot 交错。要真比吞吐，用同一总生成量压测（实验 10）。

**Q2：为什么 llama-server 的 Q2/Q4 TTFT 只有 60ms 而 mlx 要 140ms？**
命中缓存后 TTFT ≈ 增量 prefill + 首 decode 步。llama 的增量路径更短（无 HF 解析、
slot 命中直接续写）；且它的 prefill 在 Q4_K_M 上实测更快（实验 05/06）。

**Q3：mlx_lm.server 适合生产吗？**
官方注释自述"not recommended for production"——它是单用户取向的简单服务器。
生产化要补：多 worker、请求队列、指标、崩溃恢复。llama-server 在这几项上都
开箱即用，这也是「给 agent 用 llama-server」结论的依据。

**Q4：为什么不用 ollama 当第二位选手？**
ollama 底层就是 llama.cpp（实验 02 已跑通），服务能力与 llama-server 同源但
封装更深、可调参数更少。选 mlx_lm.server 做对比才能覆盖"两种技术栈"而非
"同一栈的两个壳"。

**Q5：这两个服务的差异会传导到实验 10 的压测数据吗？**
会，而且正是要测的东西：并发甜点的位置取决于 slot 数与排队策略。本实验的
TTFT 曲线就是实验 10 在 1 个点上的预览。

## 8. 总结

双框架服务对比卡收口了"量化与双框架"阶段：GGUF+llama.cpp 赢在服务能力，
MLX 赢在本机开发体验，两者用同一套 OpenAI 方言、同一份基线思维完成对比。
下一阶段进入推理优化的底层账本——实验 09：[KV Cache 原理与实验](../09_kv_cache/README.md)，
把实验 04 里"长上下文峰值内存更高"的那笔账算细。
