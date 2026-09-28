# 08 · MLX server 与双框架对比：同一套实验打两个服务

> Mac 上的另一条技术栈 MLX 也有自己的服务器。本篇把**同一套实验**（同前缀 cache 四连问 + 4 路并发连发）分别打向两个 OpenAI 兼容服务（接口遵循 OpenAI 的 /v1 规范、openai SDK 可直连），产出《双框架服务对比卡》——「日常用哪个、给 agent 用哪个」从此有数据背书。

## Background

实验 07 见识了 llama-server 的 prompt cache（前缀缓存）。但 MLX 阵营也有服务器（mlx_lm.server），两个框架各有拥趸，选型常常靠信仰站队。

服务端核心能力——cache 行为、并发模型——恰恰是最难靠文档判断的：同样是「4 个并发请求」，排队策略不同会让 TTFT（Time To First Token，首 token 延迟；token 是模型读入和生成文本的最小单位，约一个词或半个汉字）曲线完全不同。

可靠的比较只有一种做法：同一套实验、同一套口径打两个服务。基线卡（用同一口径记录关键指标、供前后对比的数据卡）思维（实验 04/07）由此延续到服务层。

## What

双框架对比 = 同一个客户端、同一套实验，分别打两个 OpenAI 兼容服务：mlx_lm.server（:8933，加载 MLX 4bit）

与 llama-server（:8932，加载 GGUF——llama.cpp 生态的量化模型文件格式；量化指把模型权重压缩到 4bit 等更低精度以省内存——的 Q4_K_M 量化档，`-np 2` 并发槽位 + cache-reuse 前缀复用）。

协议相同，差异全在服务端能力。

可以把两个服务想象成两家出租车公司：车型（模型能力）相近，调度规则（缓存/并发/排队）才是分水岭。但和打车不同的是，调度差异会直接体现在每个请求的首字延迟数据里，可以被精确测量。

| 实验 | 测什么 | 暴露的差异 |
|---|---|---|
| cache 四连问 | 同前缀第二问的 TTFT | 缓存命中路径长短 |
| 4 路并发 | 逐请求 TTFT + 墙钟 | 排队策略 |

TTFT（首 token 延迟）与墙钟（全部请求完成的总时长）是本篇的两个核心指标。

## When to Use

典型场景：

- 技术栈选型：决定日常推理与 agent 服务各用哪个框架，用数据代替站队；
- 理解并发模型差异：串行队列与 slot（并发时各自独立持有一份 KV 缓存——模型推理时为已处理上下文保存的中间结果缓存——的上下文槽位）交错两种形态对 TTFT 的影响，一张表看清；
- 延续基线思维：任何服务端改动（换框架、调 slot 数）前后做同口径对比。

何时不用它：

- 只用一个框架且不打算换 → 对比没有决策价值；
- 需要生产级并发能力 → 两个都不够（见 Q3），直接评估 vLLM 级方案。

| | mlx_lm.server | llama-server |
|---|---|---|
| 定位 | 单用户简单服务器 | 开箱即用的生产级服务 |
| 缓存 | 有前缀复用 | slot 级缓存 + 块级复用 |
| 并发 | 串行队列 | slot 交错 |

## Quick Start

前置条件：实验 02 的 MLX 4bit 与实验 05 的 Q4_K_M GGUF 就绪；全流程约 6~8 分钟。

```bash
cd inference/08_mlx_server
./mlx_server.sh            # 默认 all：备权重 → mlx 上半场 → llama 下半场 → 对比卡
./mlx_server.sh observe    # 可重复重跑（约 6~8 分钟）
./mlx_server.sh clean      # 杀残留进程 + 清 tmp/
```

对比卡（真实数据）：

| 指标 | MLX server | llama-server |
|---|---|---|
| cache 命中（Q1→Q4 TTFT） | 222 → 141 → 131 → 141 ms | 134 → 62 → 61 → 60 ms |
| 4 路并发 | 墙钟 2.3s（TTFT: 556, 555, 554, 554 ms） | 墙钟 3.6s（TTFT: 93, 897, 1997, 91 ms） |

诚实预期：产物写入仓库根 `results/dual_serving_card.md`；你的机器绝对数字会不同，但两种排队模式的形态（mlx 四个 TTFT 几乎相等 vs llama 两极分化）应复现。数字怎么看，见下面两节读数。

## How It Works

### 读数一：cache 两家都有，但形态不同

两家命中后 TTFT 都显著下降（mlx 222→~140ms，llama 134→~60ms）。

llama-server 绝对值更低：Q4_K_M 量化 + Metal（Apple 的 GPU 编程接口）上它的 prefill（预填充：把整段输入一次性算入缓存的阶段）更快，且 slot 级缓存命中路径更短。mlx_lm.server 也做了前缀复用——「简单服务器没有缓存」的刻板印象可以扔掉。

### 读数二：并发模型是本质差异

同一时刻打 4 个流式请求：

- **mlx_lm.server**：TTFT 556, 555, 554, 554 —— **串行队列**。请求按顺序处理，每个都要等前面完成才开始（所以 4 个 TTFT 几乎相等：等待时间 = 排队位置 × 单请求时长）；
- **llama-server**（-np 2）：TTFT 93, 897, 1997, 91 —— **slot 交错**。两个请求立即开跑（低 TTFT），后两个排到 slot（独立持有 KV 序列的上下文槽）才开跑（TTFT 随排队深度上涨）。

没有谁绝对更好：mlx 的公平排队让所有请求「均匀地慢」；llama 的 slot 让先来者极快、后来者极慢。交互场景（用户在等第一个字）和批量场景（吞吐优先）会选择不同的策略——这正是实验 10 并发压测要量化的东西。

### 一个真实的坑：model 字段不是随便填的

openai SDK 的 `model` 字段填 `"local"` 时，llama-server 直接忽略；**mlx_lm.server 却会拿这个名字去 HuggingFace（开源模型与数据集的托管平台）解析**——解析不到就重新拉模型，请求悬挂 20 分钟。

兜底：脚本统一从已加载路径显式传 model id（见 `mlx_server.sh` 的 `mlx_mid`）。

### YAML 关键字段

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

## Pitfalls & Q&A

真实踩过的坑：

- **端口被孤儿占用时绝不要硬测**：脚本启动前探测端口，被占则如实报错让你清理（本系列实测踩过：上一轮失败的孤儿 server 让新一轮实验对着别人的服务测了 20 分钟）；
- 服务进程必须有**兜底清理**（`cleanup_servers`），任何中途失败都不能留下孤儿；
- 两服务的 `model` 字段语义不同：llama 忽略、mlx 会解析——客户端要按服务端传。

**Q1：mlx 4 路并发的墙钟（2.3s）比 llama（3.6s）还短，能说 mlx 并发更强吗？**不能直接比。

mlx 是串行队列（4×~0.6s），llama 是 2 slot 交错且每 slot 内还并行——墙钟受 max_tokens、生成长度、slot 数多个变量影响。可比的是**行为模式**：公平排队 vs slot 交错。要真比吞吐，用同一总生成量压测（实验 10）。

**Q2：为什么 llama-server 的 Q2/Q4 TTFT 只有 60ms 而 mlx 要 140ms？**命中缓存后 TTFT ≈ 增量 prefill + 首 decode（逐 token 生成阶段）步。

llama 的增量路径更短（无 HF 解析、slot 命中直接续写）；且它的 prefill 在 Q4_K_M 上实测更快（实验 05/06）。

**Q3：mlx_lm.server 适合生产吗？**官方注释自述 "not recommended for production"——它是单用户取向的简单服务器。

生产化要补：多 worker、请求队列、指标、崩溃恢复。llama-server 在这几项上都开箱即用，这也是「给 agent 用 llama-server」结论的依据。

**Q4：为什么不用 ollama 当第二位选手？**
ollama 底层就是 llama.cpp（实验 02 已跑通），服务能力与 llama-server 同源但封装更深、可调参数更少。选 mlx_lm.server 做对比才能覆盖「两种技术栈」而非「同一栈的两个壳」。

**Q5：这两个服务的差异会传导到实验 10 的压测数据吗？**
会，而且正是要测的东西：并发甜点的位置取决于 slot 数与排队策略。本实验的 TTFT 曲线就是实验 10 在 1 个点上的预览。
