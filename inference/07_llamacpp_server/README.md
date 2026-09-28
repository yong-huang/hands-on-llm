# 07 · llama.cpp server：OpenAI 兼容端点 + prompt cache 命中实测

> 把 Q4_K_M（4bit 量化档，实验 05 选出的体积/速度甜点）挂成常驻服务，用官方 openai SDK（OpenAI 出的 Python 客户端库）调它——云端 OpenAI 换成你 Mac 上的 llama-server，客户端代码一行不改。然后回答服务化的第一个真问题：**同一份长系统提示词，第二个请求能不能少算一遍？** prompt cache 会给出 4 倍的答案。

## Background

前六个实验的形态都是「一个脚本跑一次」：要用模型就加载、跑完就退出。这对实验够用，对应用集成不够——聊天应用、批处理任务需要的是常驻服务：进程不退、端口常开、按请求响应。

接服务的第一道门槛是协议。各家推理服务（vLLM、Ollama、云端）都讲同一种方言：OpenAI 兼容 API（请求/响应格式与 OpenAI 官方一致）。学会打这一个端点，换后端客户端代码不用改。

服务化之后第一个值得优化的点随之出现：TTFT（首 token 延迟）的主要构成是 prefill（把整段提示词算一遍）。服务端最常见的请求形态恰恰是「同一份长系统提示词 + 尾部不同的问题」——第二问能不能别把系统提示词再算一遍？llama-server 的 prompt cache（前缀缓存）就是答案。

## What

llama-server 是 llama.cpp（本地运行大模型的 C++ 推理引擎）自带的 HTTP 推理服务：把 GGUF（llama.cpp 使用的模型权重文件格式）权重挂成 `/v1/chat/completions` 端点，OpenAI SDK 直连。

它的缓存机制是 slot（独立持有一段 KV 序列的上下文槽；KV cache 指模型逐 token 生成为记住前文而缓存的键值对）：最近的请求前缀留在 slot 里，同前缀的新请求直接复用，prefill 从整段缩到增量。

可以把 TTFT 想象成「prefill 长度 × 单价」的账单：cache 的作用是把「长度」抹到只剩新增的几个 token。但和真正免单不同的是，命中后仍要付增量 prefill 与一次 decode（逐 token 生成阶段，与 prefill 相对）的钱——TTFT 有不为零的下限。

| 部件 | 作用 | 本篇参数 |
|---|---|---|
| `/v1` 端点 | OpenAI 兼容 API | 端口 8932 |
| slot | 持有 KV 序列的槽 | `-np 2` 两个 |
| prompt cache | 前缀 KV 复用 | `--cache-reuse 256` |

## When to Use

典型场景：

- 应用集成本地推理：聊天/批处理应用经 OpenAI SDK 调本地端点，与调云端代码同构；
- 长系统提示词的服务：多轮对话、RAG 模板（RAG：检索增强生成，把检索到的资料拼进提示词再提问）这类「前缀大体相同、尾部不同」的流量，cache 收益最大；
- 为并发压测铺路：本篇的单用户 cache 命中是实验 10 并发压测的对照组。

何时不用它：

- 单人一次性问答 → 实验式脚本或 `ollama run` 更省事；
- 需要跨请求并发共享前缀池 → llama-server 无此能力（见 Q3），那是 vLLM 的领域。

| 形态 | 适合 | 特点 |
|---|---|---|
| 脚本直跑（实验 02-06） | 实验、单次任务 | 无常驻进程 |
| ollama | 个人日常使用 | 托管简单 |
| llama-server（本篇） | 应用集成、可调参 | OpenAI 兼容 + 缓存可控 |

## Quick Start

前置条件：实验 05 的 Q4_K_M GGUF 就绪；服务参数（端口 8932、ctx 8192（上下文长度上限）、-np 2、--cache-reuse 256）声明在 `configs/server.yaml`，脚本照单执行。

```bash
cd inference/07_llamacpp_server
./llamacpp_server.sh            # 默认 all：备权重 → 起服务 → 两幕实验 → 收服务
./llamacpp_server.sh observe    # 可重复重跑（端口被占会自动复用现有服务）
./llamacpp_server.sh clean      # 杀残留进程 + 清 tmp/
```

第一幕：官方 openai SDK 接本地端点的真实输出：

```
[1] 非流式：一次拿全量回答
    Prefill（预填充）是指在大语言模型推理过程中，预先将输入文本的一部分（如用户
    问题的前缀）输入模型，以减少后续生成时的计算开销，提升响应速度。
    usage: prompt=16 completion=45 tokens
[2] 流式：逐 token 接收（TTFT = 首块到达时间）
    TTFT=41ms  chunks=44  total=1.67s
```

第二幕：prompt cache 命中实验。四个问题共享同一段约 250 token 的系统提示词，顺序发送：

| 请求 | TTFT | 说明 |
|---|---|---|
| Q1 TTFT 由什么决定？ | **513 ms** | 全价：整段前缀首次 prefill |
| Q2 decode 阶段的瓶颈是算力还是带宽？ | **128 ms** | 命中：前缀 KV 复用 |
| Q3 continuous batching 解决什么问题？ | **139 ms** | 命中 |
| Q4 为什么 prefix cache 能降低首字延迟？ | **132 ms** | 命中 |

诚实预期：513ms → 128ms，命中后快 4.0 倍（数据由 `demo_cache_hit.py` 自动计算）。重启服务（或换端口）让 slot 清空，Q1 的 513ms 会复现；把系统提示词改一个字再问，TTFT 回到全价——缓存按前缀逐 token 匹配，一字之差就失效。

## How It Works

### OpenAI 兼容的全部含义

`base_url` 从 `https://api.openai.com/v1` 换成 `http://127.0.0.1:8932/v1`，其余代码与调用云端完全一致。学会这一个端点，vLLM/Ollama/云端全部通吃（实验 08 立刻复用）。

### slot：并发与缓存的交汇点

`-np 2` 把上下文切成两个 slot，每个 slot 独立持有 KV 序列。本实验单请求顺序发送所以永远落在同一 slot；一旦并发，请求可能分到不同 slot，前缀缓存随之失效——这就是「缓存命中」与「并发能力」的取舍，实验 10 用梯度压测量化它。

### `--cache-reuse 256`：块级复用

默认按完整前缀匹配，`--cache-reuse 256` 允许按 256 token 的块粒度复用部分前缀（两个请求前 80% 相同也能吃到缓存）。多轮对话里系统提示词+历史消息就是这种「大体相同、尾部不同」的形态。

### YAML 关键字段

`configs/server.yaml`：

```yaml
server:
  model_quant: Q4_K_M     # 直接引用实验 05 的甜点档，不重复声明路径
  port: 8932              # 避开 8080 常用位；clean 只杀自己起的 PID
  ctx: 8192               # 上下文上限 = KV cache 预算，实验 09 算细账
  slots: 2                # -np 2：并发 slot 数
  cache_reuse: 256        # 块级前缀复用粒度
cache_experiment:
  system_prefix: >-       # 长而稳定的前缀故意放 system：这是 cache 的最佳实践
  questions: [...]        # 四问只有尾部不同，命中/未命中的对照就靠这个设计
```

## Pitfalls & Q&A

真实踩过的坑：

- 客户端 `model` 字段别瞎填——llama-server 会忽略它，但有的服务端（实验 08 的 mlx_lm.server）会去 HuggingFace 解析不存在的模型名，直接 401。本实验的客户端统一从 `GET /v1/models` 解析真实模型名；
- 首问 TTFT 每次都是全价：别拿它当服务性能指标，生产监控看的是命中后的分布。

**Q1：命中后为什么还要 128ms 而不是 0？**
缓存只省掉「前缀」的 prefill；本次请求新增的问题 token、整轮 decode、以及采样/传输开销都在。TTFT 的下限不是 0，是「增量 prefill + 一个 decode 步」。

**Q2：为什么流式 TTFT（41ms）比 cache 实验的首问（513ms）小得多？**
第一幕的 prompt 只有十几个 token，prefill 自然快；第二幕故意用 250 token 的系统提示词放大 prefill 的存在感。两个数字不矛盾——TTFT 永远正比于你让它读多少。

**Q3：`-np 2` 会不会让 cache 失效？**会分散。请求按负载分到 slot，同前缀的两个并发请求大概率落在不同 slot 各算一遍。

llama-server 没有跨 slot 的共享前缀池（那是 vLLM 的 PagedAttention + prefix hashing——按页共享前缀 KV 的机制——的领域），这是单机服务的边界，也是实验 12 选型笔记里的关键差异点。

**Q4：`--temp 0` 了为什么四问回答长度还不一样？**
temp=0 决定「每一步选谁」，不决定「问什么」。四个问题本身不同，回答长度自然不同；chunks 数反映的是各自回答的 token 数。

**Q5：api_key="not-needed" 安全吗？**
本地回环（127.0.0.1）上无所谓；对外暴露时 llama-server 支持 `--api-key` 校验。任何推理服务上线前都别裸奔在 0.0.0.0。
