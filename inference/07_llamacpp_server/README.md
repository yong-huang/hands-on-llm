# 07 · llama.cpp server：OpenAI 兼容端点 + prompt cache 命中实测

> 前六个实验都是「一个脚本跑一次」，这学期开始像样了：把 Q4_K_M 挂成常驻服务，
> 用官方 openai SDK 调它——云端 OpenAI 换成你 Mac 上的 llama-server，客户端代码
> 一行不改。然后回答服务化第一个真问题：**同一份长系统提示词，第二个请求能不能
> 少算一遍？** prompt cache 会给出 4 倍的答案。

## 1. 为什么需要它

- **OpenAI 兼容是推理服务的通用方言**：学会打这一个端点，vLLM/Ollama/云端全部
  通吃（实验 08 立刻复用）。
- **TTFT 的主要构成是 prefill**：服务端最常见的优化就是别重复 prefill——
  llama-server 的 slot 会保留最近请求的 KV，同前缀请求直接复用。
- **为并发压测铺路**：本实验的单用户 cache 命中是实验 10 并发压测的对照组。

## 2. 总览：核心机制一图看懂

![同前缀两连问的时序](images/cache-hit.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/07_llamacpp_server/images/cache-hit.html)
> （或本地打开 [`images/cache-hit.html`](images/cache-hit.html)）。

**怎么看这张图**：上半段是第一问的全价流程（查缓存未命中 → prefill 整段
~250 token → 写入 slot KV → 流式返回）；下半段第二问只多了一步「查前缀：命中 ✓」，
prefill 从整段缩到新增的十几个 token——TTFT 就是从这里掉下来的。

**心智模型一句话**：TTFT ≈ prefill 长度 × 单价，cache 把「长度」抹到只剩增量。

## 3. 快速开始

```bash
cd inference/07_llamacpp_server
./llamacpp_server.sh            # 默认 all：备权重 → 起服务 → 两幕实验 → 收服务
./llamacpp_server.sh observe    # 幂等重跑（端口被占会自动复用现有服务）
./llamacpp_server.sh clean      # 杀残留进程 + 清 tmp/
```

服务参数（端口 8932、ctx 8192、-np 2、--cache-reuse 256）声明在
`configs/server.yaml`，脚本照单执行。

## 4. 核心概念

### 4.1 第一幕：官方 openai SDK 接本地端点（真实输出）

```
[1] 非流式：一次拿全量回答
    Prefill（预填充）是指在大语言模型推理过程中，预先将输入文本的一部分（如用户
    问题的前缀）输入模型，以减少后续生成时的计算开销，提升响应速度。
    usage: prompt=16 completion=45 tokens
[2] 流式：逐 token 接收（TTFT = 首块到达时间）
    TTFT=41ms  chunks=44  total=1.67s
```

`base_url` 从 `https://api.openai.com/v1` 换成 `http://127.0.0.1:8932/v1`，
其余代码与调用云端完全一致——这就是「OpenAI 兼容」的全部含义。

### 4.2 第二幕：prompt cache 命中实验（本实验的高潮）

四个问题共享同一段约 250 token 的系统提示词，顺序发送：

| 请求 | TTFT | 说明 |
|---|---|---|
| Q1 TTFT 由什么决定？ | **513 ms** | 全价：整段前缀首次 prefill |
| Q2 decode 阶段的瓶颈是算力还是带宽？ | **128 ms** | 命中：前缀 KV 复用 |
| Q3 continuous batching 解决什么问题？ | **139 ms** | 命中 |
| Q4 为什么 prefix cache 能降低首字延迟？ | **132 ms** | 命中 |

**结论：513ms → 128ms，命中后快 4.0 倍**（数据由 `demo_cache_hit.py` 自动计算）。
验证方法：重启服务（或换端口）让 slot 清空，Q1 的 513ms 会复现；把系统提示词改
一个字再问，TTFT 回到全价——缓存按前缀逐 token 匹配，一字之差就失效。

### 4.3 slot：并发与缓存的交汇点

`-np 2` 把上下文切成两个 slot，每个 slot 独立持有 KV 序列。本实验单请求顺序
发送所以永远落在同一 slot；一旦并发，请求可能分到不同 slot，前缀缓存随之失效
——这就是「缓存命中」与「并发能力」的取舍，实验 10 用梯度压测量化它。

### 4.4 `--cache-reuse 256`：块级复用

默认按完整前缀匹配，`--cache-reuse 256` 允许按 256 token 的块粒度复用部分前缀
（两个请求前 80% 相同也能吃到缓存）。多轮对话里系统提示词+历史消息就是这种
「大体相同、尾部不同」的形态。

## 5. YAML 关键字段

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

**坑清单**：
- 客户端 `model` 字段别瞎填——llama-server 会忽略它，但有的服务端（实验 08 的
  mlx_lm.server）会去 HuggingFace 解析不存在的模型名，直接 401。本实验的客户端
  统一从 `GET /v1/models` 解析真实模型名；
- 首问 TTFT 每次都是全价：别拿它当服务性能指标，生产监控看的是命中后的分布。

## 6. 文件结构

```
inference/07_llamacpp_server/
├── README.md                        # 本文件
├── llamacpp_server.sh               # 主演示脚本（apply|observe|clean|all）
├── demo_openai_client.py            # 第一幕：SDK 非流式 + 流式（TTFT 测量）
├── demo_cache_hit.py                # 第二幕：同前缀四连问，自动算命中倍数
├── configs/
│   └── server.yaml                  # 服务参数 + cache 实验设计（声明式）
└── images/
    ├── cache-hit.sequence.json      # 图源（Typed JSON IR）
    ├── cache-hit.html               # 交互版时序图
    └── cache-hit.svg                # 双主题矢量版（README 内嵌）
```

## 7. 深入要点

**Q1：命中后为什么还要 128ms 而不是 0？**
缓存只省掉「前缀」的 prefill；本次请求新增的问题 token、整轮 decode、以及
采样/传输开销都在。TTFT 的下限不是 0，是「增量 prefill + 一个 decode 步」。

**Q2：为什么流式 TTFT（41ms）比 cache 实验的首问（513ms）小得多？**
第一幕的 prompt 只有十几个 token，prefill 自然快；第二幕故意用 250 token 的
系统提示词放大 prefill 的存在感。两个数字不矛盾——TTFT 永远正比于你让它读多少。

**Q3：`-np 2` 会不会让 cache 失效？**
会分散。请求按负载分到 slot，同前缀的两个并发请求大概率落在不同 slot 各算一遍。
llama-server 没有跨 slot 的共享前缀池（那是 vLLM PagedAttention + prefix
hashing 的领域），这是单机服务的边界，也是实验 12 选型笔记里的关键差异点。

**Q4：`--temp 0` 了为什么四问回答长度还不一样？**
temp=0 决定「每一步选谁」，不决定「问什么」。四个问题本身不同，回答长度自然
不同；chunks 数反映的是各自回答的 token 数。

**Q5：api_key="not-needed" 安全吗？**
本地回环（127.0.0.1）上无所谓；对外暴露时 llama-server 支持 `--api-key` 校验。
任何推理服务上线前都别裸奔在 0.0.0.0。

## 8. 总结

模型变成服务只需一条命令，真正的内容在协议与缓存语义：OpenAI 兼容让客户端零
成本迁移，slot + 前缀缓存把重复 prefill 的税退给你。下一实验把另一位选手请上
同一张擂台——实验 08：[MLX server 与双框架对比](../08_mlx_server/README.md)，
同一套 cache 与并发实验，看两个生态各自的答案。
