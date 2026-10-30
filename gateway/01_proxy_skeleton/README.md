# 01 · 反向代理骨架：透传与 SSE 流式转发

> 本篇是 AI Gateway 系列（31 实验）的第一块骨头：把一个对客户端装作 OpenAI 服务、
> 对上游装作 HTTP 客户端的反向代理立起来。
>
> 实测：非流式整包透传、流式 602 个 SSE 事件拼接与非流式回答逐字符一致
> （temp=0，temperature 归零关掉采样随机性，两次输出才可复现比对）、4 次请求
> X-Request-Id 全部唯一、串行附加延迟 3.97ms——后续 30 个实验的鉴权、路由、
> 限流全部挂在这副骨架上。

## Background

在没有网关的机器上，调用本地模型的路径是客户端直连推理服务：openai SDK 把
`base_url` 指向 ollama 的 11434 端口，请求原样到达、响应原样返回。

这个直连形态在一个客户端配一个服务时最简单，但多一个调用方就多一份配置漂移：
密钥散落在各处、没有统一的请求日志、想限流只能改每个客户端、换后端（ollama 换
llama-server）意味着改所有调用方的配置。

AI Gateway（AI 网关）由此而来：在客户端与所有推理服务之间放一个统一入口，把
鉴权、路由、限流、计量、可观测收拢到一处。nginx 之于 Web 服务，就是网关之于
LLM 服务——外加 LLM 特有的流式与 token 维度。

流式走 SSE（Server-Sent Events，服务器推送事件流）：服务端在一个 HTTP 响应里
持续写出一行行小消息，客户端边收边读——LLM 的流式输出就是用它传的。

本系列从最薄的一层开始造：只做透传（原样转发：中间层不读不改内容，字节来什么
发什么）与流式转发，每个后续实验往骨架上挂一个新模块。

## What

反向代理（reverse proxy）是一种替服务端收请求的中间层：客户端以为自己在和服务
对话，实际对端是代理，代理再把请求转给真正的服务。

可以把 minigw 想象成公司前台：访客（客户端）只认识前台，前台把访客引到真正办公
的同事（上游）。但和前台不同的是，流式请求要求前台「边引路边递话」——上游每产
出一段文本就要原样转述给访客，一个字节都不能丢。

本篇产出两个模块（`gateway/minigw/` 包，31 个实验共同生长的载体）：

| 模块 | 职责 | 关键机制 |
|:---|:---|:---|
| `proxy.py` | FastAPI 壳：`/v1/chat/completions` + `/health` | httpx keepalive 连接池、`aiter_raw` 字节级转发、X-Request-Id 注入、TTFT（首 token 时间）计时 |
| `sse.py` | SSE 解析器雏形（客户端侧） | 空行分事件、增量 UTF-8 解码（跨 chunk 汉字不乱码） |

![minigw 反向代理骨架数据流](images/proxy-skeleton.dataflow.svg)

> 🌐 **交互版**：本地打开 [`images/proxy-skeleton.dataflow.html`](images/proxy-skeleton.dataflow.html)。
> 主路径 SDK → minigw → ollama → SSE 逐字节回流；右下是四断言验收，下方是连接池。

## When to Use

典型场景：

- **多调用方共用一个本地推理服务**：统一入口拿到统一请求 ID 与日志，为排障建立
  单一事实来源；
- **本系列的骨架地基**：后续实验的重试（07）、限流（09）、缓存（14-15）都以中间件
  形态插进这条管线；
- **读懂反代的 LLM 特化版**：SSE 透传是 vLLM/Envoy/Kong AI 网关共享的核心路径。

何时不用：单人单客户端单上游，直连更简单；生产部署——本骨架没有鉴权、限流与
优雅退出，那是实验 04/09 与 23 的内容。

| 方案 | 差异 | 什么时候选它 |
|:---|:---|:---|
| 直连上游 | 零中间层 | 单客户端、无治理诉求 |
| nginx 反代 | 成熟通用，但不懂 LLM 流式语义 | 静态转发、TLS 终结 |
| minigw | 每个模块为 LLM 流量定制且亲手可改 | 学习 + 本系列后续 30 个实验的载体 |

## Quick Start

前置：ollama 已运行且拉好 `qwen3:4b`（`ollama list` 可见）；Python 用仓库统一的
llmlab venv（fastapi/httpx 已备）。

k6（负载测试工具）用于验收 ④，`k6 version` 可见即已装——没装时可先跑
`./proxy_skeleton.sh observe` 冒烟，不依赖 k6。

```bash
cd gateway/01_proxy_skeleton
./proxy_skeleton.sh            # 默认 all：apply（起网关→四断言→退网关）+ observe 冒烟
./proxy_skeleton.sh observe    # 只起网关 + curl 冒烟（非流式一条 + SSE 前 10 行）
./proxy_skeleton.sh clean      # 删除验收报告
```

apply 阶段真实输出（节选）：

```
=====> [apply] 验收 ①②③：透传 / 流式一致性 / Request-Id
  ✅ 非流式经网关返回 200：status=200
  ✅ 回答非空（reasoning+content 合并口径）：「嗯，用户让我用一句话解释什么是反向代理。首先，我…」
  ✅ 流式拼接与非流式逐字符一致
  ✅ SSE 事件数 > 1（确实是流）：602 个事件
  ✅ 4 次请求 Request-Id 全部存在且互不相同：4/4 唯一
       附加延迟（串行 p50 差）= 3.97 ms（达标）
```

观察网关的结构化日志（observe 阶段末尾，节选；每请求至少一行——流式请求两行：
首字节一行、结束一行）：

```
{"request_id": "gw-678d92259d35ef1d", "path": "/v1/chat/completions", "stream": false, "status": 200, "ttft_ms": null, "total_ms": 5959.3, "ts": "2026-10-28T23:31:03"}
{"request_id": "gw-fbbad99fcf40b88b", "path": "/v1/chat/completions", "stream": true, "status": 200, "ttft_ms": 35.7, "ts": "2026-10-28T23:31:03"}
{"request_id": "gw-fbbad99fcf40b88b", "path": "/v1/chat/completions", "stream": true, "status": 200, "ttft_ms": 35.7, "total_ms": 98.8, "ts": "2026-10-28T23:31:03"}
```

诚实预期：qwen3 是思考模型，思考文本在上游的 `reasoning` 字段、正文在
`content`——`max_tokens` 太小时正文为空，冒烟会打印思考节选，这不是故障。
四断言的完整数据落盘在 `results/gateway_01_proxy_card.md`。

## How It Works

### 一条非流式请求的生命周期

`chat_completions` 收到请求后做四件事：生成请求 ID（`gw-` 前缀；客户端已带
`X-Request-Id` 则尊重）、判断是否流式、从 keepalive 连接池发起上游请求、把上游
字节原样装进 `Response` 返回。

全程不解释内容——上游是 JSON 原样回，是错误体也原样回。

### 流式：先拿响应头，再逐字节转发

流式路径的关键是 `client.send(req, stream=True)`：它只等到响应头就返回，状态码
此刻已知——上游 404/500 能原样透传给客户端，不会先回 200 再在流里出错。之后的
`aiter_raw()` 逐块产出上游原始字节，`StreamingResponse` 原样 yield：

```python
up_resp = await client.send(up_req, stream=True)
async def relay():
    async for chunk in up_resp.aiter_raw():
        yield chunk      # 字节级转发：不解析、不重组、不丢一个字节
```

为什么用 `aiter_raw` 而不是 `aiter_lines`：后者按行解码重组，会把上游的 chunk
边界抹掉——透传层的保真目标恰恰是「上游发什么字节、客户端就收什么字节」。

### 连接池与两个计时

`httpx.AsyncClient` 常驻在 FastAPI 的 lifespan（应用启动/关闭钩子：启动时建、
关闭时销毁的对象都挂在这里）里，keepalive 复用省掉每请求的 TCP
建连——这是 p50（中位数：一半请求的耗时不高于它）的第一道保障。

日志行 `ttft_ms`（首字节时间）只在流式出现，`total_ms`（总耗时）两者都有；
验收 ④ 的 3.97ms 就来自两条路径的 p50 对比。

### SSE 解析器：跨 chunk 的汉字不乱码

`sse.py` 的 `SSEDecoder.feed()` 接收任意切分的字节块：事件以空行分隔、`data:`
行合成消息、冒号开头是注释。汉字的 3 个 UTF-8 字节可能被网络切在两块里，增量
解码器会 hold 住半截字节等下一块——与 engine 实验 15 引擎侧的「稳定前缀」策略
同源，只是位置在客户端。

## Pitfalls & Q&A

真实踩过的坑：

- **本机 grep 是 ugrep，`grep -q` 管道在 pipefail 下必炸**：`-q` 匹配即退出并
  关闭管道，生产端 `ollama list` 收到 SIGPIPE（退出码 141），pipefail 把整条管道
  判负——「模型明明在却报缺少」。解法：能用退出码就不用 grep 管道。
- **bash 变量后跟全角标点**：`echo "$MODEL：…"` 里的全角冒号被旧 bash 吞进变量名，
  报 `MODEL\ufffd: unbound variable`。解法：全部写成 `${MODEL}`。
- **空串恒等的假一致**：验收 ② 最初在两侧文本都为空时也判「一致」。解法：先断言
  两侧非空，再比逐字符——防测试逻辑 vacuous pass。
- **k6 v2 摘要取数变了**：默认分位只有 `p(90)/p(95)`（p50 要 `summaryTrendStats`
  里声明 `med`），counter 的计数在 `metrics.iterations.values.count`。
- **30 并发量不出毫秒级开销**：并发下 p50 被上游内部排队主导，两次独立测量的差
  全是运行间噪声（实测出现过 -32.7ms）。解法：附加延迟用 VU=1 串行口径判定，
  30 并发对只作吞吐背景记录。

**Q1：为什么透传层不解析 SSE，而 sse.py 又写了一个解析器？** 转发热路径的目标是
保真与低开销，字节级透传两者兼得；解析器放在需要理解内容的两侧——客户端验收
（本篇）与后续的响应变换（实验 19）、流式深水区（实验 25）。同一份协议知识，
两个消费位置。

**Q2：X-Request-Id 为什么由网关生成，而不是透传客户端的？** 两个都做：客户端带
了就尊重（跨服务追踪的标准做法），没带就生成。全链路日志、审计、追踪（实验 20/22）
都以它为主键，所以入口必须保证「一定有」。

**Q3：附加延迟 3.97ms 都花在哪了？** FastAPI/uvicorn 的 HTTP 解析、httpx 连接池
出栈入栈、请求 ID 生成与日志行写出。它是个常数底座——实验 27 的性能工程会把它
再压低 40%，实验 09 的限流、15 的语义缓存则会在其上叠加各自的开销。

**Q4：这条骨架与 nginx / Envoy 的对应关系？** `proxy.py` ≈ nginx 的
`proxy_pass` + Envoy 的 network filter；`aiter_raw` 转发 ≈ Envoy 的 straight
proxy。

区别在扩展方式：它们用 C/Lua/Wasm，minigw 用 Python 中间件——后续每个实验的
新能力都对应一项网关特性。
