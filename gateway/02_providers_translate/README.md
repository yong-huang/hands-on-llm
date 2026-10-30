# 02 · 三供应商起立与协议翻译：统一 OpenAI 门面，三副原生面孔

> 本篇让 minigw 学会「见什么人说什么话」：客户端永远只说 OpenAI 格式，网关内部
> 为每个上游配一名翻译官（adapter，适配器——把一种接口的请求/响应/错误翻译成
> 另一种格式的中间件）。
>
> 实测：3 供应商 × 10 条中英请求 30/30 通过统一 schema 校验、同一 prompt
> （temp=0，temperature 归零关掉采样随机性）三家回答的结束原因
> （finish_reason，OpenAI 对「生成为什么结束」的字段名）全为 stop。
>
> 三种上游故障归一成同一 error 信封；每家流式拼接与非流式逐字符一致。

## Background

客户端直连上游时，说哪门子话由上游决定：ollama 的原生对话在 `/api/chat`，流式
回复是 NDJSON（每行一个独立 JSON 对象的流，不是 SSE）；llama.cpp 的原生补全在
`/completion`，吃的是裸 prompt 字符串。

mlx_lm.server 说着 OpenAI 方言却有四个怪癖（model 字段语义、流式注释行、chunk
泄露路径、错误形状，见 Pitfalls Q1）。接 N 家上游，客户端就要维护 N 套请求/
响应/错误处理代码。

痛点在差异最细的地方：同样是「生成结束的原因」，ollama 叫 `done_reason`、
llama.cpp 叫 `stop_type`、OpenAI 叫 `finish_reason`。

token 用量三家三个字段名；错误体两家是裸字符串、一家是嵌套对象。

协议翻译层由此而来：在网关内部为每个上游设一个 adapter，对外只暴露一套统一
schema。客户端面向 minigw 编程一次，上游随便换——这是实验 01「统一入口」之后
的第二块地基：统一语义。

## What

每个 adapter 做三次翻译：请求（OpenAI → 上游原生）、响应（原生 → 统一
schema）、错误（各家形状 → 统一信封）。

可以把 adapter 想象成驻外翻译官：客户端对网关说的每句话原样转达，但翻译官递给
上游的是当地公文，收到的批文也先译回本国格式——但和人类翻译不同的是，流式场景
下翻译官必须逐句同声传译，一个 token 都不能攒到最后。

三家的翻译对照（全部探活实测）：

| 上游 | 端点 | finish 来源 | usage 来源 | 独有坑 |
|:---|:---|:---|:---|:---|
| ollama 原生 | `POST /api/chat` | `done_reason` | `eval_count` / `prompt_eval_count` | 思考在 `message.thinking`；流式是 NDJSON |
| llama.cpp 原生 | `POST /completion` | `stop_type` | `tokens_predicted` / `tokens_evaluated` | 吃裸 prompt（须手工拼成 ChatML——Qwen 系对话模板，用 `<\|im_start\|>角色\n…<\|im_end\|>` 标出每轮边界）；完全忽略 model 字段 |
| mlx_lm.server | `POST /v1/chat/completions` | 原生 OpenAI | 原生 OpenAI | model 要完整本地路径；流式先吐 `: keepalive` 注释行 |

统一 schema 用 pydantic（Python 的数据校验库，声明字段即得校验器）定义在
`minigw/providers/base.py`，三条路由共用：

![minigw 多供应商协议翻译](images/providers-translate.architecture.svg)

> 🌐 **交互版**：本地打开
> [`images/providers-translate.architecture.html`](images/providers-translate.architecture.html)。
> 左侧统一门面，中间三个 adapter（tag 标出各自的模型别名），右侧三副原生面孔；
> 底部两张卡是翻译对照表与首跑踩坑。

## When to Use

典型场景：

- **接新上游**：只写一个 adapter（约百行），网关其余 29 个实验的能力全部继承；
- **格式差异隔离**：`thinking → reasoning`、`done_reason → finish_reason` 这类
  映射只活在一个文件里，上游升级改字段时只动一处；
- **错误语义统一**：客户端只处理 `model_not_found` / `upstream_connect_error` /
  `upstream_truncated` 三类信号，不用解析三家各自的错误文案。

何时不用：上游已是干净 OpenAI 兼容且无方言（此时 adapter 退化为透传）；单上游
个人玩具（直连更简单）。

| 方案 | 差异 | 什么时候选它 |
|:---|:---|:---|
| 客户端各自适配 | N 个客户端 × M 个上游 = N×M 套适配 | 上游 ≤1 且永不更换 |
| 网关 adapter | N+M 套适配，差异收敛在网关 | 多客户端多上游（本篇） |
| 上游统一改造 | 让每家上游自己说 OpenAI | 理想但不可控（方言总在细节里） |

## Quick Start

前置：ollama 应用已运行（含 qwen3:4b）；GGUF（llama.cpp 使用的单文件量化权重
格式）与 MLX（Apple Silicon 的模型权重格式）权重在 `~/models/` 下
（`providers.sh` 会校验）；k6 本篇不使用。

```bash
cd gateway/02_providers_translate
./providers.sh start all      # 起 llama-server(:8081) 与 mlx_lm.server(:8082)，ollama 只检查
./providers_translate.sh      # 默认 all：apply（验收①②③④）+ observe（同一 prompt 打三家）
./providers_translate.sh clean   # 删验收卡；供应商用 ./providers.sh stop all 停
```

apply 阶段真实输出（节选）：

```
[验收 ①] 3 供应商 × 10 条中英请求：统一 OpenAI schema
  ✅ ollama(qwen3:4b 思考): 10/10 schema+非空（10/10 过）
  ✅ llama.cpp(Instruct GGUF): 10/10 schema+非空（10/10 过）
  ✅ mlx(Instruct 4bit): 10/10 schema+非空（10/10 过）
[验收 ③] 三种上游故障的错误归一化
  ✅ 未知模型 → 404 model_not_found（默认路由 ollama 404 归一化）
  ✅ 错误端口 → 502 upstream_connect_error
  ✅ 半截流 → 502 upstream_truncated
```

observe 阶段同一 prompt（max_tokens=600）打三家，三种面孔三种性格：

```
--- model=qwen3:4b ---          ← 思考模型：600 预算花完还在思考
finish=length usage=600tok
回答: （思考节选）嗯，用户让我用一句话解释什么是限流。首先，……
--- model=qwen3-4b-gguf ---     ← Instruct GGUF：直接作答
finish=stop usage=28tok
回答: 限流是指系统通过限制单位时间内请求的请求数量，防止……
--- model=qwen3-4b-mlx ---
finish=stop usage=27tok
回答: 限流是通过限制系统在单位时间内处理请求数量，防止系统过载……
```

诚实预期：三家同 prompt 的回答不同（不同权重/不同运行时），验收比对的是格式
与可复现性，不是答案一致。①的完整数据与 ④ 的逐字符对照落盘在
`results/gateway_02_providers_card.md`。

## How It Works

### 一条请求的三次格式变换

客户端的 OpenAI 请求进入 `proxy.py` 后，`pick_provider()` 按请求里的 model 别名
查路由表：命中则用对应 adapter 并把别名翻译成上游模型名；未命中则交给默认路由
（ollama）并把 model 原样透传。

这个「兜底」让未知模型的上游 404 变成统一的 `model_not_found`（验收 ③ 第一条）。

### finish 与 usage 的翻译表

`finish_from_native()` 是全篇最核心的一张表：`done_reason` 与 `stop_type` 的
`stop/eos/word` 都译成 `stop`、`length` 译成 `length`。

表里没有的值直接拒绝翻译（502 协议错）——宁可失败也不猜。usage 同理：ollama 的
`eval_count` 是 completion tokens，llama.cpp 的 `tokens_evaluated` 却是 prompt
tokens，名字相反而语义相反，adapter 各自换算成统一三件套。

### 流式：三种上游形态，一种出口

ollama 流式是 NDJSON（按行 `json.loads`）、llama.cpp 是 SSE `data:` 事件、
mlx 是 SSE 且先吐 `: keepalive` 注释行。

三个 adapter 的 `stream()` 把各自形态都重建成统一的 OpenAI chunk 流：首块带
`role`、内容块带 `content`/`reasoning`、末块带 `finish_reason`、保证以
`data: [DONE]` 收尾。

mlx 先吐的 `: keepalive` 行是 SSE 注释（冒号开头、只给中间链路看的心跳行），与
HTTP 的逐跳头（只作用于相邻两跳、不应被转发的头部）同理，所以网关吞掉注释、只
重发事件；mlx 每 chunk 泄露的服务器内部路径也被回填成客户端请求的别名。

### 错误归一化：一张状态映射表

`normalize_upstream_error()` 把上游错误压成统一信封
`{"error": {"message", "type", "code"}}`：404 → 404 `model_not_found`、
400/422 → 400、429 → 429、其余（5xx 与无法解析的形状）一律 502。

上游 5xx 意味着「不是客户端的错」，网关替上游背锅并标注来源。传输层异常单独映射：
连接拒绝 → `upstream_connect_error`、响应中断 → `upstream_truncated`
（验收 ③ 用一个声明 500 字节只发 10 字节的原始套接字上游触发）。

## Pitfalls & Q&A

真实踩过的坑：

- **httpx（网关向上游发 HTTP 请求的 Python 客户端库）在 macOS 会吃系统代理**：
  环境变量没有任何 proxy，但 `trust_env=True`（httpx 默认）会读 macOS 系统代理
  配置——连死端口本该抛 `ConnectError`，实际收到代理代答的 502 空响应。解法：
  连本机上游一律 `trust_env=False`。
- **mlx 的 model 字段是拿来找模型的**：传别名 `qwen3-4b-mlx`，服务器把它当
  HuggingFace repo 去联网下载，报 401。解法：路由表把别名映射成完整本地路径。
- **llama.cpp 完全忽略 model 字段**：传不存在的模型也返回 200（答它唯一加载的
  权重）。「模型不存在」的故障因此只能由默认路由（ollama 会 404）演示。
- **思考模型的预算黑洞**：同一 prompt，ollama 思考 2065 字符才作答 42 字符，
  max_tokens=600/1024 都以 `length` 收场，2048 才自然 `stop`——验收 ② 的
  预算按最贪的那个上游定。

**Q1：mlx 已经是 OpenAI 兼容，为什么还要 adapter？** 因为兼容停在骨架：model
字段语义不同、流式先吐注释行、chunk 里泄露服务器路径、错误是字符串形状。薄适配
（约 60 行）把四处方言抹平——「兼容」与「一致」之间隔着的正是这些细节。

**Q2：为什么上游 5xx 映射成 502 而不是原样透传？** 5xx 的语义是「服务端出错」，
但客户端面对的是网关——透传 500 会让客户端误以为网关崩了。502（Bad Gateway）
精确表达「上游坏了，网关好的」，code 字段再补充是哪家上游。

**Q3：流式为什么重造而不是实验 01 那样字节级透传？** 透传的前提是两侧同协议；
跨协议时字节透传 = 把方言原样漏给客户端。重建流的代价是逐块解析（约 20 行），
换来的是「客户端只见一种流式格式」的硬保证——01 的保真目标让位给 02 的统一目标。

**Q4：验收 ③ 的「半截流」是怎么造出来的？** 一个原始 asyncio 套接字上游：读到
请求头后回一个声明 `Content-Length: 500` 的响应头，只写 10 个字节（内容
`{"choices"`）就断开。

httpx 会在读满声明长度前收到连接关闭，抛 `RemoteProtocolError`，映射为
`upstream_truncated`。专用的故障注入 mock 在实验 05 成体系化。
