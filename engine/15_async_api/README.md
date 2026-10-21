# 15 · ⛓️ AsyncEngine 与 OpenAI API 服务：能被 OpenAI SDK 调用的自研引擎

> 本篇用 AsyncEngine 把实验 13 的调度器与实验 14 的批前向封装成异步 token 流，再用 FastAPI（Python 的 Web 服务框架）包上 OpenAI 兼容协议（/v1/chat/completions + SSE——Server-Sent Events，服务器把响应拆成一条条 data: 消息单向推给客户端的 HTTP 流式格式）。实测：openai SDK 4 路并发流式全部成功、流式拼接与非流式文本逐字符一致（4/4）、并发 4 路总耗时只有串行的 **37%**（批处理收益 ≥1.3× 达标）——自研引擎至此成为一台能被任何 OpenAI 客户端调用的真服务。

## Background

实验 13 的调度器解决「批里是谁」，实验 14 的 ModelRunner 解决「批怎么算」，但两者都还是 Python 类方法调用——没有网络、没有协议、没有并发请求的异步编排。

API 服务是三层（AsyncEngine、api_server、客户端，见 What）中离用户最近的一层：HTTP 收请求、协议转换、SSE 推流。

OpenAI 兼容的意义在工程上被严重低估：实现 `/v1/chat/completions` 一次，所有现成客户端（openai SDK、LangChain、Dify、curl 脚本）全部免费获得兼容。

这正是 inference 线实验 07/08 用 llama-server 验证过的「协议即生态」。本篇让自研引擎接入同一个生态。

服务化还带来一个推理正确性的新问题：HTTP 是异步的、请求是并发的、生成是流式的——SSE 增量的拼接必须与引擎生成的 token 序列逐字符一致（含多字节 UTF-8 字符），任何丢字都是服务 bug。

本篇实测 4/4 逐字符一致，并把首跑丢字的原因写进了踩坑。

## What

三层结构，每层一个模块：

- **AsyncEngine**（`minivll/async_engine.py`）：后台任务驱动连续批处理——`submit()` 把请求挂进 waiting 队列，engine loop 批量 prefill 准入、`decode_batch_logits` 批量前进；每个请求一条 `asyncio.Queue`（Python 异步库 asyncio 的消息队列），引擎每产出一个 token 推一条，HTTP 层从队列读；
- **api_server**（`minivll/api_server.py`）：FastAPI 壳——`/v1/chat/completions` 把 chat messages 经实验 02 的 chat template 变成 ids、submit 进引擎、SSE 逐 chunk 转发；非流式请求等 None 结束后整包返回；
- **协议细节**：SSE 的 content 增量用「全量重解码的前缀差」发射（重解码扣除最后一个尚未定型的 token；`emitted` 已发文本只前进不回退），收尾 flush 全文余下部分。

可以把 AsyncEngine 想象成前台的叫号屏：请求随时取号（submit），屏后引擎按批处理。

但和取号后原地等待不同的是，每个号码对应一条独立传送带（asyncio.Queue），token 生成一个就流转一个。

| 层 | 输入 | 输出 | 来源实验 |
|---|---|---|---|
| AsyncEngine | prompt ids | token id 流（asyncio.Queue）| 13 调度 + 14 批前向 |
| api_server | OpenAI JSON/SSE | OpenAI JSON/SSE | 02 chat template |
| 客户端 | OpenAI SDK / curl | 文本 | 任意 OpenAI 兼容客户端 |

![AsyncEngine 与 API 服务数据流](images/async-api.dataflow.svg)

> 🌐 **交互版**：本地打开 [`images/async-api.dataflow.html`](images/async-api.dataflow.html)。HTTP 请求 → submit → 引擎批循环（准入→prefill→decode→推流）→ SSE，右侧是三层验收。

## When to Use

典型场景：

- **任何 OpenAI 客户端接入自研引擎**：改一个 base_url 即可——这正是「协议即生态」的杠杆点；
- **引擎能力的端到端验收**：实验 01-14 的每个优化（缓存、分页、批处理）最终都要在 API 层兑现为延迟与吞吐；
- **教学性的服务骨架**：vLLM 的 api_server + async engine + scheduler 三层与本项目同构，读懂一层即可迁移另一层。

何时不用：生产部署（本引擎无鉴权、无多 worker、无优雅重启——那是 inference 线的运维范畴）；对采样参数有要求的场景（本篇固定贪心，temperature 被接受但忽略——采样链接入点在实验 06 的 sampler.py）。

| 场景 | 选谁 |
|---|---|
| 教学验收、读懂服务化三层、无外部服务依赖的复现 | 本篇引擎 |
| 接入实验 / 生产部署 | inference 线的 llama-server、vLLM |

| 客户端形态 | 断言口径 | 本篇实测 |
|---|---|---|
| openai SDK 流式 ×4 并发 | 全部成功且非空 | ✅ |
| curl SSE 裸协议 | data: 行 + [DONE] 收尾 | ✅ |
| 流式拼接 vs 非流式 | 逐字符一致（独占贪心） | ✅ 4/4 |

## Quick Start

前置：实验 05 的环境与 Qwen3-0.6B 权重；三个包的精确安装命令（llmlab venv）：`uv pip install --python ~/venvs/llmlab/bin/python fastapi uvicorn openai`。

若本机没有权重，apply 会先经 ModelScope 自动下载（需网络）。

```bash
cd engine/15_async_api
./async_api.sh            # 默认 all：apply（拉起服务 → 四断言 → 服务退出）+ observe 再冒烟一条（约 4 分钟）
./async_api.sh observe    # 拉起服务 + 单条冒烟
./async_api.sh clean      # 删除报告
```

手动起服务（长驻）：

```bash
cd engine && PYTHONPATH=. ~/venvs/llmlab/bin/python -m minivll.api_server \
    --model ~/models/Qwen3-0.6B --port 8321
# 另开终端：
curl http://127.0.0.1:8321/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

真实输出（apply 阶段，节选自仓库根的落盘报告 `results/engine_15_api_card.md`；报告的 `##` 小节标题在引文中改写为【】，`……（中略）……` 为裁剪标记）：

```
# engine 15 · AsyncEngine + OpenAI 兼容服务报告（4 路并发 · 流式/非流式）

- 服务：http://127.0.0.1:8321 · Qwen3-0.6B bf16 · 贪心解码（采样参数被接受但忽略）

【验收 ①：openai SDK 4 路并发流式】

- 4 路全部成功且内容非空：4/4，✅（并发总耗时 7.9 s）
- 示例回答：「我是AI助手，致力于帮助用户解决问题和获取信息。…」

……（中略：验收 ② 的一致性对照与 ③ 的 curl SSE，全文见报告）……

【验收 ④：并发收益（4 路非流式总耗时）】

| 方式 | 总耗时 | 相对串行 |
|:---|---:|---:|
| 串行 4 次 | 10.9 s | 100% |
| 并发 4 路（批处理） | 4.0 s | **37%** |

【结论】

✅ 全部断言通过
- 引擎与协议分层：AsyncEngine 只产 token 流（调度+批前向），api_server 只做协议转换（OpenAI JSON/SSE）——采样器接入与多模型管理属于后续工程。
```

验证方法：`observe` 重跑冒烟应得到通顺回答（贪心确定性）。诚实预期：并发 4 路总耗时是串行的 37% 而非理论 25%——批组成随到达顺序浮动，批不满时收益打折。

并发下同一 prompt 的生成轨迹可能与独占不同：批组成变化带来微小数值差，logits 近平局处 argmax 就会翻转（实验 07 口径）。流式 vs 非流式的逐字符断言因此固定在服务空闲时执行。

## How It Works

### 引擎循环：一个后台任务驱动连续批处理

`AsyncEngine._loop` 每轮做三件事：批量准入（waiting 里能装进批的、≤ max_batch 余量，用 `prefill_batch` 一次 varlen 前向）、批量 decode（`decode_batch_logits` 一次前进 B token）。

第三件事是每轮末尾 `await asyncio.sleep(0)` 让出事件循环——这步不是可省的形式主义，见下段。

事件循环是 asyncio 的调度核心：单线程内轮转执行所有就绪任务，谁在等待谁让位。阻塞的 MPS forward 之间让出控制权——HTTP 层的连接接受、SSE 推送都在这些间隙完成。单进程内这对「引擎独占 GPU + HTTP 轻量收发」的组合刚好成立。

### SSE 增量：hold 一个 token 才发

增量发射的 naive 写法是「全量重解码后按字符长度切差集」——在 byte-level BPE 上会丢字：多字节 UTF-8 字符（如「可」的 3 字节）可能被拆在相邻 token 里，中间态解码末尾出现替换符（\ufffd），此时按长度切片会把错位内容发出去。

修法是 TextStreamer（HuggingFace transformers 的流式解码器，边生成边解码）同款的「稳定前缀」策略：只解码「除去最后一个 token」的稳定前缀、且尾字节完整时才发增量；收尾时 flush 全文余下部分。

流式拼接因此严格等于引擎的 token 序列解码——这正是断言 ② 能逐字符对照的底气。

### 非流式 = 同一引擎的等价请求

stream=false 的请求走同一 submit → queue 管线，只是消费方式不同（读到 None 才返回）。这保证了「非流式文本 == 流式拼接」不是两个实现的巧合一致，而是同一生成路径的两种消费姿态——任何一处管线 bug 都会让断言 ② 失败。

### 协议转换层只做格式不做语义

delta（每条 SSE 消息里的增量内容字段）的切分、finish_reason 的判定、usage 的统计都在 api_server；引擎只产 token id 流。

这层分离让「换协议」（如 Anthropic 格式）不动引擎，让「换引擎」（接 vLLM）不动协议——与 inference 线实验 07/08 的「协议即生态」互为印证。

## Pitfalls & Q&A

真实踩过的坑：

- **把 Generation 列表当 caches 传**：`decode_batch_logits(tokens, self.running)`——Generation 没有 seq_len，引擎任务抛 AttributeError 后**静默死亡**（asyncio 任务异常不打印，直到被 await），服务表现为请求永久挂起。修复：传 `[g.cache for g in self.running]`，并给 _loop 加异常打印兜底；
- **遗留进程占端口**：最早的手动冒烟服务进程没杀干净，占着 8321——后续 apply 拉起的新服务绑定失败，所有请求打到旧代码进程，修复「看起来不生效」（health 打到旧进程照样 ok，掩盖了绑定失败）。排查手段：`lsof -iTCP:8321`；async_api.sh 已内置 free_port 护栏——启动前清理自己的残留进程，他者占用则报错退出；
- **hold-one-token 之前的三连错**：直接按字符长度切增量（多字节字符错位丢字「可」→「�能」）→ 只查替换符结尾（不够，需等字节完整）→ 尾块守卫（`endswith("\ufffd")` 时 hold，收尾 flush 补齐）；
- **tok 变量作用域**：sse 闭包引用 create_app 作用域的 tok，startup 里赋值——闭包读到旧值的时序问题用 nonlocal 在 startup 内完成赋值来防御。

**Q1：为什么不用 FastAPI 的 BackgroundTasks 跑引擎循环？** BackgroundTasks 在响应返回后才执行，且无法被多个请求共享——引擎循环必须是**单例常驻任务**（所有请求的 token 都从同一个批循环里出）。

`asyncio.create_task(startup 时启动)` 是正解，stop() 时置位 _stop 并 await。

**Q2：SSE 的 data: [DONE] 是 OpenAI 协议的一部分吗？** 是事实标准——OpenAI 官方流式响应以 `data: [DONE]` 结尾，所有客户端（含 openai SDK）都以此判断流结束。

缺了它 SDK 会等到连接关闭才抛错或挂起。

**Q3：为什么并发收益只有 37% 而不是理论 25%？** 4 路并发下 decode 批=4，理论耗时 ≈ 单请求 ×(1~1.3)。实测 37% 中多出的部分：4 个请求的 prefill 未完全重叠（到达有先后）、每步 Python 循环与队列开销。

吞吐随并发增大继续摊薄——但批上限受池容量约束（实验 13 的调度器管这个）。

**Q4：这条服务链路与 vLLM 的架构对应关系？** AsyncEngine ≈ vLLM 的 AsyncLLMEngine（submit/stream 接口、后台 engine 循环）；api_server ≈ 它的 OpenAI 兼容 server；调度器 ≈ 其 scheduler。

三层同名同责——读 vLLM 源码时按本项目的层名索骥即可。
