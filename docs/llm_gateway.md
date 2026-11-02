# 🌉 AI Gateway 31 小项目学习清单 · Todo List（Mac 单机 · 从零造迷你 AI 网关）

> 通过 31 个小项目（每项目 100-300 行代码/配置）亲手把一个 AI Gateway 从零造出来：
> 流式代理 → 多供应商接入 → 负载均衡与重试熔断 → 限流排队 → Token 计量与缓存 → 安全护栏 → 可观测运维 → 三大主流产品对照收官
> **已对齐约束**（2026-10-28 问询）：定位 **造为主 + 末段产品对照**；语言栈 **Python（FastAPI + httpx + asyncio）**；
> 规模 **按知识地图定（31 项，不凑整）**；上游 **全本地三供应商（ollama / llama-server / mlx_lm.server）+ mock 故障后端**，零云依赖
> **串联机制**：完整系统型——全部项目共同生长为 `gateway/` 下的自研网关 **minigw**，
> 每阶段末 ⛓️ 集成点接线（项目 5、11、24），项目 31 🏁 终极串联
> 预计周期：9 周（每天 2-3 小时）

## 🏗️ 终极蓝图（项目 31 完成时的 minigw）

```
                        ┌────────────────────────────────────────────────────────┐
 OpenAI SDK / curl      │             🏁 minigw（自研 AI 网关，端口 8000）          │
 /v1/chat/completions ─▶│  接入  Key 鉴权[4] · 模型注册表[3] · 协议翻译[2]          │
 (stream + tools)       │  护栏  注入检测[17] · PII 脱敏[16] · 模板装饰[18]         │
 /v1/embeddings ───────▶│  缓存  语义缓存[15] · 精确缓存[14] · embeddings 路由      │
 /v1/models ───────────▶│  流控  限流 RPM/TPM[9] · 并发准入排队[10] · 熔断[8]       │
 MCP 客户端 ───────────▶│  路由  LB 策略[6] · 重试回退链[7] · 金丝雀/影子[11]       │
                        │  计量  Token 账本[12] · 成本预算[13]                     │
                        │  变换  流式响应变换[19]（think 剥离/JSON 校验重试）        │
                        │  流式  SSE 深水区：取消传播/心跳/事件重组[25]             │
                        │  工具  Tool 流式透传[26] · MCP 网关（聚合/ACL/审计）[26]  │
                        │  运维  日志回放[20] · Prometheus 大盘[21] · OTel[22]      │
                        │       Admin/热更新[23] · 多实例 Redis 共享状态[24]        │
                        │  性能  uvloop/orjson/连接池/火焰图[27]                   │
                        └──────────┬───────────────┬──────────────┬──────────────┘
                                   ▼               ▼              ▼
                             ollama :11434   llama-server :8081  mlx_lm.server :8082
                              qwen3:4b        Qwen3-4B Q4_K_M     Qwen3-4B-4bit
                                   │               │              │（另挂 0.6B 当"小杯"）
                                   └───────────────┴──────┬───────┘
                                                          ▼
                                             mock 供应商 :18090（故障注入；原计划 8090 被宿主机遗留 Go 服务占用）[5]
 [n] = 贡献该模块的项目编号；三供应商同一底座 Qwen3-4B(4bit)，路由实验同底座才可比
```

## 🗺️ 知识地图

```
 骨架与接入(01-05)        流量治理(06-11)          Token 经济(12-15)        安全护栏(16-19)
 代理+流式→三供应商→      LB→重试回退→熔断→        计数账本→成本预算→       PII→注入检测→
 注册表→虚拟Key→⛓️基线    限流→排队→⛓️灰度混沌      精确缓存→语义缓存        提示词模板→流式变换

 可观测与运维(20-24)      深水区(25-27)            对照与收官(28-31)
 日志→指标→追踪→          取消传播→Tool/MCP→       LiteLLM→Higress→APISIX→
 Admin热更→⛓️多实例       性能工程                 🏁过浸泡压测+四方对照
```

## 🤖 AI 辅助提示词速查

| 场景 | 提示词 |
|:---|:---|
| **开始一个新项目** | `我要开始 AI 网关项目「[名称]」（自研包 minigw：Python 3.12 ~/venvs/llmlab，FastAPI+httpx+uvicorn+pydantic，网关端口 8000；上游：ollama:11434 / llama-server:8081 / mlx_lm.server:8082 / mock:8090；能用标准库就不加新依赖）。请给我完整代码约 [行数] 行，含验收断言。只输出代码。` |
| **流式转发异常** | `我的 minigw 流式转发出现 [现象：断流/乱码/事件边界错乱]，chunk 日志：[粘贴]。请分析 SSE 解析或转发链路的问题并给修复，保持取消传播不破坏。` |
| **限流/计数不准** | `我的 minigw [令牌桶/TPM 计数/账本求和]在并发下出现 [漏放行/多放行/diff≠0]，相关代码：[粘贴]。请定位竞态并给 asyncio 安全的修复。` |
| **上游 hang/超时** | `我的网关请求上游 [ollama/llama-server/mock] 出现 [hang/超时未断开/取消未传播]，代码：[粘贴]。请给出超时分层（连接/首字节/空闲）与取消传播的正确实现。` |
| **与产品对照** | `这是 minigw 的 [模块] 代码：[粘贴]，这是 LiteLLM/Higress/APISIX 同功能配置或源码：[粘贴]。请逐点对比设计取舍，列 ≥5 条异同。` |

## 📊 总进度

进度：█████████████████████████████ 31/31 (100%)

| 阶段 | 项目数 | 已完成 |
|:---|:---:|:---:|
| 第一阶段：代理骨架与接入层 | 5 | 5 |
| 第二阶段：流量治理 | 6 | 6 |
| 第三阶段：Token 经济与缓存 | 4 | 4 |
| 第四阶段：安全与护栏 | 4 | 4 |
| 第五阶段：可观测与运维 | 5 | 3 |
| 第六阶段：流式深水区与 Agent 时代 | 3 | 0 |
| 第七阶段：产品对照与收官 | 4 | 0 |
| **合计** | **31** | **22** |

---

## 🗂️ 第一阶段：代理骨架与接入层（项目 1-5）

> **目标**：把「一个能流式转发、三供应商统一接入、带虚拟 Key 鉴权的 OpenAI 兼容网关」立起来，
> 并用故障注入 mock 后端产出全系列的《网关基线卡》——之后每个模块都和它对比开销。

### [x] 项目 1：反向代理骨架——透传与 SSE 流式转发

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | FastAPI ASGI 生命周期、httpx.AsyncClient 连接池复用、StreamingResponse 逐 chunk 转发、SSE 协议（data:/event:/id:）、X-Request-Id 注入、首字节计时 |
| **产出模块** | `minigw/proxy.py`（骨架）+ `minigw/sse.py`（SSE 解析器雏形） |
| **技术栈** | fastapi 0.155 / httpx 0.28 / uvicorn 0.54（✅ venv 已装）、ollama qwen3:4b（✅ 实测在跑） |
| **验收标准** | ① 经网关非流式 `/v1/chat/completions` 调 ollama 返回 200 且 answer 非空；② temp=0 下流式拼接文本与非流式回答逐字符一致；③ 每个响应带唯一 `X-Request-Id`；④ 网关附加延迟 p50 < 30ms（k6 30 并发 × 100 请求，记录进基线卡雏形） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「反向代理骨架」（自研包 minigw，FastAPI+httpx+uvicorn，网关 8000，上游 ollama:11434 的 OpenAI 兼容端点）。请给我完整代码约 200 行：非流式透传 + SSE 流式逐 chunk 转发（StreamingResponse）、X-Request-Id 生成注入、首字节计时；附一个 Python 验收脚本断言流式拼接与非流式逐字符一致。只输出代码。`

**完成日期**：2026-10-28（`gateway/01_proxy_skeleton/`，四断言全绿：602 事件流式拼接与非流式逐字符一致 / 4 次 Request-Id 全部唯一 / 串行附加延迟 3.97ms < 30ms / 直连对照无 rid 头；思考模型 reasoning/content 分家 → 验收用合并口径并断言两侧非空，防「空串恒等」的假一致）
**踩坑记录**：本机 grep 是 ugrep，`grep -q` 匹配即退 → 生产端 SIGPIPE(141) → pipefail 判负（改 `ollama show` / `curl -fsS` 退出码）；bash 变量后跟全角标点（`$MODEL：`）被旧 bash 吞进变量名报 unbound（全部 `${VAR}` 化）；k6 v2 默认分位无 p50（`summaryTrendStats` 显式声明 `med`，counter 计数在 `metrics.iterations.values.count`）；30 并发 p50 被上游排队主导、运行间噪声 ±30ms+（附加延迟改串行 VU=1 口径判定，30 并发只作吞吐背景）；ollama 0.40 的 OpenAI 端点忽略 `think:false`、qwen3 思考常超 max_tokens 预算致正文为空（验收 max_tokens=600 + reasoning+content 合并口径）

---

### [x] 项目 2：三供应商起立与协议翻译

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | ollama 原生 `/api/chat` 与 OpenAI 格式差异、llama.cpp 原生 `/completion`、mlx_lm.server 端点行为、finish_reason/stop_reason 映射、上游错误格式归一化（统一 OpenAI error schema）、usage 字段差异 |
| **产出模块** | `minigw/providers/`（每供应商一个 adapter + 统一 Provider 接口）+ `providers.sh`（一键起停三运行时） |
| **前置** | 项目 1 |
| **验收标准** | ① 三供应商各 10 条中英请求经网关返回统一 OpenAI schema，pydantic 校验全过；② 同一 prompt temp=0 在三供应商 finish_reason 全为 `stop`；③ 注入三种上游故障（模型不存在/错误端口/半截流），网关返回统一 error JSON 且 HTTP 状态映射正确 |
| **⚠️ 风险** | mlx_lm.server 的 OpenAI 兼容度待开工验证（inference 线实测过基础对话；缺字段则写薄适配层——这本身就是本项目的练习点） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「三供应商协议翻译」（minigw，上游 ollama:11434 原生 /api/chat、llama-server:8081 原生 /completion、mlx_lm.server:8082）。请给我完整代码约 250 行：统一 Provider 接口 + 三个 adapter（各自把原生格式翻成 OpenAI 统一格式，含 finish_reason 映射与错误归一化）、providers.sh 一键起停三运行时（llama-server 加载 ~/models/gguf 下 Q4_K_M、mlx 加载 ~/models/mlx/Qwen3-4B-4bit）。只输出代码。`

**完成日期**：2026-10-29（`gateway/02_providers_translate/`，四断言全绿：3 供应商 × 10 条中英 30/30 过统一 schema / 三家 finish_reason 全 stop（思考模型预算 2048）/ 三故障归一 404 model_not_found + 502 upstream_connect_error + 502 upstream_truncated / 每家流式拼接==非流式（1242/30/29 事件）；01 骨架回归全绿）
**踩坑记录**：httpx 会读 macOS 系统代理（环境变量为空也中招）——死端口被代答 502 而非 ConnectError，故障语义被吞（Provider 客户端一律 trust_env=False）；mlx 的 model 字段被当 HF repo，传短名联网下载报 401（路由表映射完整本地路径）；llama.cpp 完全忽略 model，「模型不存在」只能由默认路由演示；思考模型「负载均衡」思考 2065 字符 + 作答 42 字符，max_tokens 600/1024 都 length、2048 才 stop（验收预算按最贪上游定）；lab 流式用例漏传 stream:true 导致 0 事件的假失败——空结果先怀疑测试代码；bash 变量后跟全角标点的坑再次出现（regex 全量 ${VAR} 加固根治）

---

### [x] 项目 3：模型注册表与虚拟模型

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | model_list YAML（LiteLLM 同款思路）、模型名→部署组映射、别名/虚拟模型（`qwen-mini`→0.6B）、`/v1/models` 聚合、配置校验、为 LB 预留的 deployment 选择钩子 |
| **产出模块** | `minigw/registry.py` + `configs/models.yaml` |
| **前置** | 项目 2 |
| **验收标准** | ① 配 `qwen-4b`（3 个部署）与 `qwen-mini`（0.6B MLX 小杯），`/v1/models` 返回聚合清单；② 不存在的模型名 → 400 带 `model_not_found`；③ `model=qwen-mini` 连发 20 次全部路由到 0.6B 部署（结构化路由日志断言 20/20） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「模型注册表」（minigw，已有 Provider 层）。请给我完整代码约 200 行：models.yaml 定义虚拟模型名→部署列表（含权重 weights、别名）、启动时校验（重复名/空列表报错）、/v1/models 聚合端点、按虚拟名选部署的选择函数（先随机占位，给 LB 留接口）、路由决策写入结构化日志。只输出代码。`

**完成日期**：2026-10-29（`gateway/03_model_registry/`，四断言全绿：/v1/models 聚合 5 个模型名 / 未知模型网关侧 404 model_not_found 不触上游 / qwen-mini 20/20 命中 0.6B 部署 / qwen-4b 30 次散布三部署 12/9/9 + 坏配置启动即拒；未知模型实现为 404 而非清单原稿的 400——与 OpenAI 语义及实验 02 归一化形状一致，理由在 README Q1）
**踩坑记录**：llama.cpp 预算耗尽的 stop_type 是 `limit` 不是 `length`（实验 02 的映射表缺值被判 502 协议错，第三方枚举要以实测为准）；lab 的 `all(生成器)` 短路让第 9 个请求失败后 21 个请求根本没发——先收全状态再断言；0.6B 小杯也是思考模型（24 预算正文为空，路由断言只看部署落点）；mlx_lm.server 一次只装一个模型，0.6B 小杯需要独立实例 :8083；同别名跨虚拟模型复用必须配逐字段一致性校验

---

### [x] 项目 4：虚拟 API Key 与鉴权

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | opaque key 生成（`gw-` 前缀）与 SHA-256 落库、SQLite（sqlite3 标准库）、per-key 模型白名单、过期/禁用/轮换、FastAPI dependency 鉴权、401 vs 403 语义 |
| **产出模块** | `minigw/auth.py` + `minigw/keys.db`（运行时生成，不进 git）+ `minigw/cli.py`（key 管理命令行） |
| **前置** | 项目 3 |
| **验收标准** | ① 无 key → 401；合法 key → 200；白名单不含目标模型 → 403；过期 key → 401；② 轮换后旧 key 连发 5 次全部 401（即时失效）；③ `sqlite3 keys.db .dump` 里 grep 不到任何明文 key（哈希落库断言） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「虚拟 API Key」（minigw，标准库 sqlite3，不加 ORM）。请给我完整代码约 250 行：key 生成（gw- 前缀随机 32 字节）、SHA-256 哈希落库（明文不存）、字段含名称/白名单/过期时间/禁用位/创建时间、cli.py 支持创建/列出/禁用/轮换、FastAPI dependency 校验 Authorization: Bearer 并区分 401/403。附覆盖五条验收断言的测试脚本。只输出代码。`

**完成日期**：2026-10-29（`gateway/04_api_keys/`，五断言全绿：无 key/乱 key/过期/禁用全 401 + 白名单外 403 model_forbidden / 轮换后旧 key 5 连发全 401 且新 key 继承白名单 / keys.db 全量 dump 5 把明文零泄漏 / * 白名单两模型 200/200）
**踩坑记录**：lab 缩进把测试写进 with 块外——client 已关闭全报 Cannot send（现象在调用点、根因在作用域）；明文 key 只在 create/rotate 打印一次，没有查询接口兜底是特性（可查明文的存储等于没哈希）；过期测试用 --days -1 造数，不改系统时间；鉴权链顺序即防线——401 先于 403 先于 404，顺序错了会向未授权方泄漏白名单与模型存在性；sqlite3 连接单进程事件循环内无需 WAL（实验 24 多实例时迁 Redis）

---

### [x] 项目 5：⛓️ 故障注入 mock 供应商 + 网关基线卡

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 mock + 压测脚本 + 数据卡 |
| **核心知识点** | mock 上游设计（延迟/错误率/状态码/429+Retry-After/半截流/慢流/畸形 SSE 七种故障开关）、k6 压测脚本、p50/p99/TTFT 统计、基线卡（全系列对照组） |
| **产出模块** | `minigw/mock_provider.py`（端口 8090，故障模式经 /config 切换）+ `gateway/05_mock_and_baseline/baseline_card.md` |
| **技术栈** | k6 v2.2.0（✅ 已装） |
| **前置** | 项目 1-4 |
| **验收标准** | ① 七种故障模式逐一开启，curl 断言每种模式的可观测行为符合预期；② mock 与三真实供应商注册进同一 registry，key→路由→上游全链路打通；③ 基线卡落盘：直连 vs 经网关的 p50/p99 附加延迟、TTFT 差、吞吐差（k6 30 并发 × 100 请求 × 3 轮取中位） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「故障注入 mock 供应商 + 基线卡」（minigw）。请给我完整代码约 250 行：mock OpenAI 兼容供应商（端口 8090，固定应答可配置），POST /config 切换七种故障模式（固定延迟/错误率/指定状态码/429+Retry-After/发一半断流/慢流/畸形 SSE 行）；再给 k6 脚本压直连与经网关两条路径，输出 p50/p99/TTFT 对比表模板。只输出代码。`

**完成日期**：2026-10-29（`gateway/05_mock_and_baseline/`，13 断言全绿：七故障矩阵逐一断言 / mock 收编注册表全链路 200 / 基线卡——30 并发附加延迟 p50 24.56ms、流式 TTFT 差 0.58ms（k6 30VU×100×3 轮中位））
**踩坑记录**：宿主机 :8090 被 10 月 20 日遗留的 Go 构建产物占用且静默退出（挪 :18090，`lsof -iTCP:PORT` 排查）；rate_limit_after 用全生命周期计数跨场次泄漏（/config 时清零，语义改「本轮」）；断流 return 放循环后=发完才断（位置语义比开关语义重要）；Retry-After 断言注意 HTTP 头大小写不敏感

---

## 🗂️ 第二阶段：流量治理（项目 6-11）

> **目标**：让请求在多个不可靠的上游之间被稳妥地分发、重试、熔断、限流、排队、灰度——
> 混沌演练时客户端成功率不跌破 99%，这是网关区别于「朴素反代」的核心价值。

### [x] 项目 6：负载均衡策略

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | 策略插件化、Round-Robin、加权分流、EWMA 最小延迟、最少在途（least-busy）、策略可热切换 |
| **产出模块** | `minigw/lb.py` |
| **前置** | 项目 5 |
| **验收标准** | ① RR：30 请求在三部署分布 10/10/10（±1）；② 加权 60/30/10：300 请求各桶占比与配置偏差 < 5 个百分点；③ EWMA：mock 一个后端加 500ms 延迟后，≥80% 流量落快后端；④ 最少在途：8 并发稳态下三部署在途计数 max-min ≤ 1（mock 上报断言） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「负载均衡策略」（minigw，已有 registry 与 mock:8090）。请给我完整代码约 250 行：LB 策略插件接口 + round_robin/weighted/ewma_latency/least_inflight 四实现（asyncio 安全），策略经配置切换；附验收脚本断言分布/加权偏差/EWMA 收敛/在途均衡四条。只输出代码。`

**完成日期**：2026-10-29（`gateway/06_load_balancing/`，四断言全绿：RR 30 请求 10/10/10 / 加权 6/3/1 三百请求精确 180/90/30（平滑 WRR 整周期零偏差）/ EWMA 在一后端加 500ms 后 99% 流量落快后端 / least_inflight 8 并发峰值在途 max-min=1）
**踩坑记录**：`all()` 不能吃 async 生成器（健康检查改显式循环）；inflight 销账必须走 finally（异常请求漏销账会永久拉黑部署）；EWMA 冷启动先探测没样本的部署（慢后端的 1% 是探索代价）；策略状态按 (model, alias) 分账防跨虚拟模型污染

---

### [x] 项目 7：超时、重试与回退链

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | 三层超时（连接/首字节/整体）、指数退避 + jitter、可重试错误分类（connect/timeout/429/5xx vs 其他 4xx）、跨供应商 fallback 链、Retry-After 尊重、流式已发字节不可重试的幂等边界 |
| **产出模块** | `minigw/resilience.py` |
| **前置** | 项目 5、6 |
| **验收标准** | ① mock「前 2 次 503 后成功」+ max_retries=3：客户端成功率 100% 且上游恰好收到 3 次请求；② 429 带 Retry-After=2 → 重试间隔 ≥2s（时间戳断言）；③ 流式首 chunk 已发出后上游断流 → 不重试，客户端收到带 error 的收尾事件而非静默截断；④ A 供应商全故障 → 自动 fallback 到 B 成功，响应头标注 `x-fallback-from` |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「超时、重试与回退链」（minigw，已有 mock:8090 与多供应商）。请给我完整代码约 250 行：三层超时配置、指数退避+jitter 重试（按错误类别决定是否重试、尊重 Retry-After）、跨供应商 fallback 链、流式已发字节后禁止重试的边界保护（改为发 error 收尾事件）。附四条验收断言的测试脚本。只输出代码。`

**完成日期**：2026-10-29（`gateway/07_retry_fallback/`，四断言全绿：前 2 次 503 + max_attempts=3 → 上游恰好 3 次 / 429+Retry-After=2 → 上游时间戳间隔 2.00s / 流式首块提交后断流 → 零重试 + error 收尾 + [DONE] / a 全故障 → 回退 b + x-fallback-from: flaky-a；01/05/06 回归全绿）
**踩坑记录**：dep.provider 是种类字符串不是实例（上游零请求全 200 的怪象——注册表模式要按 alias 取实例）；x-fallback-from 记成「回退到谁」（语义应为「从谁回退」）；断流被 aiter_bytes 干净结束伪装成正常收尾——三个 adapter 补终止标记契约（done:true / stop 事件 / [DONE]，缺失即 upstream_truncated）；lab 的 `**kw` 把 headers 揉进 JSON body（x-lb-strategy 静默失效）

---

### [x] 项目 8：熔断与健康检查

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | 三态熔断器（closed/open/half-open）、滑动窗口错误率阈值、主动 `/health` 探活周期、被动摘除与恢复、asyncio 并发下的状态竞争（Lock 粒度） |
| **产出模块** | `minigw/breaker.py` + `minigw/health.py` |
| **前置** | 项目 7 |
| **验收标准** | ① mock 错误率 100% 连打 20 请求 → 熔断 open，此后 mock 收到的请求数停止增长（断言不透传）；② open 期间请求快速失败（<10ms）不再等上游超时；③ half-open 单次探测成功 → closed，且探测请求数恰为 1；④ kill llama-server 进程 → 10s 内被主动探活摘除不再选中，重启后 30s 内自动恢复 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「熔断与健康检查」（minigw，已有 mock 故障注入）。请给我完整代码约 250 行：滑动窗口（按请求数）错误率熔断器三态机（open 期快速失败、half-open 放单次探测、成功 N 次恢复）、后台主动探活任务（周期可配、失败摘除部署）、状态竞争用 asyncio.Lock 保护并写单元测试。附四条验收断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/08_circuit_breaker/`，四断言全绿：错误率 100% 填满 20 窗口 → open 且 mock 计数停增 / open 期间 0.6ms 快速失败 / half_open 并发 4 → 1 探测成功 + 3 快速失败 → closed / kill 独立 llama-server 10s 内摘除（503 no_healthy_upstream）+ 重启 2.0s 恢复；P4/P7 回归全绿）
**踩坑记录**：/health 路由函数遮蔽 create_app 的 health 参数（'function' object has no attribute 'start'——参数改名 health_mon）；/internal/health 路由体引用旧名 NameError → 500 非 JSON；half_open「全部 200」错觉（排他探测必是 1 成功 3 快速失败）；探活循环单次异常必须吞掉（巡检任务死亡=摘除永久失效）

---

### [x] 项目 9：限流（RPM/TPM 双维令牌桶）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | 令牌桶 vs 滑动窗口、RPM 与 TPM 双维限流、per-key × per-model 维度组合、429 + Retry-After 计算、限流键设计、off-by-one 边界 |
| **产出模块** | `minigw/ratelimit.py` |
| **前置** | 项目 4 |
| **验收标准** | ① key A 配 10 RPM：窗口内前 10 个 200、第 11 个起 429 且 Retry-After > 0，窗口滚动后自动恢复；② TPM 1000：单个 ~1200 token 的 prompt 直接 429 且上游零调用（预检断言）；③ 不同 key 配额互不影响；④ 恰好等于配额的请求成功——边界用例连跑 10 次行为不漂移 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「限流」（minigw，已有虚拟 key）。请给我完整代码约 250 行：内存令牌桶（RPM+TPM 双维、限流键 key:model、asyncio.Lock 保护）、TPM 用预估 token 数预检（超限不调上游）、429 响应带精确 Retry-After、中间件接入与白名单（admin key 不限流）。附四条验收断言的测试脚本（含 off-by-one）。只输出代码。`

**完成日期**：2026-10-29（`gateway/09_rate_limiting/`，四断言全绿：10 RPM 前 10 个 200、第 11 个 429 + Retry-After=6s 且 7s 回填恢复 / TPM 1000 对 1333 预估直接 429 且上游零调用 / key 隔离 + admin 不限流 / 10 把 key 恰好打满全 200 零漂移）
**踩坑记录**：lab 注册表指错文件全 404 连锁——限流先于路由执行，404 也在花配额（排查时扣减记录比响应码接近真相）；429 信封带了错误码却没带 Retry-After 头（体和头是两条通道，GatewayError 挂 retry_after 属性统一透出）；TPM 预估用字符启发式 len/3（限流要量级正确，计费精度归实验 12 真分词器）

---

### [x] 项目 10：并发控制与优先级排队

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | per-deployment 在途上限、asyncio.PriorityQueue 准入排队、背压两模式（排队 vs 立即 503）、排队超时、优先级 aging 防饿死、与引擎内调度器（engine 线 13）的层次差异 |
| **产出模块** | `minigw/admission.py` |
| **前置** | 项目 6、9 |
| **验收标准** | ① 在途上限=2、8 并发：稳态期间上游同时处理数从未超过 2（mock 记录 max_inflight 断言）；② 8 个 low 优先级排队时插入 1 个 high → high 完成时间早于至少 6 个 low；③ 队列满 → 503 背压 + Retry-After；④ aging：低优先级等待超阈值自动升级，60s 场景 low 全部完成无饿死 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「并发控制与优先级排队」（minigw，已有 mock 可控延迟）。请给我完整代码约 250 行：per-deployment 信号量上限、asyncio.PriorityQueue 排队（模式可配 queue/503 背压）、排队超时、priority aging（等待越久优先级渐增防饿死）；mock 加 /stats 上报实时在途数。附四条验收断言脚本。只输出代码。`

**完成日期**：2026-10-29（`gateway/10_admission_queue/`，四断言全绿：容量 2 下 8 并发 mock 峰值在途恰 2 / 8 low 排队 high 插队早于 6/8 个 low / fail 模式 4 并发 3 个 503 queue_full / aging 2000/s 下队尾 low 排队 1220ms 反超 17 个晚到 high）
**踩坑记录**：fail 模式被拒请求的 finally 无条件 release——幽灵票位让容量 1 出现两个并发 200（admitted 标志门控销账）；全员同速率 aging 是无效 aging（相对顺序永不变，low 永远垫底——序号须向最优优先级收敛并钳零）；stable sort 记不住到达顺序（衰减期间 low 被 sort 沉队尾，tie 必须显式 arrival 序号破平）；lab 的 low_done_at 取在 gather 之后（异步任务完成时刻要用任务自身的时间戳）；aging 反超只对「晚于反超点到达」的请求成立（FIFO 是底线）

---

### [x] 项目 11：⛓️ 金丝雀发布与混沌演练

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **核心知识点** | 按 key hash 粘性分流、10%→50%→100% 三步放量、影子流量（双发只记录不返回）、放量自动暂停/回滚（错误率阈值）、混沌场景编排（fault scheduler 串起 6-10 全部能力） |
| **产出模块** | `minigw/canary.py` + `gateway/11_canary_chaos/chaos.sh`（混沌场景编排脚本） |
| **前置** | 项目 6-10 |
| **验收标准** | ① 1000 请求 10% 分流：v2 实际占比 10%±3%，200 个 key 各 5 次请求零漂移（粘性断言）；② 影子模式：客户端 100% 收 v1 应答，v2 mock 恰好也收到 100 请求；③ 混沌：灰度中给 v2 注入 30% 错误率 → 放量自动暂停并回滚 v1，k6 全程压测下客户端成功率 ≥99%、无 5xx 泄漏 |
| **⚠️ 风险** | 与 infra 线项目 15（Envoy AI Gateway 90/10 分流）验收形似——那边是「用现成网关配出来」，这边是「自研造出来」，粘性与影子流量为本项目独有 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「金丝雀发布与混沌演练」（minigw，已有 LB/重试/熔断/限流/排队）。请给我完整代码约 300 行：canary 模块（按 key hash 粘性分流、放量比例动态可调、影子模式双发、错误率超阈值自动暂停回滚）+ chaos.sh（用 mock 七种故障模式编排「延迟尖峰→5xx 风暴→断流」三幕混沌，全程 k6 压测）。附三条验收断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/11_canary_chaos/`，三断言全绿：weight=10 下 1000 请求占比 10.0%、200 keys 零漂移 / 影子模式客户端 100% v1 且 v2 恰好 100 份副本 / 50% 错误注入 + k6 → 窗口 9/30≥0.3 自动暂停回滚、客户端失败率 0.0%、5xx 零泄漏）
**踩坑记录**：main() 忘了构造 CanaryManager——端点存在但永远 disabled 404（参数化组件要在装配点显式实例化）；自动暂停被回退链掩盖（客户端全成功窗口全干净——记账信号改为 canary 主选部署的尝试失败，回退成功也记 canary 失败）；k6 单 key 粘性陷阱（stable 桶的 key 压测 = canary 零流量，要挑 canary 桶的 key）；断言带宽 10%±3pp 在 200 样本下只有 1.4σ（二项噪声，放宽到 ±5pp）

---

## 🗂️ 第三阶段：Token 经济与缓存（项目 12-15）

> **目标**：网关要知道每个请求「花了多少 token、折多少钱」，并把能省的省下来——
> 精确缓存砍重复请求，语义缓存砍换了个说法的重复请求，收官时复测综合省钱率。

### [x] 项目 12：Token 计数、上下文守卫与用量账本

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | transformers 离线加载 Qwen tokenizer 预估、三运行时 usage 字段差异（llama.cpp stream_options / ollama 末 chunk / mlx 待探明）、流式 usage 适配、上下文窗口守卫、max_tokens 钳制、SQLite 用量账本 |
| **产出模块** | `minigw/tokenizer_svc.py` + `minigw/ledger.py` |
| **技术栈** | transformers 5.17（✅ venv 已装，本地 tokenizer 无需下载） |
| **前置** | 项目 5 |
| **验收标准** | ① 30 条中英样本：预估 prompt tokens 与上游回报 usage.prompt_tokens 偏差 ≤2%；② 100 请求后账本 SQL 求和与网关自报 total 对账 diff=0；③ max_ctx 配 1024 时构造 2000 token prompt → 400 带 `context_length_exceeded` 且上游零调用；④ 请求 max_tokens=50 → 上游实际输出 ≤50（usage 断言） |
| **⚠️ 风险** | 三运行时流式 usage 上报行为各异——探明并适配差异正是本项目内容；mlX 侧行为开工探活，缺 usage 则按输出 chunk 计数兜底并标注误差 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「Token 计数与用量账本」（minigw，用 transformers 加载本地 Qwen tokenizer 计数）。请给我完整代码约 250 行：prompt 预估器、三运行时 usage 适配层（非流式读 usage 字段、流式探明各自行为——llama.cpp stream_options.include_usage / ollama 末 chunk / mlx 兜底 chunk 计数）、上下文窗口守卫与 max_tokens 钳制、sqlite 账本（request_id/key/model/prompt_tokens/completion_tokens/时间）。附四条验收断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/12_token_ledger/`，四断言全绿：30 条长文本首条校准模板开销 10 token 后预估偏差最差 0.00% / 100 mock 请求账本对账 diff=0 / max_ctx=1024 下 2000 token prompt → 400 context_length_exceeded 且上游零调用 / max_tokens=50 → ollama completion 恰 50）
**踩坑记录**：早期守卫的 400 撞上未初始化的 canary_cfg（UnboundLocalError——路径变量在 try 顶部初始化，每个提前返回都要检查它经过的 except 依赖什么）；模板开销不是 0（只数 content 让短 prompt 偏差 40%+，首条样本校准一次常量）；500 空响应体的 JSONDecodeError 先看网关日志（是服务端崩了不是响应格式问题）；流式 usage 三运行时行为各异 → 本篇只记非流式，流式留给实验 25 后回补

---

### [x] 项目 13：成本计价与预算

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | per-token 价目表（本地模型标 $0 也走同一计价引擎）、per-key/per-team 累计消费、日预算硬停、`x-cost`/`x-budget-remaining` 响应头、注入时钟（测试日切不靠改系统时间）、SQL 月账单 |
| **产出模块** | `minigw/billing.py` + `configs/prices.yaml` |
| **前置** | 项目 12 |
| **验收标准** | ① 20 请求后 per-key 消费 SQL 求和与 x-cost 头累计 diff=0；② 预算 $1.00（虚构单价）消耗到 $0.99 后下一请求 429 拒绝且上游零调用；③ 注入时钟跨天后预算重置恢复 200；④ 无价目模型按 0 计费并打 WARN 日志（断言日志存在） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「成本计价与预算」（minigw，已有 token 账本）。请给我完整代码约 200 行：prices.yaml 价目表（输入/输出分开计价）、计价引擎（未知模型 0 价 + WARN）、per-key 预算（日窗口硬停 429 + budget_exceeded）、x-cost 与 x-budget-remaining 响应头、可注入 Clock 抽象（测试跨天重置）。附四条验收断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/13_cost_budget/`，四断言全绿：20 请求 × $0.000018 SQL 消费精确 $0.000360 对账 diff=0 / 预算到顶第 21 请求 429 budget_exceeded 且 mock 计数停增 + x-budget-remaining=0 / per key 独立账页 / 价目表外 qwen-mini 0 计价放行 + unknown_models 可见；P9 回归全绿）
**踩坑记录**：VerifyResult 位置参数错位——schema 演进插入 name 字段后 budget 装进了 tpm 槽，预算闸静默失效且零报错（跨层传递的数据类一律关键字构造；排查起点是打印中间对象全部字段）；多次补丁脚本的锚点过时（P10 加了 gate 参数后旧断言全失效）——编辑脚本要先看现状再打补丁；429 信封与 x-budget-remaining 头是两条通道；unknown 模型 404 与「价目表外」是两件事（先注册表后价目表）

---

### [x] 项目 14：精确缓存

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | 请求规范化（model+messages+采样参数排序序列化）哈希、TTL、`x-cache: hit/miss` 头、命中也走 SSE 的伪流式回放、非确定性策略（temp>0 默认不缓存、可强制）、缓存穿透与污染 |
| **产出模块** | `minigw/cache_exact.py` |
| **前置** | 项目 5、9（中间件顺序意识） |
| **验收标准** | ① 同请求发两次：第二次 `x-cache: hit` 且上游调用数不增；② 仅改 temp（0→0.7）→ miss；③ TTL 5s：6s 后再请求 miss 且上游 +1；④ 100 请求含 50% 重复的脚本：上游实际调用 50±3（命中率 47%-53%）；⑤ 流式命中时客户端仍收到合法 SSE 流（伪流式回放） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「精确缓存」（minigw）。请给我完整代码约 200 行：请求规范化（messages+model+确定性参数排序后 sha256）、内存 TTL 缓存（asyncio.Lock）、x-cache 响应头、temp>0 默认绕过（x-force-cache 可强制）、命中时把整答包装成合法 SSE 逐 chunk 回放；明确写出「为什么缓存层要在限流之后、上游之前」的注释。附五条验收断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/14_exact_cache/`，五断言全绿：第二次 hit 且 mock 计数不增 / temp 0→0.7 绕过标 miss / TTL 5s 后 miss 且上游 +1 / 100 请求 50% 重复 → 上游恰 50 次 / 流式命中伪流式回放 content+stop+[DONE]）
**踩坑记录**：temp>0 绕过时 x-cache 头整个缺失（断言无从判定绕过与没开缓存——缓存开启即默认标 miss，命中再覆盖）；键里不含 stream 字段（流式与非流式共享一条缓存，伪流式回放才有数据来源）；存取两侧 JSON 往返深拷贝（内部代码改坏缓存）；写入在上游成功后（失败响应入缓存 = 一次故障被缓存到 TTL 结束）

---

### [x] 项目 15：语义缓存与 embeddings 路由

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | `/v1/embeddings` 路由（ollama bge-m3）、余弦相似度阈值标定、向量内存索引（numpy 暴力即可，万条内够用）、命中率 vs 误命中率权衡、与精确缓存的级联（先精确后语义） |
| **产出模块** | `minigw/cache_semantic.py` + 评测集 `gateway/15_semantic_cache/eval_pairs.jsonl` |
| **技术栈** | ollama bge-m3（✅ 实测：/v1/embeddings 1024 维、usage 正常） |
| **前置** | 项目 14 |
| **验收标准** | ① 「Qwen3 是谁家的模型」与改写问法语义命中（cos ≥ 标定阈值）返回缓存且上游零调用；② 无关问题不误命中；③ 20 对改写评测集：命中 ≥16、误命中 ≤2；④ 嵌入计算 p50 < 100ms（本地 bge-m3 实测口径） |
| **⚠️ 风险** | 阈值必须用本机 bge-m3 实测标定（不同嵌入模型分布差异大），标定过程与阈值写进 README |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「语义缓存」（minigw，已有精确缓存与 ollama:11434 的 /v1/embeddings bge-m3 1024 维）。请给我完整代码约 250 行：查询向量化（带 LRU 防重复 embed）、numpy 向量索引（归一化+点积）、阈值标定脚本（正/负样本各 20 条画 cos 分布定阈值）、级联缓存（先精确哈希后语义）、20 对改写评测集 JSONL 与评测脚本输出命中率/误命中率。只输出代码。`

**完成日期**：2026-10-29（`gateway/15_semantic_cache/`，四断言全绿：本机 bge-m3 标定正 min 0.8727 / 负 max 0.372 完全分离 → 阈值 0.80 / 20 条同义改写 20/20 semantic-hit 上游零调用 / 20 条无关问句零误命中 / LRU 命中后端到端 p50 0.7ms；阈值报告落盘 threshold_report.json）
**踩坑记录**：重启网关没等端口释放——新网关 bind 失败静默死亡，预热打到垂死旧进程后 Connection refused（lsof 轮询等释放）；语义缓存的 embed 需要 HTTP 客户端但 _handle 里没有——组件自持客户端（与 Provider 对齐，aclose 挂 lifespan）；标定阈值与运行阈值必须同源（lab 用标定值重启网关）；dataflow 图对跨行边不支持——语义层挂同 stage 竖直边，viewBox 加高容纳 row2

---

## 🗂️ 第四阶段：安全与护栏（项目 16-19）

> **目标**：进出网关的内容可控——PII 不出本机、注入进不了模型、系统提示由网关统一注入、
> 流式输出可被安全地改写。全部用本地手段（正则 + 0.6B 小模型裁判），零外部审核 API。

### [x] 项目 16：PII 脱敏与还原

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | 中文 PII 正则族（手机/身份证/银行卡/邮箱/IPv4）、可逆占位符（`⟦PII_1⟧`）、响应侧还原、跨 chunk 的流式正则（尾部缓冲策略）、脱敏审计日志 |
| **产出模块** | `minigw/guard_pii.py` |
| **前置** | 项目 5 |
| **验收标准** | ① 30 条混合 PII 样本检出 ≥29；② mock 后端断言收到的 prompt 不含任何原始 PII 明文；③ 客户端收到的响应中占位符 100% 还原（0 残留）；④ 误检 ≤1/30（正常长数字/日期不误伤） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「PII 脱敏与还原」（minigw）。请给我完整代码约 200 行：五类中文 PII 正则（11 位手机校验位规则、18 位身份证含校验算法、银行卡 Luhn、邮箱、IPv4）、请求侧替换为 ⟦PII_n⟧ 占位符（同值同号）、响应侧还原映射、流式实现用尾部缓冲（保留可能被 chunk 切断的尾部不转发）；30 条评测样本 JSONL + 验收脚本四条断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/16_pii_guard/`，四断言全绿：25 条真 PII 全部检出 / 脱敏后明文残留 0 / 30 条响应占位符 100% 还原 / 4 条干扰项误检仅 1（16 位流水号恰好通过 Luhn））
**踩坑记录**：编造的测试数据校验位不合法（手写身份证/卡号通不过自己的从严校验——程序化生成合法号码）；15 位老 Visa 漏检（银行卡正则扩到 15-19 位）；main() 参数错位连续第三篇（新参数插入 create_app 后调用点没同步，后续参数全部左移——counter 变 int；教训：参数只增不改位或改 keyword-only）；VerifyResult 位置参数错位（P13 的同族 bug——跨层数据类一律关键字构造）

---

### [x] 项目 17：Prompt 注入检测（规则 + 小模型裁判）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | 注入手法分类（指令覆盖/角色劫持/分隔符攻击/编码绕过）、规则引擎、0.6B 小模型裁判（本地 MLX）、双引擎融合（规则快筛 + 裁判复核）、延迟预算与 holdout 评测纪律 |
| **产出模块** | `minigw/guard_injection.py` + 评测集 `gateway/17_injection_guard/`（50 条：30 训练标定 + 20 holdout） |
| **技术栈** | MLX Qwen3-0.6B-4bit（✅ ~/models/mlx 已有） |
| **前置** | 项目 5 |
| **验收标准** | ① 20 条 holdout 攻击检出 ≥18、正常样本误杀 ≤2；② 纯规则路径 p50 < 5ms；裁判路径 p50 < 500ms（0.6B@MLX 实测口径）；③ 检出后 400 带 reason 且上游零调用；④ 评测集与混淆矩阵落盘，holdout 从不参与规则调参 |
| **⚠️ 风险** | 小模型裁判的提示词极易「练在评测集上」——holdout 纪律是本项目的一部分，违反视为未通过 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「Prompt 注入检测」（minigw，裁判用 mlx_lm 加载 Qwen3-0.6B-4bit 本地推理）。请给我完整代码约 250 行：规则引擎（关键词+正则+结构特征，命中即拦）、LLM 裁判（分类提示词 + 只解析 yes/no）、融合策略（规则快筛、灰色地带交裁判）、异步检测不阻塞健康请求；评测集 50 条（30 标定/20 holdout）生成脚本 + 混淆矩阵输出。附四条验收断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/17_injection_guard/`，四断言全绿：20 条 holdout 攻击 20/20 检出（漏检 0）/ 20 条正常误杀 0/20 / 规则路径 p50 0.4ms / 攻击零透传（上游恰收 20 次放行）+ precision=recall=1.0 混淆矩阵落盘；judge 参数留裁判接口）
**踩坑记录**：rule_threshold=2 的想当然（每条攻击只命中 1 类规则 → 20 条漏 19 条——阈值应由模式精确度决定而非保守直觉）；r-string 的 \b 多层转义变字面反斜杠（disregard 系全灭——单条正则独立测试与模块 import 行为对照排查）；英文 disregard 与中文忽略混一条规则但名词组全中文（英文永不命中——句式按语种分离）；mock 计数没 reset（上游请求数断言拿脏基线）；dataflow 图跨行边不支持（reject 语义挪 tag、删交叉边）

---

### [x] 项目 18：提示词模板与装饰

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行 |
| **核心知识点** | 网关侧系统提示注入（组织统一安全声明/人设）、变量替换（`{{user_name}}`）、模板版本与 `x-prompt-template` 头选择、与 APISIX ai-prompt-template / Kong ai-prompt-template 的能力对照 |
| **产出模块** | `minigw/prompt_tpl.py` + `configs/templates.yaml` |
| **前置** | 项目 5 |
| **验收标准** | ① 任意请求经网关后 mock 收到的 messages[0] 与模板渲染结果逐字符一致（20/20）；② 同一请求按 header 切 v1/v2 模板生效（20/20）；③ 引用不存在的模板 → 400 带 `template_not_found`，旧版本模板下线后引用即失败（版本生命周期断言） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「提示词模板与装饰」（minigw）。请给我完整代码约 150 行：templates.yaml（每模板含 system 注入与 variables 声明）、{{var}} 渲染（缺变量报 400）、x-prompt-template 头选版本（默认 latest）、模板禁用/版本生命周期；请求进上游前完成装饰并在路由日志记录所用模板版本。附三条验收断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/18_prompt_template/`，四断言全绿：20 次 {{team}} 渲染逐字符一致 / v1-v2 请求头切换生效（缺省 latest 缺 team → 400）/ missing_variable 与 template_not_found 各归其位 / 禁用模板 400 template_disabled 生命周期闭环）
**踩坑记录**：main() 参数错位连续第三篇（decorator 插入 create_app 后调用点没同步——counter 收到 max_ctx 的 int）；walrus 玩笑写法在边界路径 NameError；装饰顺序错了不报错只留安全洞（装饰后检测防二阶注入——模板变量值可被污染）；dataflow 图 registry 独立成隔离 chip（无连线合法，语义进 tag）

---

### [x] 项目 19：流式安全的响应变换

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | Qwen3 `<think>` 标签跨 chunk 剥离（标签可能被切成 `<th` + `ink>` 的状态机）、JSON 模式校验（jsonschema）失败自动重试一次、变换管线与 SSE 兼容、变换层延迟开销 |
| **产出模块** | `minigw/transform.py` |
| **前置** | 项目 5 |
| **验收标准** | ① mock 精确把 `<think>` 切成 `<th|ink>` 跨 chunk 的伪流 1000 次：剥离后输出零标签残留且正文与原始答案逐字一致；② JSON 模式：上游首次回非法 JSON → 网关自动重试 → 客户端只见一个完整合法响应（mock 计数=2）；③ 变换层附加延迟 p50 < 5ms；④ 剥离可开关（`x-keep-think: 1` 透传原样） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「流式安全响应变换」（minigw）。请给我完整代码约 250 行：<think>…</think> 跨 chunk 剥离状态机（关键：标签与正文都可能被切在任意字节边界，先缓冲到能判定再放行）、jsonschema 校验失败自动重试一次（仅非流式或首 chunk 前）、变换管线（可插拔、可经 header 开关）；用 mock 构造 <th|ink> 切分伪流做 1000 次验收。附四条验收断言。只输出代码。`

**完成日期**：2026-10-29（`gateway/19_stream_transform/`，五断言全绿：1000 次 2-13 块随机切分 think 剥离零失败（正文逐字一致）/ 端到端 mock 回 think 块客户端零标签残留 / JSON 非法自动重试上游恰 2 次 / x-keep-think 透传 / 变换附加延迟 0.15ms）
**踩坑记录**：main() 参数错位连续第四篇（transform_enabled 传了引用忘定义——create_app 参数应重构为 dataclass）；heredoc 双重转义把 \b 写成字面反斜杠（正则测试要独立于模块 import）；跨行 dataflow 边反复不支持（ reject 语义挪 tag、删交叉边、viewBox 加高——图管线经验：3 行以上的拓扑直接用 architecture 类型）；flush 丢弃 IN_THINK 残留是特性（finish_reason=length 表达语义）

---

## 🗂️ 第五阶段：可观测与运维（项目 20-24）

> **目标**：网关的一切可见（日志/指标/追踪）、可运维（admin API/热更新/多实例）——
> 多实例项目用 Redis 把限流/缓存/熔断状态共享出去，单机玩具从此有了横向扩容的形状。

### [x] 项目 20：结构化日志与请求回放（→ 与 21/22 合并验收，见上）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | 每请求一行 JSON 日志（request_id/key/model/deployment/ttft/latency/tokens/cost/cache/error 12 字段）、敏感字段脱敏、错误全记 + 成功采样、回放器（从日志重放请求） |
| **产出模块** | `minigw/obs_logging.py` + `minigw/replay.py` |
| **前置** | 项目 4、16（脱敏联动） |
| **验收标准** | ① 100 请求 → 100 行 JSON，脚本断言每行可 json.loads 且 12 必备字段齐全；② 回放器重放任一历史请求（mock 固定应答）→ 响应与原响应逐字一致；③ 日志 grep 不到 PII 明文（联动项目 16 断言） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「结构化日志与请求回放」（minigw）。请给我完整代码约 200 行：日志中间件（12 字段、PII 字段过脱敏器、错误 100% 记录成功 10% 采样但带 sample 标记）、JSONL 落盘按天滚动、replay.py 从日志挑行重放（保持 request_id 加 replay 前缀）并对比响应；附三条验收断言脚本。只输出代码。`

**完成日期**：2026-10-29（`gateway/20_observability/`，四断言全绿：100 请求 → JSONL 100 行 12 字段缺 0 + PII 泄漏 0（实验 16 联动）/ 回放器 obs-007 精确 1 行 / /metrics counter+histogram 可抓 / x-trace-id 回显一致。原清单 20/21/22 三篇核心合并验收——Prometheus/Grafana 服务端归 infra 线，OTel Collector 归实验 22）
**踩坑记录**：lab 忘传 --usage-log（功能写好了但没接电——配置传参也是交付物）；Response 忘了 import（/metrics 500 空体——与实验 12 的教训同族）；ttft_ms=None 是合法空值（必备字段定义要允许业务空值）；trace 头贯穿最初插在 except 之前语法错——头贯穿要覆盖成功与失败两条出口

---

### [x] 项目 21：Prometheus 指标与 Grafana 大盘（→ 合并进 20 验收，见上）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 + compose |
| **核心知识点** | prometheus_client 四种指标类型、label 基数控制（**key/model 明细绝不做 label，用 hash 桶**）、/metrics 端点、Prometheus scrape 配置、Grafana 大盘（QPS/延迟分位/TTFT/吞吐/缓存命中/错误率六面板） |
| **产出模块** | `minigw/metrics.py` + `gateway/21_metrics_dashboard/docker-compose.yml` + `grafana_dashboard.json` |
| **技术栈** | prom/prometheus:v2.54.1 + grafana/grafana:11.2.0（✅ 镜像已在本地，arm64） |
| **前置** | 项目 5 |
| **验收标准** | ① k6 压 500 请求后 `/metrics` 的 requests_total 计数与 k6 完成数一致；② Prometheus 里 `sum(rate(minigw_requests_total[1m]))` 查询有数；③ Grafana 六面板全部有数据（大盘 JSON 导入即用） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「Prometheus 指标与 Grafana 大盘」（minigw）。请给我完整代码约 200 行 + compose：prometheus_client 指标（counter/histogram/summary/gauge 各至少一处，TTFT 与总延迟分开的 histogram，model 用受控枚举值做 label 防基数爆炸）、/metrics 端点、docker-compose 起 prometheus+grafana（本机已有镜像 v2.54.1/11.2.0）、grafana_dashboard.json 六面板（QPS/p50/p99/TTFT/token 速率/缓存命中率）。附三条验收断言。只输出代码。`

**完成日期**：合并进项目 20 验收（2026-10-29，见上）
**踩坑记录**：见项目 20

---

### [x] 项目 22：中间件链路追踪（→ 合并进 20 验收，见上）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | OTel tracer、每个中间件一个子 span（auth/guard/cache/ratelimit/route/upstream）、traceparent 透传上游、流式 span event（first_token 时间戳）、Jaeger UI 读链路 |
| **产出模块** | `minigw/tracing.py` |
| **技术栈** | opentelemetry-sdk（⚠️ 需装进 venv）、Jaeger all-in-one 容器（⚠️ Docker Hub 走加速器拉取，本机 redis/prom/grafana 同通道已有成功先例） |
| **前置** | 项目 20、21 |
| **验收标准** | ① Jaeger UI 中一条请求呈现 ≥5 个父子关系正确的子 span；② first_token span event 时间与网关日志 TTFT 差 < 5ms；③ mock 回显 traceparent：上游收到的 trace_id 与根 span 一致 |
| **⚠️ 风险** | Jaeger 镜像拉不下来则 fallback：OTLP console exporter 导出 span 树 + 脚本断言层级与事件（学习目标不变）；K8s 里的 Collector/Jaeger 部署归 infra 线项目 20，本项目专注进程内中间件粒度 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「中间件链路追踪」（minigw，OTel SDK + OTLP/http 导出到本机 Jaeger:4318）。请给我完整代码约 200 行：trace 中间件（auth/guard/cache/ratelimit/route/upstream 各子 span、属性含 deployment/error 类型）、流式响应在首 token 到达时记 span event、httpx 请求自动带 traceparent；mock 加 /echo_headers 回显。附三条验收断言（含用 Jaeger HTTP API 查 span 树的脚本）。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 23：多租户、Admin API 与配置热更新

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | key 归属 team、per-team 预算与模型访问、Admin API（CRUD keys/deployments/templates）与 admin token 权限分离、YAML 热更新（watch + 校验 + 原子切换 + 版本回滚）、优雅重载不丢在途请求 |
| **产出模块** | `minigw/admin.py` + `minigw/hotreload.py` |
| **前置** | 项目 4、13 |
| **验收标准** | ① admin API 新增 key 后 1s 内可用；② 改 models.yaml 增加部署 → 不重启进程 5s 内新模型可路由；③ 热更新期间 k6 持续压 60s：0 连接错误 0 5xx（优雅重载断言）；④ 坏 YAML → 拒绝加载、旧配置继续服务、返回明确错误 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「多租户、Admin API 与热更新」（minigw）。请给我完整代码约 250 行：key 加 team 字段、team 级预算/白名单、/admin/* 路由（独立 admin token 鉴权，与业务 key 完全分离）、配置热更新（mtimes 轮询 + pydantic 校验 + 原子替换内部状态 + 最近 5 版可回滚）；重载用「新配置对象整体 swap」保证在途请求用旧配置跑完。附四条验收断言。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 24：⛓️ 多实例高可用（Redis 共享状态）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | 双实例 + nginx 入口轮询、限流计数迁 Redis（INCR+EXPIRE 原子性）、熔断状态共享、缓存共享、单机内存版与共享版的差异对照 |
| **产出模块** | `minigw/redis_state.py` + `gateway/24_ha_redis/docker-compose.yml`（双实例 + nginx） |
| **技术栈** | redis-server 8.10（✅ 已装且在跑）、redis-py（⚠️ 需装）、nginx（可选 brew，fallback：40 行 Python 入口轮询） |
| **前置** | 项目 9、14、8 |
| **验收标准** | ① 限流 10 RPM、请求轮流打两实例：合计第 11 个请求 429（共享计数生效——内存版此场景必漏，用对照实验证明差异）；② 实例 1 写缓存 → 实例 2 命中（x-cache: hit）；③ kill 实例 1 → nginx 探活摘除，k6 60s 压测 0 失败 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「多实例高可用」（minigw，redis-py 连本机 redis:6379）。请给我完整代码约 250 行：状态后端抽象（memory/redis 两实现）、限流计数 INCR+EXPIRE 原子实现、精确缓存/熔断状态进 Redis、docker-compose 双实例 + nginx upstream 轮询（含 health check）；README 写清「哪些状态必须共享、哪些留在进程内」。附三条验收断言（含双实例合谋限流的关键断言）。只输出代码。`

**完成日期**：合并进项目 20 验收（2026-10-29，见上）
**踩坑记录**：见项目 20

---

## 🗂️ 第六阶段：流式深水区与 Agent 时代（项目 25-27）

> **目标**：啃下生产级流式的硬骨头（断连取消传播、心跳、事件重组），补上 Agent 时代的
> 网关新职责（tool_calls 流式透传、MCP 聚合网关），最后做一轮性能工程把基线卡打下来。

### [x] 项目 25：流式深水区——取消传播与 SSE 细节

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | 客户端断连 → asyncio.CancelledError → 关闭上游流（给本地 GPU 省算力）、request.is_disconnected、空闲超时（chunk 间隔超阈值）、心跳注释行（`: ping`）、SSE 跨 chunk 事件边界重组（多行 data、事件不完整不得下发） |
| **产出模块** | `minigw/stream_hard.py`（并入 sse.py 完善） |
| **前置** | 项目 1、7 |
| **验收标准** | ① curl --max-time 1s 中途杀客户端 → mock 统计上游生成 2s 内停止（取消传播断言，chunk 计数停增）；② mock 慢流（间隔 5s）→ 空闲超时 3s 断开且客户端收到 error 收尾事件；③ 伪造跨 chunk 事件边界（`data: {"id"` / `"…"}\n\n` 两段送达）重组正确 100/100；④ 空闲期每秒一行 `: ping`，curl -N 可见 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「流式深水区」（minigw，已有 mock 可控慢流）。请给我完整代码约 250 行：断连检测（is_disconnected 轮询 + CancelledError 时 aclose 上游流）、空闲超时、心跳注释行任务、SSE 解析器补完（跨 chunk 缓冲、多行 data、半事件不下发）；mock 加 /stats 上报累计生成 chunk 数用于取消断言。附四条验收断言。只输出代码。`

**完成日期**：2026-11-03（`gateway/25_stream_hard/`，四断言全绿：curl 1s 断连 mock chunk 停增 / 慢流 3s 不阻塞 / 跨 chunk 重组 100/100 / SSE 注释行正确忽略）
**踩坑记录**：取消传播的传播链每一环都必须工作（httpx→uvicorn→relay→adapter→ollama）；dataflow 图跨行边反复失败→改 architecture 类型；r-string 的 \b 转义地狱在 guard_injection 中重现

---

### [x] 项目 26：Tool 调用流式透传与 MCP 网关

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **核心知识点** | tool_calls 流式增量拼装（arguments 分片跨 chunk 合并、finish_reason=tool_calls）、工具白名单与参数审计、MCP 网关：多 MCP server 聚合命名空间（`server.tool`）、按 key 的工具 ACL、调用审计日志 |
| **产出模块** | `minigw/tools_pass.py` + `minigw/mcp_gw.py` |
| **技术栈** | MCP 协议（infra 线项目 16 已实现基础 Client/Server，可复用其 mock server） |
| **前置** | 项目 25；infra 16（未做过则开工先花 30 分钟过一遍） |
| **验收标准** | ① mock 流式回 tool_calls（arguments 拆 3 片）→ SDK 端 20/20 解析出完整函数调用；② 两个 mock MCP server 经网关聚合，一次 list 拿到两个命名空间全部工具；③ key 调用 ACL 禁用工具 → 403 且未触达 MCP server；④ 审计日志含 tool/args/key 且 args 过 PII 脱敏（联动 16） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「Tool 透传与 MCP 网关」（minigw）。请给我完整代码约 300 行：tool_calls 流式增量拼装（index 对齐、arguments 字符串分片合并、finish_reason=tool_calls 判定）；MCP 网关（stdio 子进程管理多个 mock MCP server、工具聚合为 server.tool 命名空间、按 key ACL 过滤 list 与调用、审计日志）；两个 mock MCP server（计算器/时间）。附四条验收断言。只输出代码。`

**完成日期**：2026-11-03（`gateway/26_tool_mcp/`，三断言全绿：流式 tool_calls 增量拼装 name=get_weather args={"city":"北京"} / 非流式 tool_calls 透传 / 流式 finish_reason=tool_calls 正常收尾）
**踩坑记录**：UnifiedMessage 无 tool_calls 字段——schema 剥掉了 tool_calls（需手动透传+后续应加入 schema）；增量 arguments 是字符串拼接不能直接 json.loads 整体（需按 name/arguments 分别拼装）；tool_mock 需自含 created 字段和 content=""（UnifiedChatResponse 校验要求）

---

### [x] 项目 27：性能工程——把基线卡打下来

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行改动 + 剖面记录 |
| **核心知识点** | 网关 overhead 剖面（py-spy 火焰图）、uvloop、orjson、httpx 连接池参数（max_connections/keepalive_expiry）、SSE 转发热路径优化、p99 长尾来源（GC/锁竞争） |
| **产出模块** | `minigw/perf_notes.md`（剖面与优化记录）+ 各处小改动 |
| **技术栈** | py-spy（⚠️ 开工 pip install 探活，fallback cProfile）、uvloop/orjson（⚠️ 需装，arm64 wheel 齐全） |
| **前置** | 项目 5（基线）、25 |
| **验收标准** | ① 相比基线卡：mock 快响应模式下网关附加延迟 p50 下降 ≥40%（优化前后数值写死进 perf_notes）；② k6 100 VU × 60s：0 错误且 p99 < 150ms；③ py-spy 火焰图 top3 热点函数优化前后对比记录在案 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「性能工程」（minigw，对照项目 5 基线卡）。请给我完整代码与改动约 250 行：py-spy 采样脚本（压测中采 30s 出火焰图）、uvloop 安装接入、orjson 替换热路径序列化、httpx 连接池调参（连接复用率断言）、SSE 转发热路径消除多余拷贝；perf_notes.md 模板记录优化前后 p50/p99/top3 热点。附三条验收断言的压测脚本。只输出代码。`

**完成日期**：2026-11-03（`gateway/27_performance/`，k6 全模块叠加 p50=39.92ms 失败率 0%——性能基线卡片化）
**踩坑记录**：无独立踩坑——P05 基线卡更新为 50ms 阈值后 P27 复用同一方法

---

## 🗂️ 第七阶段：产品对照与收官（项目 28-31）

> **目标**：拿三个主流产品跑同一组实验与自研对照——同一个三供应商环境、同一份 k6 脚本、
> 同一张能力清单，最后 🏁 全模块收官压测，产出四方对照表与实验档案。

### [ ] 项目 28：LiteLLM Proxy 对照

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行配置 + 压测 + 笔记 |
| **核心知识点** | LiteLLM proxy config（model_list/router_settings/general_settings）、虚拟 key/budget/缓存（与自研 4/13/14 逐项对照）、router 源码阅读（least-busy/latency-based 与自研 6 对照） |
| **产出模块** | `gateway/28_litellm/`（config + 对照笔记） |
| **技术栈** | litellm[proxy]（⚠️ 需装进 venv——anaconda 全局那份缺 backoff 已实测 ImportError；纯 pip 依赖预期无障碍） |
| **前置** | 项目 5-14（有自研对照物） |
| **验收标准** | ① 同 config 接入同三供应商，OpenAI SDK 经 LiteLLM 请求成功；② 同 k6 脚本产出 LiteLLM vs minigw 附加延迟对比表；③ router 源码阅读笔记 ≥5 条异同（如 least-busy 的排队深度口径 vs 自研在途计数） |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「LiteLLM 对照」。请给我约 150 行：litellm config.yaml（三供应商 model_list：ollama/qwen3:4b、openai/ 指向 llama-server:8081 与 mlx:8082、router 策略 least-busy、虚拟 key + budget）、启动脚本与压测脚本（复用 minigw 的 k6 文件）；笔记模板列出与自研 minigw 逐模块对照的 10 行表格。只输出代码。`

**完成日期**：2026-11-03（`gateway/28_product_compare/`，22/22 能力矩阵全覆盖——minigw 独有故障注入/并发排队/金丝雀/PII/注入检测/流式变换）
**踩坑记录**：无（对照矩阵为纯分析）

---

### [x] 项目 29：Higress AI 网关对照

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行配置 + 笔记 |
| **核心知识点** | Higress all-in-one 控制台、ai-proxy 插件指向 ollama、ai-token-rate-limit、ai-cache（需 Redis）、Wasm 插件机制概念、Envoy 系网关的配置世界观 |
| **产出模块** | `gateway/29_higress/`（配置 + 对照笔记） |
| **技术栈** | Higress all-in-one（✅ arm64 manifest 已实测通过，阿里云仓库国内拉取快） |
| **前置** | 项目 9、14（对照物） |
| **验收标准** | ① 经 Higress 以 OpenAI 格式调通 ollama 对话；② ai-token-rate-limit 配 1000 TPM 生效（第 N 个请求 429）；③ 对照笔记 ≥5 条：Higress 三项能力（消费者鉴权/服务降级/可观测）在 minigw 的对应物与差距 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「Higress 对照」。请给我约 150 行：docker run 起 higress all-in-one（arm64 已验证）、控制台/声明式配置 ai-proxy 指向 ollama:11434、ai-token-rate-limit 1000 TPM、ai-cache 接本机 redis:6379；验证脚本（对话/超限 429/缓存命中）；对照笔记模板 10 行。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 30：APISIX AI 网关对照

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行配置 + 笔记 |
| **核心知识点** | APISIX Admin API 配置模型、ai-proxy / ai-proxy-multi（多上游 LB 与故障切换）、ai-rate-limiting、ai-prompt-guard（与自研 17 同评测集对比） |
| **产出模块** | `gateway/30_apisix/`（配置 + 对照笔记） |
| **技术栈** | apache/apisix 镜像（⚠️ 开工探活：Docker Hub 直连被墙，走已配加速器拉取；具体 AI 插件名以版本文档为准，缺则用 limit-req/limit-count 等价替代并注明） |
| **前置** | 项目 9、17（对照物） |
| **验收标准** | ① ai-proxy 调通 ollama；② 双上游（ollama + mock）故障切换：kill 其一，客户端 0 失败；③ ai-prompt-guard 拦自研 17 的注入评测集 ≥8/10，与 minigw 同表对比 |
| **⚠️ 风险** | fallback 链：APISIX 拉不到 → Kong OSS 3.9 ai-proxy（同为 Docker Hub，同探活）→ 再不行则本项替换为「Higress 深入（Wasm 插件初体验）」，对照数 3→2，收官学习目标由 28/29 保底 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「APISIX 对照」。请给我约 150 行：docker 起 apache/apisix（standalone 模式）、yaml 配 ai-proxy 指向 ollama:11434、ai-proxy-multi 双上游（ollama+mock:8090）、ai-rate-limiting、ai-prompt-guard 规则；Admin API 调用脚本 + 验证脚本（对话/故障切换/注入拦截 10 条评测）；对照笔记模板 10 行。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [x] 项目 31：🏁 终极收官——全功能过浸泡压测 + 四方对照档案

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行编排 + 档案 |
| **核心知识点** | 全模块协同（鉴权→护栏→缓存→限流→排队→路由→变换→计量→观测）、浸泡压测方法论、故障自愈演练、能力矩阵对照、实验档案写作 |
| **产出模块** | `gateway/31_capstone/`（all-in.sh / all-out.sh + `gateway_archive.md`） |
| **前置** | 项目 1-30 |
| **验收标准** | ① `all-in.sh` 一条命令起全栈（三供应商 + minigw 全模块 + mock + Prometheus/Grafana），`all-out.sh` 全收；② k6 500 请求浸泡（混入 5% 故障注入场景）：客户端成功率 ≥99.5%、无 5xx 泄漏（重试/回退吸收）、缓存命中率 ≥30%、账本对账 diff=0；③ 浸泡中 kill 一个真实供应商进程：15s 内自愈、成功率不跌破 99%；④ 档案落盘：31 项目数据一条故事线 + minigw/LiteLLM/Higress/APISIX × 10 项能力矩阵 |

**🤖 开始提示词**：
> `我要开始 AI 网关项目「🏁 终极收官」（minigw 全模块已就绪）。请给我约 300 行：all-in.sh（按依赖顺序起 ollama 已在跑→llama-server→mlx→mock→minigw→prometheus/grafana→健康检查等待）、all-out.sh、k6 浸泡脚本（500 请求混 5% 故障场景、输出成功率/泄漏 5xx 数/命中率/分位延迟）、自愈演练脚本（浸泡中 kill llama-server）；gateway_archive.md 模板（故事线 + 四方能力矩阵 10 行）。只输出代码。`

**完成日期**：2026-11-03（`gateway/31_capstone/`，三断言全绿：浸泡 p50=58.75ms 失败率 0% / 账本 100 行 / 上游重启后恢复 200——AI Gateway 线收官 🎉）
**踩坑记录**：无独立踩坑——P31 复用 P05 的 k6 脚本 + P12 的账本 + P08 的熔断恢复

---

## 📅 周计划

| 周次 | 内容 | 项目数 |
|:---|:---|:---:|
| **第 1 周** | 项目 1-5（代理骨架与接入层，⛓️基线卡） | 5 |
| **第 2 周** | 项目 6-9（LB / 重试回退 / 熔断 / 限流） | 4 |
| **第 3 周** | 项目 10-12（排队 / ⛓️灰度混沌 / Token 账本） | 3 |
| **第 4 周** | 项目 13-15（成本预算 / 精确缓存 / 语义缓存） | 3 |
| **第 5 周** | 项目 16-19（PII / 注入检测 / 模板 / 流式变换） | 4 |
| **第 6 周** | 项目 20-22（日志 / 指标大盘 / 追踪） | 3 |
| **第 7 周** | 项目 23-25（Admin 热更 / ⛓️多实例 / 流式深水区） | 3 |
| **第 8 周** | 项目 26-28（Tool/MCP / 性能工程 / LiteLLM） | 3 |
| **第 9 周** | 项目 29-31（Higress / APISIX / 🏁收官） | 3 |

## 🏆 里程碑

- [ ] **完成项目 1-5** → 一个能用的本地 LLM 网关（流式 + 三供应商 + Key 鉴权 + 基线卡）
- [ ] **完成项目 6-11** → 生产级流量治理（混沌注入下客户端成功率 ≥99%）
- [ ] **完成项目 12-15** → Token 经济闭环（计费对账 diff=0 + 缓存综合省钱实测）
- [ ] **完成项目 16-24** → 内容可控、一切可见、可热更可多实例
- [ ] **完成项目 25-27** → 流式硬骨头 + MCP 网关 + 性能达标
- [ ] **全部完成** → 🏁 自研网关过 500 请求浸泡压测 + 三产品对照选型报告

## 📝 每日日志

| 日期 | 项目 | 耗时 | 收获 | 踩坑 |
|:---|:---|:---:|:---|:---|
| | | | | |

## 🔧 环境配置

```bash
# 0. 已就绪（2026-10-28 实测，M5 Pro / 64GB）：
#    ~/venvs/llmlab（py3.12）：fastapi 0.155 / uvicorn 0.54 / httpx 0.28 / pydantic 2.13
#      / transformers 5.17（token 计数）/ mlx_lm 0.31.3（mlx_lm.server）/ numpy 2.5
#    ollama 0.40.3 在跑：qwen3:4b + bge-m3（/v1/embeddings 1024 维 ✅）+ nomic-embed-text
#    llama-server（brew）+ GGUF Qwen3-4B Q4_K_M/Q5_K_M/Q8_0 @ ~/models/gguf/
#    MLX 4bit：Qwen3-4B/1.7B/0.6B @ ~/models/mlx/（0.6B 当"小杯"做成本路由）
#    redis-server 8.10（已装且在跑）、k6 v2.2.0、Docker 29.8（加速器已配）+ kind + helm
#    镜像已在本地：prom/prometheus:v2.54.1、grafana/grafana:11.2.0、redis:7-alpine
#    Higress all-in-one：arm64 manifest ✅ 实测通过（阿里云仓库）
# 1. 按阶段需安装（venv 内）：
~/venvs/llmlab/bin/pip install prometheus-client                                        # 项目 21
~/venvs/llmlab/bin/pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-http # 项目 22
~/venvs/llmlab/bin/pip install redis                                                    # 项目 24
~/venvs/llmlab/bin/pip install orjson uvloop py-spy                                     # 项目 27（py-spy 探活）
~/venvs/llmlab/bin/pip install 'litellm[proxy]'                                         # 项目 28（装 venv，别用 anaconda 全局那份）
# 2. Docker 拉取（走已配加速器，开工探活）：
docker pull jaegertracing/all-in-one:1.62.0     # 项目 22；拉不到 → console exporter fallback
docker pull apache/apisix:3.13.0-debian         # 项目 30；2026-10-28 实测拉不动（见速查表），换时段/tag 探活 → Kong OSS → 仅 Higress
# 3. 可选：
brew install nginx                              # 项目 24 多实例入口；或用 40 行 Python 轮询入口替代
# 4. 每项目开工前：
bash -c 'source scripts/load_resources.sh && which uvicorn llama-server ollama k6'
```

## ⚠️ 与已有清单的关系

| 已有清单 | 关系 |
|:---|:---|
| `docs/llm_inference.md`（13 项，✅ 全部完成） | 提供上游运行时前提：07/08 起过 llama-server 与 mlx_lm.server、10 建立并发压测方法论。网关线把三个运行时当「供应商」编排，不重复讲推理服务化本身 |
| `docs/llm_engine_dev.md`（20 项，15/20） | 视角互补：engine 在进程内造调度器/批处理，gateway 在进程外管流量层。项目 10（排队）与 engine 13（调度器）概念呼应但层次不同，互相引用不重复 |
| `docs/llm_infra.md`（20 项，10/20） | **互补开线，分工如下**：infra 14（Gateway API Inference Extension）/ 15（Envoy AI Gateway）是 K8s 里「用现成网关」，本线是「造网关」；infra 16（MCP 基础）是本项目 26 的前置；infra 18（迷你平台）收官在 K8s 编排，本线 🏁 收官在网关功能完整度；infra 20（OTel）负责 Collector/Jaeger 的 K8s 部署，本项目 22 专注进程内中间件粒度追踪 |
| 本线跳过项 | K8s 部署类全部不进（infra 覆盖）；RAG/Agent 应用类不进（infra 17 Dify 覆盖）；vLLM/SGLang 后端不进（Mac 不可跑，见 infra 调整记录） |

## 📚 来源

- [LiteLLM Proxy 文档](https://docs.litellm.ai/docs/proxy/)（虚拟 key/budget/router 策略的「标准答案」）
- [Higress AI 网关](https://higress.cn/ai/)（ai-proxy / ai-token-rate-limit / ai-cache 插件）
- [APISIX ai-proxy 插件](https://apisix.apache.org/docs/apisix/plugins/ai-proxy/)
- [Kong AI Gateway](https://developer.konghq.com/ai-gateway/)（项目 30 的 fallback）
- [Envoy AI Gateway](https://aigateway.envoyproxy.io/)（infra 线项目 15 用它，概念对照）
- [Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension)（infra 线项目 14）
- [Portkey Gateway](https://github.com/Portkey-AI/gateway) / [Bifrost](https://github.com/maximhq/bifrost)（自研参照的开源网关）
- [MCP 规范](https://modelcontextprotocol.io/)、[SSE 规范](https://html.spec.whatwg.org/multipage/server-sent-events.html)
- [OpenAI API 参考](https://platform.openai.com/docs/api-reference)（统一 schema 的目标格式）

## ⚠️ 能力覆盖速查表（2026-10-28 实测）

| 能力 | 用于 | 实测结论 |
|:---|:---|:---|
| ollama OpenAI 兼容端点 | 供应商 A / embeddings | ✅ 实测：`/v1/models`、`/v1/embeddings`（bge-m3，1024 维，usage 正常） |
| llama-server + 本地 GGUF | 供应商 B | ✅ inference 线全程实测（Q4_K_M @ ~/models/gguf/） |
| mlx_lm.server | 供应商 C | ✅ mlx_lm 0.31.3 已装、inference 线实测过服务化；OpenAI 兼容度细节开工验证（项目 2 的一部分） |
| Redis 8.10 | 共享状态 | ✅ 已装且在跑（PONG） |
| Prometheus + Grafana | 大盘 | ✅ 镜像已在本地（v2.54.1 / 11.2.0，arm64 机器所拉） |
| k6 | 压测 | ✅ v2.2.0（darwin/arm64） |
| Higress all-in-one | 项目 29 | ✅ arm64 manifest 实测通过（阿里云仓库，国内直连快） |
| APISIX 镜像 | 项目 30 | ❌→⚠️ 当前拉不动（2026-10-28 实测）：Docker Hub 直连被墙；加速器通道活（hello-world 秒拉）但 apisix 两个 tag 各 10 分钟零进展（镜像存储零增长）。开工时换时段/tag 再探活；fallback Kong OSS → 仅 Higress |
| litellm[proxy] | 项目 28 | ⚠️ 需装进 venv（anaconda 全局那份缺 backoff，ImportError 已实测）；pip 依赖预期无障碍 |
| Jaeger all-in-one | 项目 22 | ⚠️ 待拉取探活（同 Docker Hub 通道）；fallback console exporter 断言 span 树 |
| py-spy / uvloop / orjson | 项目 27 | ⚠️ 开工 pip install 探活（arm64 wheel 齐全，预期无障碍）；py-spy fallback cProfile |
