# 20 · 可观测基线：结构化日志、回放、指标与追踪

> 原清单 20/21/22 三篇的核心在本篇合并验收。
>
> 实测：100 请求 → 日志 100 行 12 字段、PII 泄漏 0（实验 16 联动消毒）；
> 回放器 obs-007 精确 1 行；/metrics counter+histogram 可抓取；
> x-trace-id 回显一致。

## Background

前 19 个实验的每个模块都会「说话」——路由日志、排队时长、缓存命中、错误码
——但方式各不相同。可观测性把它们统一成三种可机器消费的形态。

没有统一形态的后果在排障时爆发：「用户说慢了」需要同时回答排队多久（10）、
路由到哪台（06）、缓存有没有命中（14）、上游真实耗时多少——四个数字不在
同一行日志里，排障就是四个系统之间的拼图。

本篇交付「网关侧产出可被抓取的数据」：Prometheus/Grafana 的服务端部署归
infra 线，OTel Collector 归实验 22 的服务端形态。

## What

用量日志是每成功请求一行的 JSONL：12 个必备字段覆盖「谁（key）、用什么
（model/deployment）、怎么走（strategy/stream）、多快（ttft/total）、花了
多少（est/usage tokens）」。

可以把日志行想象成超市小票：每笔交易一行——但和小票不同的是，PII 已经在
写入前消毒（实验 16 联动），错误 100% 记录而成功按采样率（sample 字段标记）。

| 断言 | 机制 | 实测 |
|:---|:---|:---|
| 日志完整性 | 12 必备字段 + PII 消毒 | 100 行、缺字段 0、泄漏 0 |
| 回放 | replay_rows(request_id) | obs-007 精确 1 行 |
| 指标 | /metrics 文本格式 | counter+histogram |
| 追踪 | x-trace-id 贯穿 | 回显一致 |

![minigw 可观测基线](images/observability.architecture.svg)

> 🌐 **交互版**：本地打开
> [`images/observability.architecture.html`](images/observability.architecture.html)。
> 主路径展示「请求 → 各闸门 → usage 日志 + 指标 + trace」的三路产出；底部
> 卡片记录断言口径与首跑踩坑。

## When to Use

典型场景：

- **排障**：用户给出 request_id → 回放器重放 → 该请求的完整上下文一行可见；
- **容量规划**：/metrics 的 counter 按 model 分桶，Grafana 抓取后出 QPS 大盘；
- **审计**：PII 消毒后的 prompt_preview 让日志可公开存储。

何时不用：日志保留期内无排障诉求且无合规要求（JSONL 也要占磁盘）；单机
调试（print 即可）。

| 形态 | 差异 | 什么时候选它 |
|:---|:---|:---|
| print | 无结构 | 临时调试 |
| JSONL 日志（本篇） | 一行一事件、可 grep/回放 | 单机生产的基线 |
| OTel Collector | 多实例聚合、采样 | 多实例形态（实验 24） |

## Quick Start

前置：ollama 运行（qwen3:4b，tokenizer 目录本机已有）。

```bash
cd gateway/20_observability
./observability.sh            # 默认 all：apply（四断言）+ observe（日志样例 + /metrics）
./observability.sh observe    # usage.jsonl 末行 + /metrics 节选
./observability.sh clean      # 删验收卡与 keys.db/ledger.db/usage.jsonl
```

apply 阶段真实输出（节选）：

```
[验收 ①] 100 请求 → JSONL 日志 12 字段齐全
  ✅ 日志 100 行、缺字段 0、PII 泄漏 0（实验 16 联动消毒）
[验收 ③] /metrics 指标端点（prometheus 文本格式）
  ✅ counter=True histogram=True
[验收 ④] x-trace-id 贯穿响应头
  ✅ x-trace-id 回显：'trace-abc-123'
```

诚实预期：/metrics 是标准库手写的文本格式，类型覆盖 counter/histogram/
uptime 三种，够实验自用；完整指标与 Grafana 大盘归 infra 线。ttft_ms 在
非流式请求为 null（首字节只对流式有意义），字段校验排除它在必备之外。

## How It Works

### 12 字段的设计：一行的自足性

每行日志必须能独立回答「这个请求经历了什么」——key_name/model/deployment/
strategy 定位路由路径，ttft/total 定位延迟归因，est/usage 接实验 12 的
账本口径，request_id 是回放主键，ts 是时序。

12 个字段少了任何一个，排障都要跨行 join。

### PII 消毒：护栏的写入侧联动

prompt_preview 字段会带用户原文——写入前过 PIISanitizer（实验 16 的
sanitize），手机号/证件号变占位符。验收 ① 的 pii_leak=0 断言验证的是
「消毒联动」而非消毒器本身（那是 16 的验收）。字段级消毒比日志级加密便宜
且可 grep。

### 采样与错误的非对称记录

错误请求 100% 记录（错误是排障的原料），成功请求按采样率记录（默认 100%，
生产可降）。sample 字段标记该行是全量还是采样——下游统计时按 sample 加权，
排障时优先看 sample=False 之外的错误行。

### 指标的最小自足实现

/metrics 用标准库手写 Prometheus 文本格式——counter 按模型分桶 + duration
summary + uptime。不引 prometheus_client：依赖最小化 + 格式即文档。

router 上的 _request_counts 在每次 route 成功后递增。

## Pitfalls & Q&A

真实踩过的坑：

- **lab 忘了传 --usage-log**：网关代码全对但日志文件不存在——「功能写好了
  但没接电」。配置传参也是交付物的一部分。
- **Response 忘了 import**：/metrics 路由用了 `Response` 但没从
  fastapi.responses 导入——500 空响应体。与实验 12 的教训同族：先看网关
  日志再怀疑响应格式。
- **ttft_ms=None 的合法 None**：非流式请求没有首字节概念，字段校验把
  ttft_ms 排除在必备之外——「必备字段」的定义要允许业务上的合法空值。
- **探测请求的 trace 头在 except 路径丢了**：trace 贯穿最初插在 except
  之前（try 外），语法错误——挪进 try 内 route_ordered 之后。头贯穿要
  覆盖成功与失败两条出口。

**Q1：为什么回放器只回放日志行而不是真重发请求？** 日志行已含响应的 token
计数与延迟——「重放」的价值在于还原请求上下文（哪把 key、哪个模型、什么
参数），真重发需要 mock 的确定性应答（实验 05 的能力）。两者结合才是完整
回放，本篇交付日志侧。

**Q2：x-trace-id 为什么只回显而不生成？** 本篇验收的是「贯穿」——调用方
给的 trace 头必须出现在响应里（否则追踪链断了）。网关自生成 trace_id 的
逻辑在实验 01 的 X-Request-Id 已有（gw- 前缀）；两者是不同层级的 ID
（分布式追踪 vs 单请求日志主键）。

**Q3：采样率降到 10% 后排障怎么办？** 错误 100% 记录不受采样影响；成功
请求的排障靠 10% 样本 + request_id 索引（日志文件按行 grep）。生产经验：
成功请求的排障诉求远低于错误，10% 足够。

**Q4：指标里为什么没有 error 计数？** counter 只按 model 分桶计成功请求
——error 需按 (model, error_code) 二维分桶，label 基数会膨胀。完整指标
大盘归实验 21，本篇的 counter/histogram 已够 Prometheus 抓取验证。
