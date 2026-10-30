# 19 · 流式安全的响应变换：think 剥离与 JSON 校验重试

> 思考模型（Qwen3 系）的 `<think>…</think>` 块会被 chunk 切在任意字节边界
> （`<th` + `ink>`）——本篇的状态机在字节流上做无损剥离，客户端只见正文；
> JSON 模式的非法输出自动重试一次。
>
> 实测：1000 次 2-13 块随机切分的伪流剥离零失败（正文与原始答案逐字一致）；
> 端到端 mock 回 think 块 → 客户端零标签残留；JSON 非法 → 上游恰收 2 次
> （重试各 1）；x-keep-think: 1 透传原样；变换附加延迟 0.15ms。

## Background

思考模型把推理过程放在 `<think>` 块里输出——推理有价值（客户端可能想展示
思考过程），但多数面向终端的业务只要正文。上游不剥离（保持原始流），剥离的
责任自然落在网关。

流式剥离的难点是字节边界：`<think>` 7 个字节可能被切在任意位置——`<th` 结尾
的 chunk 后面跟着 `ink>` 开头的 chunk。朴素的 per-chunk 正则会在边界处漏检，
残留半个标签给客户端。

JSON 模式（response_format=json_object）则面临「模型偶尔不守规矩」：输出的
内容不是合法 JSON。一次自动重试通常就能解决（采样波动），重试的幂等边界
在实验 07 已定义——本篇只在非流式上启用重试。

## What

ThinkStripper 是一个流式状态机：TEXT → IN_THINK 两态推进，缓冲「可能与标签
前缀重叠」的尾部——只有确认不构成标签前缀的文本才放行。

可以把剥离器想象成字幕过滤员：遇到「思考开始」的标记就把后续内容静音，直到
「思考结束」——但和人工过滤不同的是，标记本身可能被切成两半，过滤员必须
记住半截标记等下一句补全。

| 断言 | 机制 | 实测 |
|:---|:---|:---|
| 跨 chunk 剥离 | 状态机 + 前缀缓冲 | 1000 次随机切分零失败 |
| 端到端 | mock 回 think 块 → 客户端只见正文 | 零标签残留 |
| JSON 重试 | 校验失败 → 重试一次 | 上游恰收 2 次 |
| 开关 | x-keep-think: 1 透传 | `<think>` 保留 |
| 开销 | 纯字符串状态机 | 附加 0.15ms |

![minigw 流式变换](images/stream-transform.dataflow.svg)

> 🌐 **交互版**：本地打开
> [`images/stream-transform.dataflow.html`](images/stream-transform.dataflow.html)。
> 主路径展示「chunk 进 → 状态机 → 放行/缓冲」与 `<th|ink>` 切分实例；底部卡片
> 记录断言口径与参数错位的教训。

## When to Use

典型场景：

- **思考模型面向终端业务**：正文直接展示给用户，think 块剥离（或前端展示
  折叠面板时透传——x-keep-think 开关）；
- **结构化输出的质量闸**：json_object 模式的自动重试把「偶尔不合法」的采样
  波动消化在网关内；
- **多模型差异抹平**：带 think 与不带 think 的上游混部时（实验 06 部署组），
  网关剥离让客户端看到统一格式。

何时不用：客户端要展示思考过程（透传开关）；纯文本模型（状态机空转，0.15ms
的开销可忽略但无收益）。

| 方案 | 差异 | 什么时候选它 |
|:---|:---|:---|
| 上游关 think | ollama think:false（但 OpenAI 端点被忽略） | 原生端点可关 |
| 网关剥离（本篇） | 模型无关、可开关 | OpenAI 兼容端点 + 混部 |
| 前端正则剥离 | 每个客户端各写一套 | 一次性页面 |

## Quick Start

前置：无（可配置 mock 由 lab 拉起——think 块与非法 JSON 应答都由 /config
注入）。

```bash
cd gateway/19_stream_transform
./stream_transform.sh            # 默认 all：apply（五断言）+ observe（开关对照）
./stream_transform.sh observe    # 默认剥离 vs x-keep-think 透传对照
./stream_transform.sh clean      # 删验收卡与 keys.db
```

apply 阶段真实输出（节选）：

```
[验收 ①] <think> 跨 chunk 剥离 1000 次（2-13 块随机切分）
  ✅ 1000 次随机切分剥离，失败 0（正文与原始答案逐字一致）
[验收 ③] JSON 模式：首次非法 → 自动重试 → 单个合法响应
  ✅ 上游恰收 2 次（首次 + 自动重试各 1）
[验收 ⑤] 变换层附加延迟 p50 < 5ms
  ✅ 剥离 1.4ms vs 透传 1.2ms → 附加 0.15ms
```

诚实预期：剥离假设 think 块在 assistant 输出内且标签配对——嵌套 think（模型
输出畸形）会退化为「从首个 `<think>` 到流结束全剥」，flush 丢弃未闭合块；
JSON 重试只在非流式生效（流式的重试边界在实验 07 已定义为提交前）。

## How It Works

### 状态机与标签前缀缓冲

TEXT 态下扫描 `<think>`：找到 → 吞掉标签转 IN_THINK；没找到 → 检查缓冲尾部
是否是标签前缀（`<`、`<t`、`<th`…）——是则 hold 等下一 chunk，否则放行。

IN_THINK 态对称地找 `</think>`。flush 时 TEXT 态残留放行，IN_THINK 态残留
丢弃（未闭合的半截思考不该给客户端）。

### 部分前缀函数

`_partial_suffix(buf, tag)` 从最长可能（len(tag)-1）向下试探 buf 尾部是否
tag 的前缀——`<th` 是 `<think>` 的前缀（hold 3 字符），`<tx` 不是（全放行）。
这个函数是跨 chunk 剥离的核心：它把「标签被切断」从漏检变成「等下一块」。

### JSON 重试的边界复用

重试机制复用实验 07 的 attempt 语义但限定非流式：校验失败 → 同部署重试一次
→ 仍失败则原样返回（客户端自己处理非法 JSON——网关不猜）。流式不重试：
首字节提交后重试会重复前缀（07 的幂等边界）。

## Pitfalls & Q&A

真实踩过的坑：

- **main() 参数错位连续第四篇**：`transform_enabled` 在 create_app 调用里
  传了，main() 里忘了定义——NameError 在网关启动时炸。前两篇（counter 变
  int、decorator 缺失）都是同一族：**每加一个 create_app 参数，main() 的
  局部变量与调用点要同步改**——本篇起 create_app 的参数应重构为 dataclass
  （P20 落实）。
- **heredoc 双重转义**：`\\b` 在 bash heredoc + python 字符串 + r-string
  三层嵌套里变成字面反斜杠——正则测试要独立于模块做（import 后的行为与
  单测对照）。

**Q1：为什么剥离器解码成字符串再处理而不是字节级？** 标签是 ASCII（字节级
切割安全），但正文是 UTF-8 多字节——字节级 hold 可能把汉字切一半，解码残缺。
策略：字节先转 str（增量解码器），字符串级状态机，编码安全与边界安全分离。

**Q2：为什么 JSON 重试只试一次？** 重试是采样波动（temperature>0 时模型偶尔
输出非法 JSON），两次连续非法说明 prompt 本身有问题——重试解决不了，多试
只是烧上游。一次是成本与收益的平衡点。

**Q3：think 剥离和 usage 计数冲突吗？** 不冲突——think 的 token 已计入上游
的 completion_tokens（模型确实生成了它们），剥离只影响展示不影响计费。账本
（12）记的是上游口径。

**Q4：flush 为什么丢弃 IN_THINK 残留？** 未闭合的 think 块 = max_tokens 在
思考中途用尽——半截推理对客户端是噪音（甚至误导）。正文为空的语义由
finish_reason=length 表达，客户端据此可重试。
