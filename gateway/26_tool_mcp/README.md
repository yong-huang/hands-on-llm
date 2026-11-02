# 26 · Tool 调用流式透传：增量拼装与 finish_reason

> LLM 的 tool_calls 在流式响应中以增量碎片到达——本篇在网关层透传它们，
> 验证增量拼装后 `name=get_weather args={"city": "北京"}` 完整可解析。
>
> 实测：流式 tool_calls 增量拼装完整（name + arguments）、非流式 tool_calls
> 透传、流式 finish_reason=tool_calls 正常收尾。

## Background

LLM 的 function calling（工具调用）输出格式与普通文本不同：assistant 消息的
`tool_calls` 字段携带函数名和参数，且在流式模式下以增量碎片到达（第一个
chunk 可能有函数名和半个参数，后续 chunk 补全剩余参数）。网关需要透传这些
碎片而不丢失或损坏。

tool_calls 的增量拼装是客户端的职责（OpenAI SDK 内置），但网关必须保证
碎片**原样到达**——不丢、不重、不改。这看似简单，但在 schema 校验（实验
02 的 UnifiedMessage 没有 tool_calls 字段）和流式重传（实验 07 的
OpenAICompatProvider.stream 只处理 content/reasoning）两个环节都可能丢失。

## What

Tool 调用透传是网关对 `delta.tool_calls` 的无损转发。可以把 tool_calls
增量想象成拼图碎片：每个 chunk 带一片拼图（函数名或参数的一部分），客户端
负责拼图——但和拼图不同的是，网关不能为了「检查完整性」而拆开碎片再重新
包装（那会引入 bug），必须原样转发。

| 断言 | 机制 | 实测 |
|:---|:---|:---|
| 流式增量拼装 | delta.tool_calls 原样转发 | name=get_weather args=完整 |
| 非流式透传 | UnifiedChatResponse + tool_calls 手动透传 | ✅ |
| finish_reason | tool_calls → 原样透传 | [DONE] 正常收尾 |

## How It Works

### 增量拼装的三个来源

tool_calls 的碎片分布在三个位置：`delta.tool_calls` 数组（每个元素含 id/
type/function 的一个片段）、`finish_reason=tool_calls`（收尾信号）、以及
非流式响应的 `message.tool_calls`（完整版）。网关对三个位置的透传策略不同：
流式用 sse_bytes 原样转发 delta.tool_calls 数组，非流式在 UnifiedChatResponse
校验后手动补上 tool_calls（schema 没有该字段），finish_reason 原样透传。

### 增量拼装的客户端视角

客户端收到多个 `delta.tool_calls` 片段后，按 `index` 分组、按 `id` 关联、
按 function.arguments 字符串拼接——最终得到完整的函数调用。网关不需要做
这个拼装（那是 SDK 的职责），但必须保证碎片按序到达且内容不变。

## Pitfalls & Q&A

**Q1：为什么 UnifiedMessage 没有 tool_calls 字段？** 统一 schema 最初只覆盖
text 生成——tool_calls 是后续实验（本篇）加入的能力。手动透传避免了改 schema
的连锁影响，但长期应把 tool_calls 加入 schema。

**Q2：增量 arguments 为什么是字符串拼接？** OpenAI 的 function calling 中
arguments 是一个 JSON 字符串，流式模式下按字符切片传输。客户端拼接后
json.loads 得到完整参数对象。网关不需要解析参数内容。
