# 12 · Token 计数与用量账本：预估、记账与上下文守卫

> 网关要知道每个请求「花了多少 token」：本地 Qwen 分词器预估 prompt（与上游
> 同族分词器，同口径），usage 并排落 SQLite 账本，上下文超限在发上游之前拒绝。
>
> 实测：首条校准模板开销（10 token）后 29 条长文本预估偏差最差 0.00%；100 个
> mock 请求账本对账 diff=0；--max-ctx 1024 下 2000 token prompt → 400 且上游
> 零调用；max_tokens=50 → ollama 实际 completion 恰 50。

## Background

限流（09）用字符启发式做 token 预估——量级正确但粗糙。计量要回答的是另一个
量级的问题：这个请求按什么价记账（实验 13 的成本）、这个 prompt 放不放得进
模型的上下文窗口。两个问题都需要接近真实的 token 数，以及一本可对账的账。

不做计量的后果分两层：账面上（谁用了多少无从审计）与行为上（超长 prompt 直达
上游，换来一个昂贵的 context_length_exceeded——上游白白处理了几千 token 的
预填充才拒绝它）。

本篇用「本地分词器预估 + 上游 usage 回填 + SQLite 账本」三层结构回答。

## What

TokenCounter 用 transformers 离线加载本地 Qwen tokenizer——与 ollama/llama.cpp
运行的 Qwen 模型同族同词表，预估的内容 token 数与上游 usage 天然同口径。

可以把账本想象成水表：预估是「用水前的读数」，上游 usage 是「实际用量」，两者
并排落一行——但和水表不同的是，水表只管量，账本还要管「这水放不放得进池子」
（上下文守卫）。

| 层 | 职责 | 实测 |
|:---|:---|:---|
| 预估 | 本地分词器数 message 内容 | 校准后偏差最差 0.00% |
| 守卫 | est > max_ctx → 400，上游零调用 | mock 计数停增 |
| 账本 | usage 并排落库 + /internal 汇总 | 100 行对账 diff=0 |

![minigw Token 账本](images/token-ledger.dataflow.svg)

> 🌐 **交互版**：本地打开
> [`images/token-ledger.dataflow.html`](images/token-ledger.dataflow.html)。
> 主路径展示「预估 → 守卫 → 上游 → usage 回填 → 账本」的完整数据流与两路对账；
> 底部卡片记录校准方法与首跑踩坑。

## When to Use

典型场景：

- **成本计量前置**：账本行是实验 13 成本计价的原料（token 数 × 单价）；
- **上下文守卫**：max_ctx 内拒绝超长 prompt，把上游从「昂贵的注定失败」里
  解救出来；
- **用量审计**：按 key/model/部署维度回答「谁在什么时候用了多少」。

何时不用：纯转发玩具（无计量诉求）；需要计费级精度时——账本的上游 usage 列
就是计费口径，预估列只做守卫与容量规划。

| 口径 | 来源 | 用途 |
|:---|:---|:---|
| 预估（本地分词器） | 发上游之前 | 守卫、容量规划 |
| 实际（上游 usage） | 响应回填 | 计费、对账 |
| 模板开销 | 首条样本校准的常量 | 两者换算 |

## Quick Start

前置：ollama 运行（qwen3:4b）；本地 Qwen tokenizer 目录
（`~/models/mlx/Qwen3-4B-Instruct-2507-4bit` 自带 tokenizer 文件）。

```bash
cd gateway/12_token_ledger
./token_ledger.sh            # 默认 all：apply（四断言，约 3 分钟）+ observe
./token_ledger.sh observe    # /internal/ledger 对账视图 + 账本行样例
./token_ledger.sh clean      # 删验收卡与 ledger.db
```

apply 阶段真实输出（节选）：

```
[验收 ①] 30 条长文本：Qwen 分词预估 vs ollama usage（首条校准后 ≤2%）
  ✅ 29 条样本偏差 ≤2%（最差 0.00%，模板开销校准为 10 token）
[验收 ③] max_ctx=1024：~2000 token prompt → 400，上游零调用
  ✅ 400 context_length_exceeded，mock 计数停增（100==100）
```

诚实预期：预估的 0.00% 是「同族分词器 + 常量校准」的结果，前提是上游同模型
家族——换不同词表的上游（Llama 系）偏差会回到个位数百分比，届时校准系数从
常量退化为按模型的映射；守卫阈值 max_ctx=1024 是实验口径，生产按模型真实
窗口设。

## How It Works

### 预估与上游 usage 的换算

本地分词器数的是 message 内容；上游 prompt_tokens 数的是「chat-template 渲染
后的完整 prompt」（角色标记、模板 token 都在内）。两者差一个固定常量——首条
样本校准（`overhead = actual - est`）。

此后 `est + overhead` 与 actual 对比。验收 ① 用 30 条 500+ token 的长文本：
常量被分母摊薄后，偏差收敛到 0.00%。

### 守卫在路由之前，失败便宜

上下文守卫插在准入之后、路由之前：预估超限直接 400 `context_length_exceeded`，
上游连接都没建。

对照成本：让上游处理 2000 token 预填充再拒绝，白白烧一次 prefill。守卫的失败
便宜是它必须前置的理由。max_tokens 同理钳制到 `max_ctx - est` 的剩余量。

### 账本的两列并排

每成功请求一行：`est_prompt_tokens`（本地预估）与 `prompt_tokens/completion_
tokens`（上游 usage）并排落库——预估与实际的偏差在账本里天然可审计。对账
（验收 ②）走两条路：SQL 直接求和与 /internal/ledger 汇总端点，diff 必须为 0。

### 记账只记成功的请求

失败请求（403/429/404/上游 502）没有 usage 可记，不落账本行——账本的行数
= 成功请求数，这是与错误率面板（实验 21）互不污染的边界。

## Pitfalls & Q&A

真实踩过的坑：

- **早期守卫的 400 撞上未初始化变量**：守卫抛 400 在 canary_cfg 赋值之前，
  统一 except 出口引用它直接 UnboundLocalError。解法：路径变量在 try 顶部
  初始化——每个「提前返回」都要检查它经过的 except 依赖哪些变量。
- **模板开销不是 0**：只数 content 会让短 prompt 偏差 40%+（18 个 prompt
  token 里 10 个是模板）。校准一次常量，比复刻上游 chat template 便宜一个
  数量级。
- **k6 之外的 JSONDecodeError 排查方向**：lab 里 `r.json()` 报错先看网关日志
  ——500 空响应体不是「响应格式问题」，是服务端在处理这个请求时崩了。

**Q1：为什么用本地分词器而不是让上游返回？** 守卫必须在发上游之前判定——
那时只有预估可用。上游 usage 是事后数据，只能记账不能守卫。两者并排落库
正是为了让「预估算得准不准」可审计。

**Q2：流式请求的 usage 怎么记账？** 本篇只记非流式（OpenAI 流式的 usage 在
末块，需 stream_options 支持，三运行时行为各异——实验 25 的流式深水区统一
处理后回补）。流式请求的账本行缺 usage 列，est 列照记。

**Q3：启发式回退（len/3）什么时候出现？** tokenizer 目录缺失或 transformers
加载失败时——网关不能因为计量组件失败而拒绝启动，但 /internal/ledger 会
标注 heuristic 状态让降级可见。

**Q4：max_ctx 为什么是全局参数而不是每模型的？** 本篇的装置只有一个模型家族
（Qwen3 系，词表一致）。多模型家族时 max_ctx 应挂在注册表的部署配置上
（models.yaml 加字段）——那是配置模型的事，机制不变。
