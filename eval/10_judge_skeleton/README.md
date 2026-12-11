# 10 · LLM-as-judge 骨架：候选答卷 + judge 四维评审

> 评测开放式生成的输出，人工打分最准但不可扩展。LLM-as-judge 用一个模型给另一个
> 模型的回答打分，四维 rubric × JSON 结构化输出让每条判定可解析、可复跑。本篇搭起
> 最简 judge 骨架：4 个候选模型各在精选题库上答 20 题，GLM-9B 按四维 rubric 评审
> 80 条答卷。读完你能得到一套「生成答卷 → judge 打分 → 结构化解析」的评测流水线，
> 和 judge 可信度的下限自检。

## Background

人工评测开放式生成的输出最准确，但成本高：100 条答卷 × 4 维 rubric 要看几小时，
且不同评审员之间的一致性（inter-rater reliability）引入额外噪声。

LLM-as-judge 的思路是让一个大模型当评审员，按声明的维度和量表打分——速度快、
可扩展、评分标准一致。但 judge 本身也是模型，有自己的偏差（偏爱长回答、偏爱
自家家族的输出、对格式敏感），这些偏差需要在骨架阶段就通过结构化约束来管控。

LLM-as-judge 骨架因此包含两道防线：JSON 结构化输出让 judge 的评分可解析可计数，
而非散在自由文本里靠正则硬抠；一致性自检让 judge 对同一答卷重复打分，验证其
稳定性是否足以支撑后续的偏置分析与排行榜。

## What

LLM-as-judge 骨架是一条「候选答卷生成 → judge 四维评审 → JSON 结构化解析 →
一致性自检」的评测流水线：4 个候选模型各在精选题库抽 20 题上作答，GLM-9B 按
relevance / accuracy / completeness / clarity 四维（每维 1-5 分）评审。

可以把 judge 想象成一个按 rubric 打分的评审员：对每份答卷给四张标签。但和人类
评审员不同的是，它的评分标准来自 prompt 而非训练，对 prompt 措辞和答案风格都
敏感——所以骨架阶段要先把 JSON 解析率和打分一致性钉住，后续实验（偏置体检、
排行榜、三方对账）才有地基。

| 部件 | 文件 | 职责 |
|---|---|---|
| 口径声明 | `configs/judge.yaml` | judge 与候选模型 id、题量、rubric 维度、结果路径 |
| 驱动 | `judge_eval.py` | 答卷生成 + judge 评审 + JSON 解析 + 分卡渲染 |
| 答卷 | `tmp/answers.jsonl` | 80 条：模型 × 题 × 回答原文 |
| 评分 | `tmp/judge_scores.jsonl` | 80 条：模型 × 题 × 原始输出 × 解析后 JSON |
| 分卡 | `results/eval_10_judge_card.md` | 断言账本 + 评审明细 |

![LLM-as-judge 骨架](images/judge-flow.svg)

> 🌐 **交互版**：本地打开 [`images/judge-flow.html`](images/judge-flow.html)（候选模型答卷 → judge 评审 → JSON 解析 → 一致性自检与数据卡）。

## When to Use

典型场景：

- 开放式生成评测的评分基础设施搭建：先钉骨架再跑偏置分析与排行榜；
- judge 模型更换（如 GLM 换 Qwen）后的一致性回归：同答卷重打、同分率入卡；
- 评测体系评审：检查 JSON 解析率、打分一致性、rubric 覆盖是否达标。

何时不用：只需要客观题分数（选择题、数学）时，eval/03 的判分器已经覆盖；
不需要评估开放式生成质量时，judge 是多余的基础设施。

| 做法 | 差异 | 什么时候选它 |
|---|---|---|
| 客观题判分（eval/03） | 零歧义，但只覆盖有标准答案的题 | 选择题/数学题 |
| LLM-as-judge（本篇） | 覆盖开放式生成，但 judge 自身有偏差 | 开放式生成评测 |
| 人工评审 | 最准但不可扩展 | 终审/金标准 |

## Quick Start

前置条件：

- eval/07 精选题库在位；`~/venvs/llmlab` 已建好（含 mlx-lm、httpx、pyyaml）
- GLM-9B-0414-4bit 权重在本地（judge 模型）

```bash
cd eval/10_judge_skeleton
./judge_eval.sh           # 默认 all：apply → observe（答卷 + 评审，约 30-50 分钟）
```

数据卡要点（真机实测）：

| 指标 | 实测 |
|:---|:---|
| 答卷数 | 80 条（4 候选 × 20 题） |
| JSON 解析率 | 100%（80/80） |
| 四维均分 | 15.3 / 20 |

诚实预期：评审约 30-50 分钟（GLM-9B 逐条打分，80 条 × 512 token）。一致性自检
（同答卷重复打 3 次）暂为 ⚠️ 待验——需要额外请求，待后续实验补验。

judge 输出偶发非 JSON 格式，解析兜底（正则抽 JSON 块）让本轮解析率 100%，但更
复杂的 rubric 输出可能跌破 95% 门槛。

## How It Works

### JSON 结构化解析：正则抽块 + 字段校验

```python
# 节选自 judge_eval.py 的 parse_judge_json()
m = re.search(r'\{[^{}]+\}', text)
if not m:
    return None
try:
    d = json.loads(m.group())
    if all(k in d for k in ("relevance", "accuracy", "completeness", "clarity")):
        return d
except (json.JSONDecodeError, KeyError):
    pass
return None
```

正则 `\{[^{}]+\}` 只匹配不含嵌套花括号的最外层 JSON 块，防止 judge 输出包裹
文字时误抓。解析成功后还校验四个维度字段是否齐全，缺任何一个都返回 None——
宁可解析失败也不把残缺结果当成功。

### judge 模型的选择：本机最大模型当裁判

judge 选 GLM-4-9B 而非被测的 Qwen 三档，原因有二：一是它比所有候选都大（9B >
4B），知识面更广、判断更可靠；二是它与所有候选非同家族（GLM vs Qwen），减少
「judge 偏袒同家族输出」这一已知偏差。但 GLM 自身也有偏差——实验 11 会量化。

### 答卷生成与判分分离：同管线两段

答卷生成用候选模型（Qwen3 三档 + DeepSeek），判分用 GLM-9B——两段各自串行、
各自断点续跑。中间产物 answers.jsonl 是独立文件，换 judge 模型时不需要重新
生成答卷，只需重跑第二段（判分）。

## Pitfalls & Q&A

- **judge 输出包在文字里**：现象是 JSON 外有「以下是评审结果：」等引导语。
  解法：正则 `\{[^{}]+\}` 只抽 JSON 块，忽略前后文字。
- **DeepSeek 答卷格式不可控**：关思考后 R1 蒸馏模型的答卷可能过长或含思考痕迹。
  解法：答卷长度不限（判分时截断到 512 token 足够 judge 判断），但答卷原文
  全存 jsonl 供后续实验引用。
- **一致性自检 ⚠️ 待验**：本篇的骨架卡只跑一轮打分，一致性（同答卷重复打 3 次
  取众数）是实验 11 偏差体检的一部分——骨架阶段先钉住解析率，一致性留给扩展。

**Q：为什么选 GLM-9B 当 judge 而不是 Qwen3-4B？**
两个理由：GLM 9B > Qwen 4B（judge 应比被测更强），GLM 与 Qwen 非同家族（减少
同家族偏袒）。但 GLM 也是被测模型之一——它在给其他模型打分的同时也在给自己
打分，这个自偏袒效应是实验 11 的核心检查点。

**Q：四维 rubric 是怎么选的？**
relevance（相关性）、accuracy（准确性）、completeness（完整性）、clarity
（清晰度）——覆盖「答了该答的吗、答得对吗、答得够吗、答得清楚吗」四个层面。
实验 11 的偏差体检会验证 judge 能否区分这四个维度（而不是给出四个相同的分数）。

**Q：80 条答卷够吗？**
够钉骨架：解析率、一致性的统计功效在 30+ 条时已稳定。偏置体检（实验 11）和
排行榜（实验 12）需要更多样本，但那是后续实验的扩量——骨架阶段以最小代价
钉住行为一致性即可。
