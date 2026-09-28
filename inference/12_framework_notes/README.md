# 12 · 推理框架横向选型笔记：把 11 个实验的数据变成决策

> 前面 11 个实验攒下了一摞数据卡：基线、量化三角（体积/速度/质量三者的取舍）、双格式对比、服务化、KV 账本（上下文缓存的内存记账）、并发甜点、投机解码（小模型草稿加速大模型生成的技术）。本篇做两件事：用收集器把数据卡汇成《档案附录》（可复核），然后回答那个终极问题——**llama.cpp / MLX-LM（Apple Silicon 上的本地推理框架，Python 生态）/ ollama / vLLM 与 SGLang（面向 GPU 数据中心的高吞吐推理引擎），什么场景选谁？上了真 GPU 哪些经验能带走？**

## Background

11 个实验留下了 7 张数据卡，但数据不自动变成决策：79.7 与 91.1 tok/s 散落在各卡里，没有横向对比就得凭印象选型。

Mac 上的结论还有个「保质期」问题：哪些经验能平移到 GPU 服务器、哪些只在 Apple Silicon 成立，不逐条标定，迁移时就会把失效的当万能的。

本篇的做法是让文档也成为实验：收集器脚本（`demo_collect.py`）照清单抓取数据卡，保证附录与卡片同源可复现；选型结论则每条都注明数据出处。

## What

选型笔记由两部分组成：Mac 端三框架（ollama、llama.cpp、MLX-LM）全部基于本机实测数据；数据中心双雄（vLLM、SGLang）标注为文献要点、本机未实测。

可以把框架选型想象成挑交通工具：模型能力（权重）决定「能拉多少货」，框架能力（调度/缓存/并发）决定「开得多顺」，场景决定选哪辆。但和挑车不同的是，框架的工程能力可以被精确测量——实验 04-11 已经量好了。

| 框架 | 定位 | 数据来源 |
|---|---|---|
| ollama | 个人桌面助手 | 本机实测 |
| llama.cpp / llama-server | 服务化首选 | 本机实测 |
| MLX-LM | 开发首选 | 本机实测 |
| vLLM / SGLang | 数据中心 | 文献要点 |

## When to Use

典型场景：

- 技术栈决策：日常自用、给 agent 当后端、自己写代码做实验，各选哪个框架；
- 平台迁移评估：从 Mac 换 GPU 服务器前，盘点哪些经验能带走、哪些要重学；
- 复核与追溯：用收集器重新生成附录，核对选型结论的数据出处。

何时不用它：

- 只用一个框架且没有切换场景 → 笔记没有决策价值；
- 数据卡还没攒齐 → 先跑前面的实验，本篇 apply 会如实列出缺哪张卡。

| 场景 | 推荐 | 依据 |
|---|---|---|
| 日常自用 | MLX 4bit | 107 tok/s，峰值内存最低 |
| agent / 团队后端 | llama-server + Q4_K_M（llama.cpp 的 4bit 量化格式） | 最优并发点（甜点）4 并发、峰值 ~195 tok/s、prompt cache（复用已算过的输入前缀）命中 4 倍 |
| 上云第一天 | vLLM + 同族模型 AWQ 量化（AWQ：GPU 上常用的 4bit 权重量化格式，对应 Mac 端的 Q4_K_M 角色） | 压测口径照搬实验 10 |

## Quick Start

前置条件：实验 04-11 的数据卡已写入仓库根 `results/`；缺卡时 apply 会如实列出。

```bash
cd inference/12_framework_notes
./framework_notes.sh        # 默认 all：校验数据卡齐全 → 生成选型附录
./framework_notes.sh apply  # 只校验：缺哪张卡如实列出
./framework_notes.sh clean  # 清 tmp/
```

诚实预期：产物写入 `results/framework_archive_appendix.md`，内容是各数据卡的前几行表格摘录——它不产生新数据，只做同源汇编；选型结论的判断在下面两节。附录开头（真实节选）：

```
# 推理实验档案 · 数据附录（收集于 2026-09-16 15:14:38）

全部结论可在 results/ 原卡复核；本附录只保留表格主体。

（其后为各数据卡的表格主体，如「性能基线卡」「GGUF 量化三角卡」等）

| 模型 | 平均 TTFT (ms) | 平均 decode (tok/s) | 峰值内存 (GB, 长上下文题) |
```

## How It Works

### 本机三框架（全部实测）

| 框架 | 定位 | 本机实测口径 | 出处 |
|---|---|---|---|
| **ollama** | 个人桌面助手，一键管模型 | 4B 91 tok/s（`--verbose`） | 实验 02 |
| **llama.cpp / llama-server** | 服务化首选：slots（每个并发请求占用的处理槽位）、prompt cache、量化生态 | Q4_K_M 91 t/s；cache 命中 4 倍；甜点 4 并发 180 t/s | 实验 05/07/10 |
| **MLX-LM** | 开发首选：本机最快、Python 无缝 | 4bit 107 tok/s；自转与社区版等价 | 实验 03/06 |

**一句话决策**：日常助手用 ollama，给 agent 当后端用 llama-server，自己写代码做实验用 MLX-LM。

### 数据中心双雄（文献要点，本机未实测）

- **vLLM**：PagedAttention（把 KV cache——推理时缓存的上下文——像操作系统分页一样切块管理，避免整块预留显存）+ continuous batching（请求随到随拼进同一批、逐 token 动态进出）+ prefix hashing（相同前缀的 KV 只算一份），吞吐导向——Linux + CUDA 专属，Mac 跑不了。例：64 个请求各带 2K token 相同系统提示，无共享时这段提示要算 64 次；PagedAttention + prefix hashing 下相同 KV 块只存一份、按页共享；
- **SGLang**：RadixAttention 把前缀缓存组织成树、结构化输出（grammar 约束）快，调度与约束场景导向。例：多轮 agent 对话每轮都在上轮前缀后追加，Radix 树命中旧前缀、只增量计算新 token。

### Mac → GPU：经验迁移清单（验收项）

**直接平移（心智资产）**：

1. prefill（处理输入的阶段）/decode（逐 token 生成阶段）两段式模型与 TTFT（Time To First Token，首 token 延迟）/tok/s 口径；
2. KV 内存公式与「按请求叠加」的账本思维（数字换成显存）；
3. 量化三角（体积/速度/质量）的实测方法论；
4. 采样参数语义（temperature/top-p 与速度无关，只改分布）；
5. prompt cache 的命中条件（前缀逐 token 一致）；
6. 分位数压测方法（P99 比平均值诚实）；
7. 控制变量：同底座、同题池、同口径的基线思维。

**要重学（环境资产）**：

1. 显存边界取代统一内存：KV/权重挤的是昂贵得多的 HBM（High Bandwidth Memory，GPU 上的高带宽显存，容量远小于统一内存且按卡计价）；
2. batch 维度成为一等公民：continuous batching 取代 slot 排队；
3. PagedAttention：KV 分页与 prefix hashing 是单机 llama-server 没有的；
4. 张量并行与多卡切分；
5. 占卡成本核算：吞吐的对手是每小时租金，不是「卡不卡」；
6. llama.cpp 的 slot 并发参数失效，换成调度器配置。

### YAML 关键字段

`configs/frameworks.yaml`：

```yaml
frameworks:
  - name: llama.cpp
    本机实测:                     # dict ⇒ 有实测，decode 字段进附录
      decode: "Q4_K_M 91 t/s（实验 05/06 llama-bench）"
      服务: "…（实验 07）"
  - name: vLLM
    本机实测: 无（文献要点）       # str ⇒ 文献要点，进"要点"通道
collect:
  cards:                          # 收集器照单抓取，路径与 results/ 一致
    - { name: 性能基线卡, path: "results/baseline_card.md" }
```

## Pitfalls & Q&A

真实踩过的坑：

- 收集器判断「是否有实测」用的是 `isinstance(本机实测, dict)`——字符串「无（文献要点）」会走错分支；
- 附录截取每卡前几行表格，改了卡的表头要同步检查附录。

**Q1：为什么 vLLM 上不了 Mac？**
它的核心优势 PagedAttention/continuous batching 围绕 CUDA kernel 与显卡显存管理构建，没有 Metal 后端。Mac 上的对应物是 llama-server 的 slot 与 MLX 的整块缓存——能力相似，机制不同。

**Q2：ollama 与 llama.cpp 是什么关系？**
ollama 把 llama.cpp 当推理引擎，自己负责模型管理（pull/版本/存储）与协议封装。所以 ollama 的速度数据 ≈ llama.cpp，但可调参数少得多——适合「用」，不适合「调」。

**Q3：什么信号说明该从 Mac 换到 GPU 服务器？**
三个硬信号：并发 P99 持续超 1 秒（实验 10 的排队税）、上下文需求让 KV 账单吃满内存（实验 09 的公式）、或需要 7×24 稳定性（Mac 要睡眠、要 GUI）。

**Q4：量化在 GPU 上还重要吗？**
重要但形态不同：A100/H100 的瓶颈从「容量」变成「带宽与批量」，FP8/INT8 比 4bit 更常见；而容量受限的推理（长上下文、大 batch）依然依赖 4bit/AWQ。

**Q5：本系列与生产部署的最大认知差是什么？**
单机实验默认「一个请求独占世界」；生产默认「所有请求共享一切」。把每个优化放回 batch 维度重新评估，是从学到会的分水岭。
