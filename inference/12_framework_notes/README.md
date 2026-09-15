# 12 · 推理框架横向选型笔记：把 11 个实验的数据变成决策

> 前面 11 个实验攒下了一摞数据卡：基线、量化三角、双格式对比、服务化、KV 账本、
> 并发甜点、投机解码。本实验做两件事：用收集器把数据卡汇成《档案附录》（可复核），
> 然后回答那个终极问题——**llama.cpp / MLX-LM / ollama / vLLM / SGLang，
> 什么场景选谁？上了真 GPU 哪些经验能带走？**

## 1. 为什么需要它

- **数据不自动变成决策**：79.7 与 91.1 tok/s 散落在各卡里，没有横向对比就得
  凭印象选型；
- **Mac 经验要标定"保质期"**：哪些结论平移到 GPU 服务器、哪些只在 Apple
  Silicon 成立，逐条列清；
- **文档也是实验**：收集器脚本（`demo_collect.py`）保证附录与数据卡同源可复现。

## 2. 总览：核心机制一图看懂

![推理框架版图](images/framework-map.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/12_framework_notes/images/framework-map.html)
> （或本地打开 [`images/framework-map.html`](images/framework-map.html)）。

**怎么看这张图**：上带是本系列实测的 Mac 端三框架（ollama 是 llama.cpp 的壳），
下带是数据中心双雄 vLLM/SGLang（CUDA 专属，本系列未实测、标注为文献要点）。

**心智模型一句话**：模型能力看权重，工程能力看框架，选择看场景。

## 3. 快速开始

```bash
cd inference/12_framework_notes
./framework_notes.sh        # 默认 all：校验数据卡齐全 → 生成选型附录
./framework_notes.sh apply  # 只校验：缺哪张卡如实列出
./framework_notes.sh clean  # 清 tmp/
```

产物写入 `results/framework_archive_appendix.md`。

## 4. 核心概念：选型笔记正文

### 4.1 本机三框架（全部实测）

| 框架 | 定位 | 本机实测口径 | 出处 |
|---|---|---|---|
| **ollama** | 个人桌面助手，一键管模型 | 4B 91 tok/s（`--verbose`） | 实验 02 |
| **llama.cpp / llama-server** | 服务化首选：slots、prompt cache、量化生态 | Q4_K_M 91 t/s；cache 命中 4 倍；甜点 4 并发 180 t/s | 实验 05/07/10 |
| **MLX-LM** | 开发首选：本机最快、Python 无缝 | 4bit 107 tok/s；自转与社区版等价 | 实验 03/06 |

**一句话决策**：日常助手用 ollama，给 agent 当后端用 llama-server，自己写
代码做实验用 MLX-LM。

### 4.2 数据中心双雄（文献要点，本机未实测）

- **vLLM**：PagedAttention 显存分页 + continuous batching + prefix hashing，
  吞吐导向——Linux + CUDA 专属（PagedAttention 深度绑定 CUDA 生态，Mac 跑不了）；
- **SGLang**：RadixAttention 把前缀缓存组织成树、结构化输出（grammar 约束）快，
  调度与约束场景导向。

### 4.3 Mac → GPU：经验迁移清单（验收项）

**直接平移（心智资产）**：
1. prefill/decode 两段式模型与 TTFT/tok/s 口径；
2. KV 内存公式与"按请求叠加"的账本思维（数字换成显存）；
3. 量化三角（体积/速度/质量）的实测方法论；
4. 采样参数语义（temperature/top-p 与速度无关，只改分布）；
5. prompt cache 的命中条件（前缀逐 token 一致）；
6. 分位数压测方法（P99 比平均值诚实）；
7. 控制变量：同底座、同题池、同口径的基线思维。

**要重学（环境资产）**：
1. 显存边界取代统一内存：KV/权重挤的是昂贵得多的 HBM；
2. batch 维度成为一等公民：continuous batching 取代 slot 排队；
3. PagedAttention：KV 分页与 prefix hashing 是单机 llama-server 没有的；
4. 张量并行与多卡切分；
5. 占卡成本核算：吞吐的对手是每小时租金，不是"卡不卡"；
6. llama.cpp 的 slot 并发参数失效，换成调度器配置。

### 4.4 收官推荐组合（数据出处见档案附录）

- **日常自用**：MLX 4bit（107 tok/s，峰值内存最低）；
- **agent / 团队后端**：llama-server + Q4_K_M（甜点 4 并发、峰值 ~195 tok/s、
  cache 命中 4 倍）；
- **上云第一天**：vLLM + 同族模型 AWQ 量化，压测口径照搬实验 10。

## 5. YAML 关键字段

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

**坑清单**：
- 收集器判断"是否有实测"用的是 `isinstance(本机实测, dict)`——字符串
  "无（文献要点）"会走错分支；
- 附录截取每卡前几行表格，改了卡的表头要同步检查附录。

## 6. 文件结构

```
inference/12_framework_notes/
├── README.md                        # 本文件（选型笔记正文）
├── framework_notes.sh               # 主脚本（apply|observe|clean|all）
├── demo_collect.py                  # 收集器：数据卡 → 档案附录
├── configs/
│   └── frameworks.yaml              # 框架矩阵 + 数据卡清单（声明式）
├── images/
│   ├── framework-map.architecture.json  # 图源（Typed JSON IR）
│   ├── framework-map.html               # 交互版架构图
│   └── framework-map.svg                # 双主题矢量版（README 内嵌）
└── （结果写往仓库根 results/framework_archive_appendix.md）
```

## 7. 深入要点

**Q1：为什么 vLLM 上不了 Mac？**
它的核心优势 PagedAttention/continuous batching 围绕 CUDA kernel 与显卡
显存管理构建，没有 Metal 后端。Mac 上的对应物是 llama-server 的 slot 与
MLX 的整块缓存——能力相似，机制不同。

**Q2：ollama 与 llama.cpp 是什么关系？**
ollama 把 llama.cpp 当推理引擎，自己负责模型管理（pull/版本/存储）与协议
封装。所以 ollama 的速度数据≈llama.cpp，但可调参数少得多——适合"用"，
不适合"调"。

**Q3：什么信号说明该从 Mac 换到 GPU 服务器？**
三个硬信号：并发 P99 持续超 1 秒（实验 10 的排队税）、上下文需求让 KV 账单
吃满内存（实验 09 的公式）、或需要 7×24 稳定性（Mac 要睡眠、要GUI）。

**Q4：量化在 GPU 上还重要吗？**
重要但形态不同：A100/H100 的瓶颈从"容量"变成"带宽与批量"，FP8/INT8 比
4bit 更常见；而容量受限的推理（长上下文、大 batch）依然依赖 4bit/AWQ。

**Q5：本系列与生产部署的最大认知差是什么？**
单机实验默认"一个请求独占世界"；生产默认"所有请求共享一切"。把每个优化
放回 batch 维度重新评估，是从学到会的分水岭。

## 8. 总结

选型笔记把 11 个实验的数据收拢成三句话：**本机自用 MLX，对外服务
llama-server，上云换 vLLM/SGLang**——每句话背后都有 results/ 里可复核的卡。
下一实验是全系列终点：实验 13：[🏁 服务化收官](../13_capstone/README.md)，
把最优组合跑成正式服务并汇编完整实验档案。
