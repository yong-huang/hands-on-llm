# 13 · 🏁 服务化收官：正式服务、压测报告与推理实验档案

> 全系列的终点：把 12 个实验选出的最优组合（llama-server + Q4_K_M）跑成一台
> 正式服务，用实验 10 的口径过压测，然后把 01-12 的数据汇编成《推理实验档案》。
> 学完这课，你能回答："给定一台 Mac 和一个需求，模型怎么跑起来最划算"
> ——并且有一套自己的数据背书。

## 1. 为什么需要它

- **收官 = 收口**：单点实验的数据要汇编成一条故事线，才构成"档案"而非"笔记堆"；
- **服务要以"过压测"为交付标准**：起得来不算完，0 错误、分位达标、可复现才算；
- **上 GPU 的对照要提前想**：本实验的 README 就是那份《上真 GPU 对照笔记》。

## 2. 总览：核心机制一图看懂

![收官服务拓扑](images/capstone-service.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/13_capstone/images/capstone-service.html)
> （或本地打开 [`images/capstone-service.html`](images/capstone-service.html)）。

**怎么看这张图**：OpenAI 客户端与压测器都打 :8901 的 llama-server；Q4_K_M
权重经 mmap 驻留统一内存，Metal 直接零拷贝计算；压测结果与全部数据卡汇入
`results/` 的实验档案。

**心智模型一句话**：正式服务 = 最优组合 + 压测达标 + 数据可追溯。

## 3. 快速开始

```bash
cd inference/13_capstone
./capstone.sh              # 默认 all：起服务 → 压测 → 汇档案 → 收服务
./capstone.sh serve        # 只起正式服务（保持运行，供日常使用）
./capstone.sh bench        # 对运行中的服务补一轮压测
./capstone.sh clean        # 收服务 + 清 tmp/
```

产物：`results/service_report.md`（服务报告）+ `results/experiment_archive.md`
（推理实验档案）。

## 4. 核心概念

### 4.1 服务报告（真实数据）

| 并发 | 吞吐 (tok/s) | TTFT P50 (ms) | P90 (ms) | P99 (ms) | 错误 |
|---|---|---|---|---|---|
| 1 | 78.5 | 60 | 203 | 203 | 0 |
| 2 | 127.3 | 78 | 213 | 213 | 0 |
| 4 | 194.8 | 89 | 270 | 270 | 0 |
| 8 | 193.4 | 2544 | 2680 | 2680 | 0 |

**服务结论**：峰值吞吐 **194.8 tok/s**；交互安全并发（P99 ≤ 500ms）为 **4 路**；
全梯度 0 错误，脚本起停无残留。与实验 10 的基线轮吻合（±3%），口径可复现。

### 4.2 推理实验档案：01-12 一条故事线

`results/experiment_archive.md` 按六幕汇编（每幕附数据表，可溯源到原卡）：

1. **定档**（01）：64GB 统一内存档 → 全程对照组的地基；
2. **跑起来**（02-03）：模型解剖 + token/采样语义；
3. **基线**（04）：TTFT/tok/s/内存三指标，全系列对照组；
4. **压缩**（05-06）：Q4_K_M 甜点 + MLX 4bit 本机最快；
5. **服务化**（07-08）：cache 4 倍命中、公平排队 vs slot 交错；
6. **账本与校准**（09-11）：KV 144KiB/token 零误差、甜点=slot 数、投机解码
   中性偏负——数据对"聪明算法"的理性校准。

### 4.3 《上真 GPU 对照笔记》（12 条，验收 ≥10 条）

**平移项（心智资产）**：
1. prefill/decode 两段式模型：TTFT 与 tok/s 的归因不变；
2. KV 内存公式：144 KiB/token 的算法照抄，把"统一内存"换成"显存"；
3. 量化三角方法论：体积/速度/质量的控制变量实验设计；
4. 采样参数语义：与速度无关，只改分布；
5. prompt cache 命中条件：前缀逐 token 一致；
6. 分位数压测：P99 优先于平均值；
7. 基线思维：同底座同题池同口径，单轮数字不可迷信；
8. token ≠ 字：中文成本、计费与延迟的语言差异。

**重学项（环境资产）**：
9. 显存边界：HBM 容量昂贵且不可与系统内存互借；
10. continuous batching 取代 slot 排队：并发语义重学；
11. PagedAttention / RadixAttention：KV 分页与前缀树是单机没有的机制；
12. 占卡成本：吞吐的对手是每小时租金；多卡还要学张量并行与通信开销。

## 5. YAML 关键字段

`configs/capstone.yaml`：

```yaml
service:
  model_quant: Q4_K_M    # 选型依据：实验 05/06 的甜点档
  port: 8901             # 正式服务端口，与实验环境的 8932/8933/8934 区分
  slots: 4               # 实验 10 的甜点值直接落进生产参数
bench:
  levels: [1, 2, 4, 8]   # 与实验 10 完全同口径，报告可直接对比
```

**坑清单**：
- `demo_summary.py` 里 `re` 模块忘了 import 会在压测全部完成后才炸——脚本
  语言也要跑一次 `py_compile`；
- 正式服务端口被占必须 fail-fast（孤儿服务的教训在实验 08 已详细记录）。

## 6. 文件结构

```
inference/13_capstone/
├── README.md                        # 本文件（含 GPU 对照笔记）
├── capstone.sh                      # 主演示脚本（apply|serve|bench|archive|…）
├── demo_loadgen.py                  # 压测器（实验 10 同口径）
├── demo_summary.py                  # 《推理服务报告》
├── demo_archive.py                  # 《推理实验档案》汇编
├── configs/
│   └── capstone.yaml                # 收官服务与压测参数
├── images/
│   ├── capstone-service.architecture.json  # 图源（Typed JSON IR）
│   ├── capstone-service.html             # 交互版架构图
│   └── capstone-service.svg              # 双主题矢量版（README 内嵌）
└── （结果写往 results/service_report.md 与 results/experiment_archive.md）
```

## 7. 深入要点

**Q1：为什么最优组合是 llama-server + Q4_K_M 而不是 MLX（更快）？**
服务能力 vs 单请求速度：agent 场景要 cache、要并发、要生态兼容，llama-server
全都要；MLX 的 107 tok/s 只在"一个 Python 进程自用"时兑现。实验 08 的双框架
对比就是这道选择题的数据版。

**Q2：0 错误压测说明生产可用了吗？**
说明"这台机器、这个负载形状"下稳定。生产还要加：进程守护与崩溃恢复、
请求上限与鉴权、监控告警、以及失败重试语义——本系列刻意的边界是单机实验。

**Q3：档案为什么强调"可溯源"？**
每张表都指向 results/ 原卡，原卡由脚本生成并随 git 提交——结论可以被任何
人重跑验证。这是实验档案与博客文章的本质区别。

**Q4：这 13 个实验覆盖了面试的哪些高频题？**
KV cache 公式与内存估算、量化档位选择、prompt cache 原理、并发与 P99、
投机解码何时负优化、框架选型——每个考点都有你自己的实测数据背书。

**Q5：接下来学什么？**
三条延伸线：微调（docs/llm_finetune.md 姊妹清单）、多模态推理、以及把
本系列全部口径搬上 GPU 服务器重跑一遍——对照笔记已经列好逐条清单。

## 8. 全系列总结

从 `sysctl hw.memsize` 到一台过压测的 OpenAI 兼容服务：**13 个实验、4 个阶段、
8 张数据卡、5 张架构图**。你拥有了这台 Mac 的完整推理账本——什么该信、什么
该测、什么该省，全部有数。跑 `./capstone.sh serve`，让你的 agent 接上它吧。
