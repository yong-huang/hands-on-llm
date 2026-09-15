# 03 · QLoRA 正式训练：600 步、loss 曲线与 checkpoint

> 数据就绪，开始真训：4bit 底座 + r=8 全层 LoRA，在 90 条 Godot 问答上跑
> 600 步。本实验交付三样东西：一条可以解读的 **loss 曲线**、一组 **checkpoint
> 管理**纪律、一段**如实记录的挂机时长**——外加一个重要的诚实发现：
> train loss 0.02 vs valid loss 3.98 的巨大差距意味着什么。

## 1. 为什么需要它

- **训练循环是微调的心脏**：前向 → loss → 反向 → 只更新 LoRA，理解一轮循环
  才能读懂每一个超参的作用方向；
- **loss 曲线是训练的心电图**：哪一段在学习、哪里进平台、有没有过拟合，
  全画在图上；
- **checkpoint 是时间的朋友**：挂机训练必须定期存档，崩溃最多损失一段。

## 2. 总览：核心机制一图看懂

![QLoRA 训练循环](images/qlora-loop.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/finetune/03_qlora_train/images/qlora-loop.html)
> （或本地打开 [`images/qlora-loop.html`](images/qlora-loop.html)）。

**怎么看这张图**：90 条问答按 batch 4 喂入，前向走 4bit 底座 + LoRA 旁路，
loss 只计算回答 token（mask-prompt），反向传播只更新 16.5M 个旁路参数；
每 200 步存一次 checkpoint，每 100 步做一次验证。

**心智模型一句话**：训练 = 循环里让 loss 下降，评估 = 判断下降的是不是真本事。

## 3. 快速开始

```bash
cd finetune/03_qlora_train
./qlora_train.sh            # 默认 all：前置校验 → 600 步训练 → 训练卡
./qlora_train.sh observe    # 幂等重跑（重新训练约 10 分钟）
./qlora_train.sh clean      # 清 tmp/（adapters 保留，是实验 04/06 的输入）
```

挂机守则：`sudo pmset -c sleep 0 displaysleep 15`（插电源、屏幕可灭、系统
不休眠），时按本机实测 0.85~0.97 it/s 估算。

## 4. 核心概念

### 4.1 训练卡（真实数据）

| 迭代 | Train loss | 备注 |
|---|---|---|
| 20 | 3.076 | |
| 80 | 0.318 | |
| 140 | 0.064 | |
| 200 | 0.027 | |
| 320 | 0.023 | |
| 560 | 0.022 | |

**Train loss：3.076 → 0.022**；**Val loss：4.036 → 3.977**（持续下降，未回升）；
速度 0.85~0.97 it/s；峰值内存 8.2GB。

### 4.2 曲线判读：三段式

- **快速学习区（iter 20~140）**：loss 3.08 → 0.06，模型在学领域措辞与格式；
- **平台期（iter 140~600）**：train loss 贴地 0.02——90 条样本已被记住；
- **诚实解读**：train 0.02 vs valid 3.98 的巨大差距就是**记忆化**——验证 loss
  仍在缓慢下降说明还在学，但泛化空间有限。这不是失败，是 90 条小数据集的
  正常形态；实验 04 会用泛化题检验它到底学到了多少"能力"而非"答案"。

### 4.3 checkpoint 管理

`--save-every 200` 产出 0000200/0000400/0000600 三份 adapter 加上最终权重
`adapters.safetensors`。纪律：**实验 04 评估与实验 06 导出都依赖
`adapters/` 目录**，清理脚本默认保留它；崩溃恢复用
`--resume-adapter-file` 从最近存档续训。

### 4.4 时长预期管理

本机实测 0.85~0.97 it/s（batch 4 / seq 1024）：600 步约 10~12 分钟。换算
公式：**挂机时长 ≈ iters ÷ 实测 it/s**。4B 千步在 M 系列是分钟级到十分钟级，
不是小时级——先跑 smoke 拿到 it/s，再决定挂多长。

## 5. YAML 关键字段

`configs/qlora_train.yaml`：

```yaml
train:
  iters: 600              # 90 条 × ~7 epoch：小数据多轮，loss 已进平台期
  batch_size: 4           # 64GB 内存可再加大；加大会降低有效步数
  learning_rate: 1.0e-4   # 与 r=8 匹配的起点，实验 05 做 lr 网格
  max_seq_length: 1024    # 覆盖最长样本（prompt+answer），截断即丢信息
  steps_per_eval: 100     # 验证频率：过拟合检测的分辨率
  save_every: 200         # 崩溃损失上限 = 200 步
  mask_prompt: true
```

**坑清单**：
- `--data` 是**相对路径**时，`apply` 校验与训练必须在同一 cwd——本实验把
  数据目录声明为 `../02_dataset/data`，直接跑 `observe` 会静默回落到
  HuggingFace 加载并失败（实测两次）；
- `mlx_lm.lora` 训练日志走 stdout，但 `tee | grep` 管道会缓冲——落盘后
  再解析最可靠；
- 训练中不要并行跑推理（GPU 争抢会让 it/s 减半，时长估算全错）。

## 6. 文件结构

```
finetune/03_qlora_train/
├── README.md                        # 本文件
├── qlora_train.sh                   # 主演示脚本（apply|observe|clean|all）
├── demo_loss_curve.py               # 日志解析 → loss 曲线 PNG + 训练卡
├── configs/
│   └── qlora_train.yaml             # 训练超参（声明式）
├── images/
│   ├── qlora-loop.dataflow.json     # 图源（Typed JSON IR）
│   ├── qlora-loop.html              # 交互版数据流图
│   └── qlora-loop.svg               # 双主题矢量版（README 内嵌）
├── adapters/                        # checkpoint（实验 04/06 的输入）
│   ├── adapters.safetensors         # 最终权重
│   ├── 0000200/0400/0600_adapters.safetensors
│   └── adapter_config.json          # LoRA 配置（r/alpha/目标层）
├── tmp/train.log                    # 原始训练日志（loss 解析的输入）
└── （结果写往 results/qlora_train_card.md 与 results/loss_curve.png）
```

## 7. 深入要点

**Q1：为什么 train loss 能到 0.02 而 valid 卡在 3.98？**
90 条样本 600 步 ≈ 40 个 epoch，模型已经背下训练集（train loss→0）；验证集
是未见过的问法，3.98 是它"举一反三"的真实水平。差距大小 = 过拟合程度，
本例的解读是：措辞学到了，知识泛化有限——实验 04 用同主题新题验证。

**Q2：val loss 一直在降，为什么还说要小心过拟合？**
方向对（4.04→3.98）但绝对值高：若继续训练，valid 大概率回升形成 U 型。
100 步的验证分辨率只能看到"尚未回升"，更密的 eval 会更早给出拐点。

**Q3：学习率 1e-4 是怎么来的？**
LoRA 文献与 mlx 社区的常用起点（全参微调常用 1e-5 级，LoRA 参数少所以
lr 更大）。它是否最优由实验 05 的网格回答，不由本实验拍脑袋。

**Q4：为什么要 mask prompt？**
loss 只来自 assistant token。若 prompt 也计入，模型会分出一半容量学"复述
问题"，回答质量反而下降——指令微调的标配开关。

**Q5：Peak mem 8.2GB，64GB 机器能同时开多大 batch？**
粗算：权重 2.4GB + 优化器/激活随 batch 线性。batch 4 → 8.2GB，batch 16 约
25~30GB，仍宽裕。但 batch 大会减少有效更新次数，需要同步调 iters——
实验 05 的网格思维。

## 8. 总结

600 步真训完成：loss 曲线三段清晰、checkpoint 三份在手、挂机时长可估算。
但训练 loss 低不等于有用——下一实验回答终极问题：实验 04：
[微调评估](../04_eval/README.md)，领域题变强了吗？通用能力还在吗？
