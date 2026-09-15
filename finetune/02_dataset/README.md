# 02 · 领域数据集构造：120 条 Godot 问答的清洗、质检与切分

> 模型吃什么就长什么样。本实验人工撰写 120 条 Godot 游戏开发问答（GDScript、
> 节点、信号、物理、UI、着色器、导出……），过三道质检关卡后切成
> train 90 / valid 20 / test 10——这是微调的"教材"，质量大于数量。

## 1. 为什么需要它

- **领域数据是微调的唯一食粮**：通用模型不会自动变成 Godot 专家，要靠高质量的
  领域问答把措辞与事实"掰"过去；
- **脏数据是负资产**：重复样本造成过拟合热点，超长样本拖慢训练并截断，
  格式错误直接中断训练；
- **切分纪律**：验证集与训练集隔离，评估（实验 04）才有公信力。

## 2. 总览：核心机制一图看懂

![领域数据集流水线](images/dataset-pipeline.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/finetune/02_dataset/images/dataset-pipeline.html)
> （或本地打开 [`images/dataset-pipeline.html`](images/dataset-pipeline.html)）。

**怎么看这张图**：120 条人工撰写问答依次通过近似去重、长度过滤、格式校验
三道关卡，最后切成 90/20/10 三份——间隔采样避免相邻主题聚集在同一侧。

**心智模型一句话**：数据流水线的每一关都是在替模型挡掉一次学坏的机会。

## 3. 快速开始

```bash
cd finetune/02_dataset
./dataset.sh               # 默认 all：校验语料 → 清洗质检 → 切分
./dataset.sh apply         # 只校验原始语料条数（≥120）
./dataset.sh clean         # 删除生成的 data/（原始语料保留）
```

产物：`data/train.jsonl`（90）+ `valid.jsonl`（20）+ `test.jsonl`（10），
chat 三段式格式（system/user/assistant），实验 03 直接可用。

## 4. 核心概念

### 4.1 原始语料：120 条覆盖 14 个主题

`godot_raw_qa.py` 内置 120 条 (question, answer)，覆盖：GDScript 基础、节点
与场景、信号与通信、生命周期、CharacterBody2D 物理、UI/Control、动画与
Tween、资源与存档、输入处理、相机、TileMap、粒子、着色器、导航、状态机、
导出发布、工程协作与常见坑。每条答案要求**可独立成立、含可验证事实、必要处
带最小代码**。

### 4.2 质检报告（真实输出）

```
[1] 原始 120 条 → 去重 -0 → 短答案 -0 → 长答案 -0 → 有效 120 条
[2] 答案长度分布：最短 69 / 中位 119 / 最长 214 字符
[3] 格式校验：全部为 system/user/assistant 三段式，内容非空 ✓
[4] train.jsonl：90 条 / valid.jsonl：20 条 / test.jsonl：10 条
```

本轮 0 淘汰——因为语料撰写时就按规则写了。**验证方法**：往语料里塞一条
重复问题或 10 字短答案，再跑 `apply`，观察去重与过滤计数变化。

### 4.3 三道关卡各自拦什么

- **近似去重**：问题归一化（去空白+标点+小写）后判重——"变量怎么声明"与
  "变量 怎么 声明？"是同一条；重复样本会被高权重反复学习，放大过拟合；
- **长度过滤**：答案 <30 字没有训练价值，>600 字拖慢训练且易被截断；
- **格式校验**：chat 三段式（system 设定 Godot 助手身份、user 提问、
  assistant 回答），断言角色齐全且内容非空。

### 4.4 切分纪律：泛化题在流水线之外

valid 20 条按间隔采样（`records[::6]`）保证主题分散；test 10 条训练全程
不可见。**实验 04 的领域评估题是另行撰写的 10 条新题**——考泛化不考背诵，
训练集里的原题测出来的是记忆。

## 5. YAML 关键字段

`configs/dataset_rules.yaml`：

```yaml
rules:
  answer_min_chars: 30     # 太短没有教学信号
  answer_max_chars: 600    # 太长拖慢训练且易被 max-seq-length 截断
  dedupe_normalize: true   # 归一化判重：空白/标点/大小写不敏感
split:
  valid: 20                # 清单验收线：留出 20 条验证
  test: 10                 # 训练完全不可见的期末卷
```

**坑清单**：
- mlx_lm 的 `--data` 要的是**目录**（含三个 jsonl），不是单个文件；
- 数据不存在时它会静默回落到 HuggingFace 加载并失败——报错信息有误导性
  （实验 01 实测踩过）；
- Python 字符串里写含英文双引号的答案要转义，或统一用中文引号。

## 6. 文件结构

```
finetune/02_dataset/
├── README.md                        # 本文件
├── dataset.sh                       # 主演示脚本（apply|observe|clean|all）
├── godot_raw_qa.py                  # 原始语料：120 条人工撰写问答
├── demo_clean_split.py              # 清洗/质检/切分流水线
├── configs/
│   └── dataset_rules.yaml           # 质检规则与切分参数（声明式）
├── images/
│   ├── dataset-pipeline.dataflow.json  # 图源（Typed JSON IR）
│   ├── dataset-pipeline.html           # 交互版数据流图
│   └── dataset-pipeline.svg            # 双主题矢量版（README 内嵌）
└── data/                            # 产物：train/valid/test.jsonl
```

## 7. 深入要点

**Q1：120 条够微调吗？**
LoRA 微调的目标是"领域措辞与知识注入"，不是教模型新能力。90 条高质量样本
配合 r=8、低 epoch，足以让模型稳定输出 Godot 风格的回答。数据质量与主题
覆盖度远比条数重要——这就是本实验人工撰写而非抓取的原因。

**Q2：要不要用 LLM 批量生成数据？**
可以（self-instruct 路线），但生成数据会继承生成模型的错误与风格偏置，
必须人工抽检。本系列选择纯人工撰写：120 条的工作量可控，且每条都是
"你确认过的事实"。

**Q3：system prompt 为什么固定写进每条数据？**
训练与推理的 system 必须一致——模型学到的是"在 system 设定的身份下如何
回答"。实验 04 评估时也用同一句 system，避免分布漂移。

**Q4：为什么用间隔采样切分而不是随机？**
人工撰写时同类主题往往相邻（写完信号写生命周期），纯随机切分可能让验证集
全是信号题。间隔采样让三份切分主题分布一致，valid loss 才有代表性。

**Q5：test.jsonl 有什么用？**
valid 用于训练中选 checkpoint；test 是训练结束后的一次性期末考（实验 04
可选用）。纪律是：任何依据 test 分数做的调整，都会让 test 变成第二个
valid——调整只能依据 valid。

## 8. 总结

120 条人工撰写的 Godot 问答，经过去重、过滤、校验三道关卡，切成 90/20/10。
数据就绪，下一实验开始正式训练：实验 03：[QLoRA 训练](../03_qlora_train/README.md)。
