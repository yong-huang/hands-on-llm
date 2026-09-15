# 01 · LoRA 数学直觉 + smoke run：手算对账 + 100 步真训

> 微调的地基不是跑命令，而是**算得清账**：LoRA 到底引入了多少参数？本实验先
> 用 r×(in+out) 手算 Qwen3-4B 全层 LoRA 的参数量，再跑 100 步 smoke run，让
> 脚本实测与纸面数字**零误差对账**——之后每一次训练你都知道自己在训什么。

## 1. 为什么需要它

- **QLoRA = 4bit 冻结底座 + LoRA 旁路**：为什么 64GB 的 Mac 能训 4B 模型？
  因为可训练的只有旁路的 1650 万参数（约 0.41%）；
- **手算过关才叫理解**：r、alpha、层数怎么进公式，本实验逐层展开；
- **smoke run 是挂机前的保险**：先证明管线畅通、loss 会降，再谈正式训练。

## 2. 总览：核心机制一图看懂

![LoRA 低秩旁路](images/lora-bypass.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/finetune/01_lora_smoke/images/lora-bypass.html)
> （或本地打开 [`images/lora-bypass.html`](images/lora-bypass.html)）。

**怎么看这张图**：输入 x 走两条路——左边是冻结的 4bit 主干 W（40 亿参数不动），
右边是可训练的低秩旁路 A（r×in 降维）→ B（out×r 升维）；最终输出 = W·x + B·A(x)。
领域知识全部写进右边的 B·A(x)。

**心智模型一句话**：LoRA 把"重训一个模型"降维成"训两片小矩阵"。

## 3. 快速开始

```bash
cd finetune/01_lora_smoke
./lora_smoke.sh            # 默认 all：玩具数据 → 100 步训练 → 参数对账 → 断言
./lora_smoke.sh observe    # 幂等重跑（约 2 分钟）
./lora_smoke.sh clean      # 删玩具产物（adapters/tmp）
```

前置：底座复用推理系列 `inference/02_first_model` 下载的 Qwen3-4B 4bit 权重。

## 4. 核心概念

### 4.1 手算 vs 实测：零误差对账

每个被适配的线性层 W(out×in) 挂两条低秩矩阵，参数量 = r × (in + out)。
Qwen3-4B 每层 7 个线性层（r=8）：

```
q_proj    r×(2560+4096) = 53,248
k_proj    r×(2560+1024) = 28,672
v_proj    r×(2560+1024) = 28,672
o_proj    r×(4096+2560) = 53,248
gate_proj r×(2560+9728) = 98,304
up_proj   r×(2560+9728) = 98,304
down_proj r×(9728+2560) = 98,304
每层小计 458,752 × 36 层 = 16,515,072 参数
实测（adapters.safetensors）  = 16,515,072 → 误差 0.00% ✓
```

占全模型 0.41%——这就是"只训 0.x% 参数"的直观含义。**验证方法**：改 YAML
里的 r 再跑，手算与实测应继续同步（r=16 时翻倍到 33,030,144）。

### 4.2 smoke run：100 步真训（真实输出）

```
Iter 0:   Train loss 3.059
Iter 100: Train loss 0.314, Val loss 3.122, It/sec 1.981, Peak mem 4.899 GB
验收通过 ✓：loss 有下降，管线畅通
```

40 条玩具对答、100 步、峰值内存 4.9GB——loss 从 3.06 降到 0.31 说明
「数据加载 → 前向 → loss → 反向 → checkpoint」全链路畅通。**它不证明微调
有用**（玩具数据没有领域知识），只证明可以开始正式训练。

### 4.3 QLoRA 里的"Q"在哪

`--model` 直接指向 4bit 量化的 MLX 模型目录：LoRA 旁路挂在量化底座上，
主干以 4bit 精度参与前向与反向（梯度只流进 A/B）。显存账本：4bit 底座
约 2.4GB + LoRA 优化器状态 + 激活 = smoke run 峰值 4.9GB。

## 5. YAML 关键字段

`configs/lora_smoke.yaml`：

```yaml
lora:
  r: 8              # 旁路维度：容量旋钮，实验 05 会做 r 网格
  alpha: 16         # 缩放 = alpha/r = 2：修正强度的系数
  num_layers: -1    # -1 = 全部 36 层；手算口径与此一致
train:
  iters: 100        # smoke 只求管线畅通，不求收敛
  learning_rate: 1.0e-4   # LoRA 常用起点
  mask_prompt: true # loss 只算回答 token：不让模型背题
```

**坑清单**：
- 玩具数据是 `apply` 生成的，只跑 `observe` 会因数据不存在而回落到 HF
  加载（实测踩过：`ModuleNotFoundError: datasets`）；
- 数据集目录必须含 `train/valid/test.jsonl` 三件套，缺一不可；
- 底座必须用推理系列下载的 **4bit MLX 目录**，HF 原始权重不是 QLoRA。

## 6. 文件结构

```
finetune/01_lora_smoke/
├── README.md                        # 本文件
├── lora_smoke.sh                    # 主演示脚本（apply|observe|clean|all）
├── demo_toy_data.py                 # 40 条通用对答 → train/valid/test.jsonl
├── demo_param_check.py              # 参数量手算 vs safetensors 实测对账
├── configs/
│   └── lora_smoke.yaml              # LoRA 与训练参数（声明式）
├── images/
│   ├── lora-bypass.architecture.json  # 图源（Typed JSON IR）
│   ├── lora-bypass.html               # 交互版架构图
│   └── lora-bypass.svg                # 双主题矢量版（README 内嵌）
└── adapters/ tmp/                   # 训练产物（clean 会删）
```

## 7. 深入要点

**Q1：为什么微调不动全参？**
全参微调 4B 需要为每个参数保存 Adam 一阶/二阶动量（约 8 倍参数量的内存），
还要反向梯度——统一内存直接爆。LoRA 把可训参数砍到 0.41%，优化器状态随之
消失于账本，这是 Mac 能训的根本原因。

**Q2：r 越大越好吗？**
r 越大旁路表达力越强，但参数量线性增长（r=16 时 33M）、过拟合风险也越高。
领域偏移通常低秩即可表达，r=8~16 是性价比区间——实验 05 用网格验证。

**Q3：alpha 是什么？**
LoRA 输出 B·A(x) 会乘 alpha/r 后加回主干。alpha=2r（本例 16/8）意味着修正
幅度是"裸和"的 2 倍；调 alpha 与调 lr 效果部分重叠，实验 05 只动其中一个。

**Q4：为什么 loss 只算回答 token（mask-prompt）？**
如果 prompt 也算 loss，模型会把精力花在"背诵用户的问题"上，而不是学会
回答。mask 掉 prompt 让梯度只来自 assistant 部分——这是指令微调的标配。

**Q5：为什么用 4bit 底座而不是 bf16？**
这就是 QLoRA 的 Q：底座量化省下的内存远大于 LoRA 训练的额外开销，而 LoRA
的更新以高精度保存在旁路里。代价是量化底座的前向有轻微噪声，实测可接受。

## 8. 总结

参数量手算与实测零误差对账，100 步 smoke 证明管线畅通——微调的地基打好
了。下一步是给它真正的食粮：实验 02：[领域数据集构造](../02_dataset/README.md)，
120 条 Godot 问答从撰写到质检到切分。
