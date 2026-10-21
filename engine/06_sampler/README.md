# 06 · 采样器全家桶：五个处理器一条链，每一次抽签都可复现

> 模型每步输出的是词表打分（logits），「选哪个 token」由采样器决定。本篇实现完整处理器链——repetition penalty → temperature → top-k → top-p → min-p → multinomial 抽签——并接进实验 05 的生成循环。八项断言全绿：已知分布的单测逐项验证行为，固定种子连跑 3 遍逐 token 复现，`top_p→0` 精确退化为贪心。

## Background

实验 05 的引擎只会一种生成方式：贪心（每步取打分最高的 token，即 argmax）。贪心的输出永远确定，但写作类场景里会显得呆板——同样的 prompt 永远同样的回答，且长文本容易陷入复读。

框架用户调 API 时改的 `temperature`、`top_p` 就是本篇的内容：在「取 argmax」之前对 logits 做一串变换，把「确定性选择」变成「带受控随机性的抽签」。

inference 线实验 03 已经**测过**这些参数的行为（改 temperature 输出怎么变）；本篇是**亲手实现**它们——测过行为再写实现，每一行都有预期对照。

实现的关键约束有二：一是顺序——五个处理器不是无序集合，温度缩放必须在裁剪之前，三项裁剪依次作用；二是可复现——同种子必须连出同序列，否则实验无法对照（推理服务也一样：客户端传 seed 就是为了可复现）。

## What

`minivll/sampler.py` 的两层结构。

**五个处理器函数**：每个只做一步变换，输入 logits 返回 logits，可单独单测。

| 处理器 | 做什么 | 关闭条件 |
|---|---|---|
| repetition penalty | 出现过的 token：正分 /p、负分 ×p（双向压制）| penalty=1 |
| temperature | logits 除以 t：t<1 更尖（保守），t>1 更平（发散）| t=1 |
| top-k | 只留打分最高的 k 个 | k=0 |
| top-p | 保留「累积概率刚凑够 p」的最小集合 | p≥1 |
| min-p | 只留 prob ≥ min_p×top1_prob 的 token | min_p=0 |

可以把 top-p 想象成「按人气发邀请函，发到凑够 p 份为止」——但和按人头数不同的是，名单必须包含人气第 1 名（哪怕他一人就超过 p）。

**Sampler 类**：按固定顺序跑链 + 持有 `torch.Generator`（种子随机流）做 multinomial 抽签；全部关闭时 `step()` 等价 argmax——贪心是采样链的退化形态，不是另一条代码路径。

![采样链数据流](images/sampler-chain.dataflow.svg)

> 🌐 **交互版**：本地打开 [`images/sampler-chain.dataflow.html`](images/sampler-chain.dataflow.html)。从左到右是 logits 进链的流水：三个裁剪器依次收缩候选集（琥珀色卡片写明每步的语义），末端 multinomial 抽签交回 token。

## When to Use

典型场景：

- **实验 07 起的服务端参数**：API 服务的 `temperature`/`top_p` 请求字段，后端就是这个 Sampler 的构造参数；
- **复现实验**：排查「模型输出为什么变了」时，固定 seed 重跑是最快的二分手段——本篇的复现断言就是它的质检；
- **对抗复读**：`repetition_penalty` 是长文本生成最常用的急救参数，双向压制（正分除、负分乘）是与 HF 实现对齐的标准做法。

何时不用：要求确定性输出的场景（分类、抽取、代码补全主干）直接贪心——`generate()` 不传 sampler 即是；需要「发散但可控」的创意写作才动采样参数。

| 策略 | 确定性 | 典型用途 |
|---|---|---|
| 贪心（默认） | 完全确定 | 分类/抽取/复现实验 |
| **采样链（本篇）** | 种子内确定 | 对话/写作（服务端默认 temperature≈0.6-0.7）|

## Quick Start

前置：实验 05 的环境与 Qwen3-0.6B 权重（transformers 仅由对照脚本与 QwenTokenizer 封装层懒加载使用，model/sampler 等计算模块不依赖；对照端到端复现时会加载真模型）。

```bash
cd engine/06_sampler
./sampler_lab.sh            # 默认 all：八项断言 + 报告落盘仓库根 results/
./sampler_lab.sh observe    # 重跑（约 3s）
./sampler_lab.sh clean      # 删除报告
```

在引擎里用采样生成（对照脚本之外）：

```bash
cd engine && PYTHONPATH=. python - <<'PY'
# 注：python 需为实验 01 的 llmlab venv（如 ~/venvs/llmlab/bin/python）
import os
import torch
from minivll.model import load_model, generate
from minivll.sampler import Sampler
from minivll.tokenizer import QwenTokenizer

mdir = os.path.expanduser("~/models/Qwen3-0.6B")
tok = QwenTokenizer(mdir)
model, _ = load_model(mdir)
s = Sampler(temperature=0.7, top_p=0.9, seed=42)
print(tok.decode(generate(model, tok, prompt="写一句关于春天的话",
                          max_new_tokens=40, sampler=s)))
PY
```

真实输出（apply 阶段，节选自仓库根的落盘报告 `results/engine_06_sampler_card.md`；报告的 `##` 小节标题在引文中改写为【】，防止与本文目录混淆，`……（中略）……` 为裁剪标记）：

```
# engine 06 · 采样器全家桶报告（处理器链 + 可复现采样）

- 设备 mps · 链顺序：penalty → temperature → top-k → top-p → min-p

- ✅ min-p 单测：min_p=0.3 → 保留 [3, 7, 11]（阈值 0.150），期望 [3, 7, 11]
- ✅ top-p 凑够即停：p=0.65 → 保留 [3, 7]（0.5+0.3=0.8 ≥ 0.65，第 3 名进不来）
- ✅ penalty 双向公式：正分 2.000 → 1.111（/1.8），负分 -0.511 → -0.920（×1.8）
- ✅ top-k=1 / top-p→0 退化贪心：argmax=3，top_k=1 → 3，top_p=1e-9 → 3
- ✅ 全关闭等价 argmax：Sampler() 无参数 step → 3

- ✅ 复现①a 合成分布 3 遍：seed=42 三连逐 token 一致（前 8: [3, 7, 7, 3, 3, 3, 3, 3]）
- ✅ 复现①b 端到端 3 遍：temp=0.7 top_p=0.9 seed=7 → 三连 13 token 逐位一致
  ……（中略：该行的 0.4s/遍 与生成文本，全文见报告）……
- ✅ 采样 ≠ 贪心：temp=0.7 序列与贪心不同（首个分歧位置 2）
【结论】

✅ 全部断言通过
- 复现口径：同设备 + 同种子 + 同参数。跨设备（MPS vs CPU）的多项式抽样
不保证同序列——那是不同随机流，不是不确定性。
```

验证方法：`observe` 重跑全部 ✅ 且复现序列逐字相同。诚实预期：

- 「3 遍一致」的口径是**每遍新建 Sampler**（同种子 + 全新随机流状态）。复用同一个实例连抽，随机流状态递进，序列本就该不同——这是语义，不是缺陷；
- 跨设备（MPS 与 CPU）的 multinomial 是不同随机流，序列不保证一致；
- `采样 ≠ 贪心` 断言依赖特定 seed（123）确实产生分歧；换 seed 理论上可能抽到与贪心相同的序列。

## How It Works

### 链的顺序为什么不能乱

温度是**缩放**（改变分布形状），三项裁剪是**选集合**——裁剪的阈值要么是绝对排名（top-k）、要么是概率比例（top-p/min-p），都必须在最终形状上算，所以缩放在前。

三项裁剪之间相互独立、依次收缩：top-k 砍长尾，top-p 砍「凑够累积概率之后的」，min-p 砍「与 top1 相比不成比例的」。

实验 02 语料里那句「penalty → temperature → top-k → top-p」的顺序口诀，在本篇变成了代码里的 `Sampler.process()` 固定管线。

### top-p 的「凑够即停」与 min-p 的「锚定 top1」

top-p 的实现是降序累积概率：第 i 个 token 被裁，当且仅当「它之前的名次累积概率已 ≥ p」——即它的加入对凑够 p 已无贡献。报告里的实例：分布 [0.5, 0.3, 0.15, 0.05]，p=0.65 → 前两名累积 0.8 已达标，第 3 名（0.15）被裁。

min-p 换锚点：阈值 = min_p × top1 概率，分布尖时自动收紧、平时放宽——这就是它 2024 年后成为各引擎默认项的原因。

### 可复现：随机流是状态，种子是初始值

`torch.Generator(manual_seed)` 是一条确定性的随机数流：同种子 + 全新实例 = 同序列；同实例连抽 = 流状态递进、序列不同。

本篇首跑就踩了后者的坑（复现①a 三遍复用同一实例，断言失败）——端到端那段「每遍新建 Sampler」才是正确语义，修正后两项复现断言都绿。服务端实现可复现时同理：每个带 seed 的请求都要新建随机流。

### penalty 为什么是双向的

只罚正分（压高分的已出现词）会让模型学「滑向负分词」——负分词恰恰是模型强烈不想要的。HF 的公式对出现过的 token 一视同仁：正分除以 penalty、负分乘以 penalty，两头同时压向中间。报告单测验证了双向：2.000→1.111（÷1.8）、-0.511→-0.920（×1.8）。

## Pitfalls & Q&A

真实踩过的坑：

- **复现①a 三遍复用同一 Sampler**：随机流状态递进导致三遍序列不同，断言首跑失败。修正为每遍新建实例——「可复现」的语义是同种子全新流，不是同一个流；
- **penalty 单测选中 logit=0.0 的 token**：0÷1.8=0，输出与输入相同，断言在公式不起作用的输入上空转通过（未检验到任何变换）。修正为专门构造正分 2.0 与负分 -0.511 两个样本各测一侧——断言要选能让公式「产生可见变化」的输入；
- **multinomial 的设备**：随机流 Generator 绑定设备，MPS 与 CPU 是两条流——复现断言须注明设备口径。

**Q1：temperature=0 是「更贪心」吗？** 不是可用的写法：除以 0 是除零。贪心有两条精确退化路径——`top_k=1` 或 `top_p→0`（报告断言③）；有些实现把 temperature=0 特判成 argmax（OpenAI API 语义），本引擎保持数学纯净：要贪心就不传 sampler。

**Q2：top-p 和 min-p 都在「裁尾部」，留一个够吗？** 行为不同：top-p 的候选集大小随分布形状自适应但锚点是累积和，极尖分布下可能只留 1 个、极平分布下留一大片；min-p 锚定 top1 的相对比例，尖分布收紧得更平滑。

生产引擎常两者同开（如 top_p=0.95 + min_p=0.02），本篇链式架构天然支持任意组合。

**Q3：采样会让实验 05 的「逐位一致」失效吗？** 不会——那是前向（logits）的性质，本篇改的是「从 logits 到 token」的选择层。`generate()` 不传 sampler 时走 argmax，行为与实验 05 完全一致；传 sampler 后 logits 本身没变，变的只是抽签规则。

两层正交，这也是处理器链不塞进 model.py 的原因。

**Q4：为什么 multinomial 而不是「取概率平方根」之类的非标准变换？** multinomial 是从离散分布抽样的无偏标准方法：每个候选被抽中的频率随样本数收敛到其概率。任何手工变换都会引入偏差，且无法复现「同种子同序列」的统计性质——可复现性建立在标准原语上。
