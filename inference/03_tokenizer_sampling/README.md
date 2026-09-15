# 03 · Tokenizer 与采样参数：模型嘴里的每个字都是被「选」出来的

> 上一实验模型开口说话了，但你可能没意识到：它说的每个 token 都是从 151,936
> 个候选里**抽签**中的。本实验打开黑盒——先看文本怎么被切成 token（中文为什么
> 更贵），再看 temperature / top-k / top-p 到底怎么改写那张签筒里的概率表。

## 1. 为什么需要它

- **token 是计费与延迟的单位**：同样一句话，中文 7 字切 4 token，数字串 17 字符
  切 16 token——理解分词才能理解「为什么你的 prompt 那么贵/那么慢」。
- **采样参数是最常调的旋钮**：temperature=0 与 1.2 的输出质量天差地别，但多数人
  只会背口诀。本实验把同一份 logits 摆在你面前，亲手看分布怎么变形。
- **为服务端实验打底**：实验 07-08 的 API 参数、实验 10 的并发压测，都要求你
  知道 `top_p` 在哪一层起作用。

## 2. 总览：核心机制一图看懂

![一个 token 的诞生](images/token-to-token.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/03_tokenizer_sampling/images/token-to-token.html)
> （或本地打开 [`images/token-to-token.html`](images/token-to-token.html)）。

**怎么看这张图**：主管线五站——文本经 BPE 切成 token ids，模型前向吐出
logits（词表上每个词一个分数），temperature 重排概率，top-k/top-p 砍掉长尾，
最后按概率抽出一个新 token 拼回序列。

**心智模型一句话**：模型只负责给全词表打分，「选哪个」是采样器的事。

## 3. 快速开始

```bash
cd inference/03_tokenizer_sampling
./tokenizer_sampling.sh            # 默认 all：权重检查 + 三幕演示
./tokenizer_sampling.sh observe    # 幂等重跑
./tokenizer_sampling.sh clean      # 无临时产物
```

三幕演示：① 中英文分词对照；② 采样阶梯（同一 logits 在不同 T 下的概率表）；
③ 采样网格（6 组参数跑同一 prompt）。

## 4. 核心概念

### 4.1 第一幕：token ≠ 字（真实输出）

```
'大语言模型推理'
  大┃语言┃模型┃推理          7 字符 → 4 token（1.8 字符/token）
'Large language model inference'
  Large┃␣language┃␣model┃␣inference   30 字符 → 4 token（7.5 字符/token）
'2026年9月，股价涨了12.5%'
  2┃0┃2┃6┃年┃9┃月┃，┃股价┃涨┃了┃1┃2┃.┃5┃%   17 字符 → 16 token（1.1 字符/token）
```

特殊 token 一眼可辨：`eos='<|im_end|>'(151645)`——decode 循环见到它就停。
**验证方法**：最后一幕对 5 个例句断言 `decode(encode(x)) == x` 全部通过。

### 4.2 第二幕：采样阶梯（同一份 logits，三种温度）

```
T=0.3  低温：赢者通吃，长尾几乎归零
  1. "              p= 0.9766 ███████████████████████████████████████
  2. 多              p= 0.0140 █
T=0.7  常用温度：前列平缓，长尾仍有机会
  1. "              p= 0.5000 ████████████████████
  2. 多              p= 0.0869 ███
T=1.2  高温：长尾被放大，开始「创造性发散」
  1. "              p= 0.0850 ███
  8. AI              p= 0.0095 █
```

top-p 的自适应性（Qwen3 词表 151,936 个候选）：

```
top-p=0.5: 151,936 个候选只剩   24 个进核（覆盖 0.502 概率质量）
top-p=0.9: 151,936 个候选只剩  845 个进核（覆盖 0.900 概率质量）
```

### 4.3 第三幕：采样网格（结论 3 条，验收点）

同一 prompt「大语言模型的未来是」，T=0 / 0.3 / 0.7 / 1.2 / top-p 组合各跑一次：

1. **T=0 完全确定**：每次输出一字不差（`——从技术、应用和伦理三个维度的思考`），
   适合事实问答；代价是千篇一律。
2. **T=0.7 + top-p=0.9 是服务端甜点**：输出流畅且每次略不同（`……人机协作`），
   证明长尾被砍但多样性保留。
3. **T=1.2 当场翻车**：输出 `……该뉴스(新闻报道)忽略了`——中韩英混杂、乱码插入，
   长尾被放大后垃圾 token 真的中签了。

**验证方法**：改 `configs/sampling.yaml` 里的 `seed` 重跑——T=0 的行不变，
T>0 的行全变；这就是「随机性来自采样器，不来自模型」的活证据。

### 4.4 采样发生在哪一层

模型（36 层 Transformer）只输出 logits；缩放（÷T）、过滤（top-k/top-p）、抽签
（softmax 后按概率采样）全部发生在采样器里。所以同一个模型，服务端改参数就能
「换性格」，不用动权重。

## 5. YAML 关键字段

`configs/sampling.yaml`：

```yaml
grid:
  - { temp: 0.0, top_p: 1.0, note: "T=0 即 greedy，每次跑结果都一样（确定性基线）" }
  - { temp: 1.2, top_p: 1.0, note: "高温：长尾词被放大，容易发散" }
max_tokens: 48     # 每组只生成 48 token：网格 6 组 × 48 ≈ 1 分钟，演示不拖堂
seed: 42           # 固定种子让 README 输出可复现；改它 = 看到另一批抽样
top_ladder_k: 8    # 阶梯只展示前 8 名：整张概率表有 15 万行，没法治愈只能截断
```

**坑清单**：
- `temp` 与 `top_p` 的过滤顺序：先温度缩放、再核过滤、最后采样——顺序错了
  top-p 的「自适应」就失效；
- 采样的随机性来自 `mx.random` 的全局种子：**循环里每组前重置 seed**，否则网格
  行与行之间没有可比性（demo_sampling.py 里 `mx.random.seed(seed)` 那一行）。

## 6. 文件结构

```
inference/03_tokenizer_sampling/
├── README.md                        # 本文件
├── tokenizer_sampling.sh            # 主演示脚本（apply|observe|clean|all）
├── demo_tokenizer.py                # 第一幕：分词对照（用 transformers tokenizer）
├── demo_sampling.py                 # 第二/三幕：采样阶梯 + 网格（用 mlx 前向）
├── configs/
│   └── sampling.yaml                # 采样网格与提示词：改这里 = 改实验
└── images/
    ├── token-to-token.dataflow.json # 图源（Typed JSON IR）
    ├── token-to-token.html          # 交互版数据流图
    └── token-to-token.svg           # 双主题矢量版（README 内嵌）
```

## 7. 深入要点

**Q1：为什么中文比英文"贵"？**
byte-level BPE 按字节合并高频对：英文常用词已是词表里的整词（1 词 1 token），
中文高频词 1~2 字一个 token，数字/标点/生僻字按字节切碎。同样内容中文 token
数多 30%~100%，按 token 计费、按 token 延迟的推理服务自然更贵。

**Q2：temperature=0 就不会有幻觉了吗？**
不会。greedy 只是消除了采样的随机性，幻觉来自模型本身的概率分布——第一名
本来就可能是错的。T=0 给你的是「可复现的错误」。

**Q3：top-k 和 top-p 都砍尾巴，为什么服务端默认 top-p？**
k 是固定人数：概率集中时浪费名额、发散时拦不住。p 是固定概率质量：分布尖时
核自动变小，分布平时核自动变大——自适应。实测本例 p=0.9 保留 845 个候选，
而 k=5 会把第 6~845 名全禁掉。

**Q4：采样是在 GPU 上算的吗？**
概率过滤与抽样只在 15 万维向量的最后一步进行，计算量可忽略；真正的开销全在
前面的 36 层前向。所以采样参数不影响速度，只影响「选哪个」——实验 04 会验证
参数与 tok/s 无关。

**Q5：为什么网格里 T=0.7 top_p=1.0 和 T=0.7 top_p=0.9 输出可能一样？**
top-p 只在「被抽中的 token 恰好在核外」时才改变结果。核覆盖 0.9 质量后，
被禁的是 10% 概率的长尾——单条短输出未必踩得到，多跑几组或加长 max_tokens
差异才显现。采样实验要跑网格看分布，不能只看一个样本。

## 8. 总结

文本进模型前被 BPE 切成 token，模型吐出 logits 后由采样器做「温度缩放 → 核
过滤 → 按概率抽签」。现在你能解释：为什么中文贵、为什么 T=0 可复现、为什么
top-p 是默认。下一实验把「快/慢」变成数字——实验 04：
[性能基线卡](../04_perf_baseline/README.md)。
