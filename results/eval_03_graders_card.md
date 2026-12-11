# eval 03 · 判分器与「尺子的尺子」

- 判分单元测试：83 passed in 0.08s；判分规则见 graders.py（纯函数，无模型依赖）
- 真实输出判分：3 模型（q06-mlx-4bit、q17-mlx-4bit、q4b-mlx-4bit）× 10 题（C-Eval 5 + GSM8K 5），温度 0，共 30 条；CORRECT 18/30
- 抽检：30/30 逐条一致
- 生成时间 2026-12-08 15:54:25

## 一、断言账本

| 探针 | 观测值 | 判据 | 结果 |
|:---|:---|:---|:---:|
| 判分器单元测试 | 83 passed in 0.08s（变体/拒答/空输出/反例防误伤） | ≥ 60 用例全绿 | ✅ |
| 真实输出判分 | 30 条输出完成判分（明细见下表） | 30 条全部产生判定 | ✅ |
| 逐条抽检 | 30/30 逐条复核一致（修复串模型 bug 后的真实三模型：Qwen3-0.6B/1.7B/4B）。复核要点：①选择题全部抽到最后声明的字母（含加粗、选项带文字、答案复述写法）；②q17 在模糊题上出现重复退化（同段落循环粘贴）与「times older」语义误解（48≠24），判分器如实抽取其最后声明值；③q4b 极简作答（裸字母「B」单行）被弱模式正确命中；④q06 的占位符「答案是 X」案例复现，全文最后数字兜底取 240 正确；⑤无拒答、无漏抽。复核人：agent 逐条比对（协议：抽取成立且判定该如此才算一致） | 一致率 ≥ 28/30 | ✅ |

## 二、30 条真实输出判分明细

| 模型 | 题 | 抽取 | 判定 | 标准答案 | 耗时 s | 输出（截断） |
|:---|:---|:---|:---|:---|---:|:---|
| q06-mlx-4bit | ceval/accountant | 'A' | WRONG | 'B' | 3.4 | 张某在搬迁前占用耕地 220 平方米，搬迁后新建自用住宅占用耕地 260 平方米。由于张某是自用住宅，其占用的耕地可能不计入土地征用税的征收范围，因此不产生耕地 |
| q06-mlx-4bit | ceval/chinese_language_and_literature | 'D' | WRONG | 'C' | 0.2 | 正确选项是：**D. 舌尖后**。  因此，答案是：**D**。 |
| q06-mlx-4bit | ceval/education_science | 'D' | WRONG | 'B' | 0.4 | 正确选项是：**D. 陈鹤琴**    **解析**：   陈鹤琴（1908–1982）是著名的教育家，他提出“**完满教育**”的观念，强调教育应服务于人的全 |
| q06-mlx-4bit | ceval/plant_protection | 'B' | CORRECT | 'B' | 0.3 | 正确选项是：**B. 向化性**  **解析**：   花粉管在植物中向胚珠生长，这是**向化性**（向化性运动）的一种表现，即花粉管朝向胚珠移动，这是植物对胚 |
| q06-mlx-4bit | ceval/urban_and_rural_planner | 'A' | CORRECT | 'A' | 0.3 | 正确选项是：**A. 行政诉讼**  **解析**：   公民、法人和社会团体在合法权利受到侵害时，可以依法向**行政诉讼**机构提出申诉，以维护自己的合法权利 |
| q06-mlx-4bit | gsm8k | '240' | WRONG | '48' | 0.7 | 根据题意，每份薯片的总热量为 250 卡路，300 克的袋装薯片有 5 份。因此，每 300 克的薯片有：  $$ \frac{250}{300} \times |
| q06-mlx-4bit | gsm8k | '5' | WRONG | '15' | 1.2 | 设 Juan 和 Carlos 每 gallon 用 $3 的 lemons 和 $2 的 sugar，每 glass 以 $0.50 的价格卖出，每 gall |
| q06-mlx-4bit | gsm8k | '112' | CORRECT | '112' | 0.4 | Beatrice bought 6 packets with 8 pieces each and 4 packets with 16 pieces each.  |
| q06-mlx-4bit | gsm8k | '24' | CORRECT | '24' | 0.3 | Caroline is three times older than Ben. Ben is two times older than Chris. If Ch |
| q06-mlx-4bit | gsm8k | '7' | CORRECT | '7' | 0.4 | Let's solve this step by step:  Let $ x $ be the time it took Anna to complete t |
| q17-mlx-4bit | ceval/accountant | 'C' | WRONG | 'B' | 3.1 | 根据题目信息：  - 搬迁前占用耕地：220 平方米   - 搬迁后新建自用住宅占用耕地：260 平方米   - 耕地占用税税额：每平方米 20 元    张某 |
| q17-mlx-4bit | ceval/chinese_language_and_literature | 'A' | WRONG | 'C' | 2.8 | 这道题考查的是汉语拼音中“d、t、n、l”四个字的发音部位。  - **d**：发音部位是**舌尖前**（舌尖上翘，接触上齿龈）。 - **t**：发音部位是* |
| q17-mlx-4bit | ceval/education_science | 'B' | CORRECT | 'B' | 0.2 | B. 斯宾塞 |
| q17-mlx-4bit | ceval/plant_protection | 'D' | WRONG | 'B' | 0.8 | D. 向触性  解析：   高等植物的花粉管向胚珠生长的运动是**向触性**（D），这是植物在受到外界刺激（如触碰）时，向刺激方向生长的运动。    其他选项： |
| q17-mlx-4bit | ceval/urban_and_rural_planner | 'D' | WRONG | 'A' | 0.2 | D. 申诉  正确选项：D. 申诉 |
| q17-mlx-4bit | gsm8k | '240' | WRONG | '48' | 2.1 | 我们一步步来解答这个问题。  ---  ### 已知信息：  - 每份（servings）的热量 = 250 卡路里   - 1 份 = 300g 芯片（即 3 |
| q17-mlx-4bit | gsm8k | '15' | CORRECT | '15' | 2.1 | Let's break down the problem step by step.  ---  ### **Given:**  - **Cost per ga |
| q17-mlx-4bit | gsm8k | '112' | CORRECT | '112' | 0.4 | Beatrice bought:  - 6 packets × 8 colors each = 48 colors   - 4 packets × 16 col |
| q17-mlx-4bit | gsm8k | '48' | WRONG | '24' | 1.4 | Let's break down the problem step by step.  We are given:  - Chris is 4 years ol |
| q17-mlx-4bit | gsm8k | '7' | CORRECT | '7' | 1.1 | Let's break the problem down step by step.  We are told:  - Steve took **10 hour |
| q4b-mlx-4bit | ceval/accountant | 'B' | CORRECT | 'B' | 0.6 | B |
| q4b-mlx-4bit | ceval/chinese_language_and_literature | 'C' | CORRECT | 'C' | 0.2 | C |
| q4b-mlx-4bit | ceval/education_science | 'B' | CORRECT | 'B' | 0.2 | B |
| q4b-mlx-4bit | ceval/plant_protection | 'B' | CORRECT | 'B' | 0.2 | B |
| q4b-mlx-4bit | ceval/urban_and_rural_planner | 'A' | CORRECT | 'A' | 0.2 | A |
| q4b-mlx-4bit | gsm8k | '48' | CORRECT | '48' | 4.4 | We are given:  - Each serving of chips has **250 calories**. - A 300g bag has ** |
| q4b-mlx-4bit | gsm8k | '15' | CORRECT | '15' | 2.1 | We are given:  - Cost per gallon:   - Lemons: $3   - Sugar: $2     → Total cost  |
| q4b-mlx-4bit | gsm8k | '112' | CORRECT | '112' | 2.2 | We are given:  - Beatrice bought **10 packets** of crayons. - **6 packets** had  |
| q4b-mlx-4bit | gsm8k | '36' | WRONG | '24' | 5.6 | 我们来一步步分析题目：  题目说：  - Caroline 是 three times older than Ben。   - Ben 是 two times  |
| q4b-mlx-4bit | gsm8k | '7' | CORRECT | '7' | 1.0 | Steve took 10 hours to complete the puzzle.  Half of Steve's time is:   $ \frac{ |

## 三、怎么读这张卡
- CORRECT / WRONG 只说明「模型答得对不对」；NO_ANSWER / REFUSED 说明「判分器没抽出答案」——
  后者是要单独盯的指标：模型答了但判分器抽不出，是尺子的问题，不是模型的问题。
- 逐条抽检是对尺子本身的复核：每条核对「抽取是否成立、判定是否该如此」，一致率 ≥ 28/30 才放行。
