# gateway 13 · 成本计价与预算验收卡

- 装置：prices.yaml（mock-model $2/$8 per M）+ 预算 $0.00036（20 请求的量）
- 时间：2026-10-31 01:17:47

- ✅ SQL 消费 $0.000360 = 20×$0.000018（x-cost 头累计 $0.003780）
- ✅ 429 budget_exceeded，mock 计数停增（20==20），x-budget-remaining=0.000000
- ✅ key_free（无预算）同刻 → 200（预算按 key 独立）
- ✅ qwen-mini（价目表外）→ 200 且 0 计价，unknown_models=['qwen-mini']

## 结论

✅ 断言 ①②③④ 全部通过

- 语义说明：日切用 RealClock——FakeClock 注入是 Clock 抽象的测试形态（单元级），
  实验里用「per key 独立账页」替代「等跨天」来证明日窗口隔离。
