# gateway 12 · Token 计数与用量账本验收卡

- 装置：ledger-mock（usage 恒 1/2/3）+ ledger-ollama（qwen3:4b 真 usage）
  · --tokenizer-dir 本地 Qwen 分词器 · --max-ctx 1024
- 时间：2026-11-03 02:18:39

- ✅ 29 条样本偏差 ≤2%（最差 0.00%，模板开销校准为 10 token）
- ✅ ledger-mock 100 行、total 求和 300（预期 100 行 / 300，usage 1+2 恒定）
- ✅ /internal/ledger 汇总 rows=130 与 SQL 一致
- ✅ 400 context_length_exceeded，mock 计数停增（100==100）
- ✅ completion_tokens=50 ≤ 50

## 结论

✅ 断言 ①②③④ 全部通过
