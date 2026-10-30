# gateway 07 · 超时/重试/回退验收卡

- 装置：mock-a（故障靶子 :18093）+ mock-b（恒健康 :18094），max_attempts=3
- 时间：2026-10-31 01:16:39

- ✅ 200，mock-a 收到 3 次、mock-b 0 次（x-fallback-from: 无）
- ✅ 200，两次上游请求间隔 2.02s ≥ 2.0（客户端总耗时 2.03s）
- ✅ 2 内容块 + error 收尾（upstream_truncated）+ [DONE]，重试 0 次（mock-a 1 次 / mock-b 0 次）
- ✅ 200，mock-a 3 次（3 次重试耗尽）→ mock-b 1 次，x-fallback-from=flaky-a

## 结论

✅ 断言 ①②③④ 全部通过
