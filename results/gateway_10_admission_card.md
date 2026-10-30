# gateway 10 · 并发控制与优先级排队验收卡

- 装置：单 mock 部署 + --concurrency（queue/fail 两模式），x-priority 头切优先级
- 时间：2026-10-31 01:17:19

- ✅ 8 并发全 200，mock 峰值在途 2
- ✅ high 于 +759ms 完成，早于 6/8 个 low
- ✅ 4 并发 → 3 个 503（capacity 1 + fail 模式）
- ✅ low 排队 1197ms 后完成，反超 17 个晚到的 high（无饿死）

## 结论

✅ 断言 ①②③④ 全部通过
