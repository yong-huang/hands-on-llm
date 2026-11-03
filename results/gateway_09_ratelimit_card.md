# gateway 09 · 限流验收卡（RPM/TPM 双维令牌桶 · per key）

- 装置：注册表网关 + --rate-limit；配额在 keys.db（CLI --rpm/--tpm 可设）
- 时间：2026-11-03 02:17:45

- ✅ 前 10 个 全 200；第 11 个 → 429 rate_limit_exceeded Retry-After=6s
- ✅ 等 7s 回填 → 200（桶恢复）
- ✅ 429 rate_limit_exceeded，mock 计数停增（上游零调用）
- ✅ key-b 打满 → 429；admin（不限流）同刻 200
- ✅ 10 把 key × 恰好 10 请求 → 全 200（off-by-one 零漂移）

## 结论

✅ 断言 ①②③④ 全部通过
