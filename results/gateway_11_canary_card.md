# gateway 11 · ⛓️ 金丝雀发布与混沌演练验收卡

- 装置：canary-demo 双部署（v1 stable / v2 canary），POST /internal/canary 热切
- 时间：2026-10-31 01:17:25

- ✅ 1000 请求 canary 占比 10.0%（100/1000），漂移 key 数 0/200
- ✅ 客户端 target 集合 {'stable'}，v2 副本 100/100
- ✅ canary paused=True（canary error rate 9/30 >= 0.3 — traffic roll…），k6 客户端失败率 0.0%，v2 实收 130 次（canary 失败由回退链吸收，5xx 零泄漏）

## 结论

✅ 断言 ①②③ 全部通过
