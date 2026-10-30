# gateway 08 · 熔断与健康检查验收卡（三态机 · 快速失败 · 主动探活）

- 装置：cb-mock（窗口 20/阈值 0.5/open 5s）+ llama-hc（独立 llama-server :18095，探活周期 3s）
- 时间：2026-10-31 01:16:56

- ✅ 20 请求全 502 → state=open（错误率 1.0）；后续 3 请求全 503 circuit_open，mock 计数停增（True）
- ✅ circuit_open 耗时 1.0ms（未触上游）
- ✅ 并发 4 → 探测 1 次成功（1 个 200、3 个 503 circuit_open）、state=closed
- ✅ kill 后 ✓ 10s 内摘除，llama-hc → 503 no_healthy_upstream
- ✅ 重启后 1.5s 内恢复 healthy（探活周期 3s）

## 结论

✅ 断言 ①②③④ 全部通过
