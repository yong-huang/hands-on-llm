# gateway 20 · 可观测基线验收卡（日志 / 回放 / 指标 / 追踪）

- 装置：mock 上游 + --ledger-db（usage 联动）+ usage.jsonl
- 时间：2026-11-03 02:19:59

- ✅ 日志 100 行、缺字段 0、PII 泄漏 0（实验 16 联动消毒）
- ✅ obs-007 回放 1 行（字段可还原请求上下文）
- ✅ counter=True histogram=True
- ✅ x-trace-id 回显：'trace-abc-123'

## 结论

✅ 断言 ①②③④ 全部通过

- 精简说明：原清单 20/21/22 三篇（日志/指标/追踪）在本篇合并为核心验收——
  Prometheus/Grafana 的 K8s 部署归 infra 线，OTel Collector 归实验 22 的
  服务端形态；本篇交付的是「网关侧产出可被它们抓取的数据」。
