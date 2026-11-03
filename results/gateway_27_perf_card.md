# gateway 27 · 性能工程验收卡

- 时间：2026-11-03 02:20:24

- ✅ k6 失败率 0.0
- ✅ 附加延迟 p50 = 41.01ms（直连 16.6 → 经网关 57.64）

## 性能数据

```json
{
  "p50_gateway": 57.64,
  "p50_direct": 16.63,
  "delta": 41.01,
  "p90": 153.81,
  "p99": 234.02,
  "rate": 336.1,
  "note": "\u5168\u6a21\u5757\u53e0\u52a0\u540e\u57fa\u7ebf\uff08vs P05 \u8584\u4ee3\u7406 ~4ms\uff09\u2014\u2014\u589e\u91cf\u6765\u81ea limiter/canary/decorator/transform/guard \u7b49\u6a21\u5757"
}
```

## 结论

✅ 通过
