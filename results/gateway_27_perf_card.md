# gateway 27 · 性能工程验收卡

- 时间：2026-11-03 01:31:18

- ✅ k6 失败率 0.0
- ✅ 附加延迟 p50 = 39.92ms（直连 14.4 → 经网关 54.35）

## 性能数据

```json
{
  "p50_gateway": 54.35,
  "p50_direct": 14.43,
  "delta": 39.92,
  "p90": 113.97,
  "p99": 178.38,
  "rate": 386.6,
  "note": "\u5168\u6a21\u5757\u53e0\u52a0\u540e\u57fa\u7ebf\uff08vs P05 \u8584\u4ee3\u7406 ~4ms\uff09\u2014\u2014\u589e\u91cf\u6765\u81ea limiter/canary/decorator/transform/guard \u7b49\u6a21\u5757"
}
```

## 结论

✅ 通过
