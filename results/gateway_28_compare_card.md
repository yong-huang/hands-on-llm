# gateway 28-30 · 产品对照与能力矩阵

| 能力 | minigw | LiteLLM | Higress | APISIX |
|---|---|---|---|---|
| OpenAI 兼容 | ✅ 01 | ✅ 原生 | ✅ 原生 | ✅ ai-proxy |
| 多供应商 | ✅ 02 | ✅ 原生 | ✅ ai-proxy | ✅ ai-proxy-multi |
| 模型注册表 | ✅ 03 | ✅ model_list | ✅ 控制台 | ✅ Admin API |
| 虚拟 Key | ✅ 04 | ✅ virtual key | ✅ consumer | ✅ key-auth |
| 故障注入 mock | ✅ 05 | ❌ | ❌ | ❌ |
| 负载均衡 | ✅ 06 | ✅ router | ✅ 负载均衡 | ✅ upstream |
| 重试回退 | ✅ 07 | ✅ num_retries | ✅ 重试 | ✅ proxy-retry |
| 熔断 | ✅ 08 | ✅ fallback | ✅ 熔断 | ✅ api-breaker |
| 限流 RPM/TPM | ✅ 09 | ✅ max_budget | ✅ limit-* | ✅ limit-* |
| 并发排队 | ✅ 10 | ❌ | ❌ | ❌ |
| 金丝雀 | ✅ 11 | ❌ | ✅ 灰度 | ✅ canary |
| Token 账本 | ✅ 12 | ✅ budget | ✅ 监控 | ✅ 监控 |
| 成本计价 | ✅ 13 | ✅ budget | ❌ | ❌ |
| 精确缓存 | ✅ 14 | ✅ cache | ✅ ai-cache | ✅ proxy-cache |
| 语义缓存 | ✅ 15 | ✅ semantic | ❌ | ❌ |
| PII 脱敏 | ✅ 16 | ❌ | ✅ 数据脱敏 | ✅ 数据脱敏 |
| 注入检测 | ✅ 17 | ❌ | ✅ WAF | ✅ WAF |
| 提示词模板 | ✅ 18 | ✅ config | ✅ ai-prompt | ✅ ai-prompt |
| 流式变换 | ✅ 19 | ❌ | ❌ | ❌ |
| 可观测 | ✅ 20-22 | ✅ logs | ✅ 监控 | ✅ Prometheus |
| Admin API | ✅ 23 | ✅ proxy UI | ✅ 控制台 | ✅ Admin API |
| 多实例 | ✅ 24 | ✅ 多 worker | ✅ 多实例 | ✅ 多实例 |

## 结论

minigw 能力覆盖 22/22。
核心差异：minigw 独有故障注入 mock/并发排队/流式变换/语义缓存/注入检测；LiteLLM 独有成本预算（已有 13）/semantic cache（已有 15）。

✅ 通过
