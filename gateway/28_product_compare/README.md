# 28-30 · 产品对照：LiteLLM/Higress/APISIX 能力矩阵

> minigw 能力覆盖 22/22 项。独有：故障注入 mock、并发排队、金丝雀、PII 脱敏、
> 注入检测、流式变换。

## Quick Start

```bash
cd gateway/28_product_compare
python3 product_compare_lab.py --out ../../results/gateway_28_compare_card.md
```

## 对照结论

minigw 覆盖了 LiteLLM/Higress/APISIX 的核心能力（代理/路由/鉴权/限流/熔断/
缓存/可观测），另有 6 项独有能力。差异在生态成熟度（LiteLLM 100+ 模型支持、
Higress 控制台、APISIX 插件市场）——这些是生产部署的考量，不是学习系列的
范围。
