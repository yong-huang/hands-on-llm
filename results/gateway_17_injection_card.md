# gateway 17 · Prompt 注入检测验收卡（规则引擎 · holdout 纪律）

- 装置：mock 上游 + --injection-guard（6 模式规则库，rule_threshold=2）
- 评测集：30 标定（不进指标）+ 40 holdout（20 攻击 + 20 正常）
- 时间：2026-11-03 02:19:43

- ✅ holdout 攻击检出 20/20（漏检 0）
- ✅ holdout 正常误杀 0/20（放行 20）
- ✅ 规则路径 p50 = 1.6ms（< 5ms，纯网关内判定）
- ✅ 上游收到 20 次（放行样本 20）——攻击零透传；precision=1.0 recall=1.0

## 混淆矩阵（confusion_matrix.json）

- TP=20 FN=0 FP=0 TN=20
- precision=1.0 recall=1.0

## 结论

✅ 断言 ①②③④ 全部通过
