# gateway 03 · 模型注册表验收卡（聚合 / 准入 / 虚拟模型路由）

- 网关：http://127.0.0.1:8000（minigw 0.3.0，--registry configs/models.yaml）
- 时间：2026-10-31 01:16:19
- 注册表：qwen-4b（3 部署）· qwen-mini（0.6B 小杯 :8083）· 三个原始别名单部署保留

- ✅ 5 个模型名全部可见（['qwen-4b', 'qwen-mini', 'qwen3-4b-gguf', 'qwen3-4b-mlx', 'qwen3:4b']）
- ✅ status=404 code=model_not_found
- ✅ 路由日志 20/20 → qwen3-0.6b-mlx（实际 {'qwen3-0.6b-mlx': 20}）
- ✅ 30/30 成功，部署散布 {'qwen3-4b-mlx': 10, 'qwen3:4b': 10, 'qwen3-4b-gguf': 10}（随机钩子占位，策略归项目 06）
- ✅ 重复 model_name 的坏配置启动即拒（报 duplicate model_name）

## 结论

✅ 断言 ①②③ 全部通过（含附加 ④）

- 语义说明：未知模型的网关侧拒绝用 404 + model_not_found（与 OpenAI 语义及实验 02
  经上游 404 归一化的形状一致；清单原稿写 400，实现时按一致性修正并在此记录）。
