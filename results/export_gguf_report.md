# 导出产物报告（生成于 2026-09-15 23:40:12）

- 路径：LoRA adapter + 4bit 底座 --fuse--> fp16 合并模型 --export-gguf--> F16 GGUF --llama-quantize--> Q4_K_M
- Q4_K_M 每参数约 4.97 bit，符合 k-quants 中块预期（~4.5~5 bit 有效）

| 产物 | 大小 | 说明 |
|---|---|---|
| MLX 4bit 底座（对照） | 约 2.12 GB | `~/models/mlx/Qwen3-4B-Instruct-2507-4bit` |
| 再量化 Q4_K_M（最终产物） | 2.33 GB | `export/my-model-Q4_K_M.gguf` |

## llama.cpp 加载验证

（由脚本捕获的对话输出见下方代码块；能正常回答 Godot 问题即验收通过）

```
CharacterBody2D.move_and_slide() 是 2D 游戏移动的主力函数。它会按角色的 velocity（相对地面）滑动并躲避障碍（可选）。跳跃后在上升阶段会自动减速，下落时会加速，这是 2D 重力移动的标配写法。
```