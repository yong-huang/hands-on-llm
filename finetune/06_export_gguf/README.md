# 06 · 合并与导出 GGUF：从 LoRA adapter 到"我的模型.gguf"

> 实验 05 的整改 adapter 躺在目录里，还只是 MLX 世界的"内部产物"。本实验把它
> 合并回底座、反量化、转成 GGUF、再量化成 Q4_K_M——最终得到
> `my-model-Q4_K_M.gguf`（2.3GB），并让 llama-server 加载它正确回答 Godot 题。

## 1. 为什么需要它

- **adapter 不是终点**：挂载运行（实验 04 的评估方式）要求每次都带底座；
  合并后的模型才能独立分发；
- **跨生态必须换格式**：MLX 权重 llama.cpp 读不了，GGUF 是通用分发格式；
- **Q4_K_M 再量化**：合并产物是 fp16（7.5GB），量化后 2.3GB 才符合部署档位。

## 2. 总览：核心机制一图看懂

![导出流水线](images/export-pipeline.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/finetune/06_export_gguf/images/export-pipeline.html)
> （或本地打开 [`images/export-pipeline.html`](images/export-pipeline.html)）。

**怎么看这张图**：LoRA adapter + 4bit 底座经 `mlx_lm fuse`（合并 + 反量化）
得到 fp16 合并模型，转成 F16 GGUF 后由 llama-quantize 压成 Q4_K_M，最后
llama-server 加载验证。

**心智模型一句话**：fuse 出"完整模型"，convert 换"发行格式"，quantize 回
"部署档位"。

## 3. 快速开始

```bash
cd finetune/06_export_gguf
./export_gguf.sh           # 默认 all：fuse → GGUF → 量化 → 验证（约 10 分钟）
./export_gguf.sh observe   # 幂等重跑
./export_gguf.sh clean     # 杀服务、删 fused 中间产物（保留最终 Q4_K_M）
```

产物：`export/my-model-F16.gguf`（7.5GB）与 `export/my-model-Q4_K_M.gguf`
（2.3GB，*.gguf 被 .gitignore 排除，不入库）。

## 4. 核心概念

### 4.1 导出产物链（真实数据）

| 产物 | 大小 | 说明 |
|---|---|---|
| MLX 4bit 底座（对照） | 约 2.12 GB | fuse 的输入 |
| fuse 导出 GGUF（F16 级） | 7.49 GB | 反量化后的完整模型 |
| **再量化 Q4_K_M（最终产物）** | 2.33 GB | 每参数约 4.64 bit |

体积链自洽：fp16 ≈ 参数量 × 2 字节，Q4_K_M 回到 4bit 档——**合并没有凭空
增加知识，只是把 LoRA 的修正"焊"进了权重**。

### 4.2 llama.cpp 加载验证（验收）

```
CharacterBody2D.move_and_slide() 是 2D 游戏移动的主力函数。它会按角色的
velocity（相对地面）滑动并躲避障碍（可选）。跳跃后在上升阶段会自动减速，
下落时会加速，这是 2D 重力移动的标配写法。
```

微调模型用 llama-server 加载后，对 Godot 问题的回答引用了训练集的核心事实
（move_and_slide / velocity）——**合并后的模型真的带上了领域知识**。

### 4.3 两个必踩的坑（本实验的核心教学点）

1. **fuse 必须加 `--dequantize`**：不加会保留 4bit 的 scales/biases 张量，
   llama.cpp 转换器直接报 `Can not map tensor 'model.embed_tokens.biases'`
   （实测）；
2. **MLX 自带的 `--export-gguf` 不支持 qwen3 架构**：报 "Model type qwen3
   not supported"——qwen3 要走 llama.cpp 的 `convert_hf_to_gguf.py`（网络
   不通时从 jsdelivr 按 b5153 标签取脚本，脚本会自动下载到 tmp/）。

## 5. YAML 关键字段

`configs/export_gguf.yaml`：

```yaml
model: "~/models/mlx/Qwen3-4B-Instruct-2507-4bit"   # 底座 = 训练时的同一份
adapter_dir: "../03_qlora_train/adapters"            # 实验 05 整改后的最终权重
fused_dir: "export/fused"                            # fp16 中间产物（可删）
gguf_q4: "export/my-model-Q4_K_M.gguf"               # 最终交付物
quant_type: "Q4_K_M"
```

**坑清单**：
- 转换脚本依赖 **torch + gguf + sentencepiece**（脚本会自动通过清华源安装）；
- 转换脚本从 jsdelivr 按 b5153 标签获取——github 直连不通的网络实测可用；
- fused 中间产物（8GB）在 Q4 导出后即可删除，clean 会处理。

## 6. 文件结构

```
finetune/06_export_gguf/
├── README.md                        # 本文件
├── export_gguf.sh                   # 主演示脚本（apply|observe|clean|all）
├── demo_export_report.py            # 《导出产物报告》汇总
├── configs/
│   └── export_gguf.yaml             # 导出路径与量化档位（声明式）
├── images/
│   ├── export-pipeline.workflow.json  # 图源（Typed JSON IR）
│   ├── export-pipeline.html           # 交互版工作流图
│   └── export-pipeline.svg            # 双主题矢量版（README 内嵌）
├── export/
│   ├── my-model-F16.gguf           # 7.5GB（可删）
│   ├── my-model-Q4_K_M.gguf        # 2.3GB（最终交付物）
│   └── verify_output.txt           # 加载验证的回答
└── （结果写往 results/export_gguf_report.md）
```

## 7. 深入要点

**Q1：fuse 和运行时挂载 adapter 怎么选？**
运行时挂载（实验 04 的评估方式）可以随时换 adapter、多个领域热切换；fuse
合并后是独立模型，分发与部署简单。**实验用挂载，交付用 fuse**。

**Q2：为什么合并后要再量化一次，质量会不会两次受损？**
第一次"量化"（4bit QLoRA 底座）在训练中已经把知识写进 LoRA；fuse 是把
LoRA 修正加到反量化权重上（fp16），信息无损；第二次 Q4_K_M 量化是新的一次
有损压缩——与推理系列实验 05 的量化性质相同，PPL 实测可接受。

**Q3：为什么 MLX 的 GGUF 导出不支持 qwen3？**
mlx_lm 的 GGUF 导出只为 llama/mistral 等少数架构写了映射。qwen3 等新架构
在 llama.cpp 的转换脚本里支持——两条生态的工具链互补但不通用，这本身就是
实验 12"格式即生态护城河"结论的又一证据。

**Q4：F16 GGUF 7.5GB 比 MLX bf16 分片 7.5GB 还大吗？**
基本相同（fp16 与 bf16 同为 2 字节/参数），格式不同而已。真正省体积的是
Q4_K_M 量化那一步。

**Q5：导出的 Q4_K_M 与推理系列实验 05 下载的官方 Q4_K_M 有什么区别？**
权重内容差了一份 LoRA 修正（Godot 领域知识），量化算法相同。用同一套
llama-server/评测口径可以直接对比两者——这就是"你的模型"的价值验证方式。

## 8. 总结

LoRA adapter 完成了从"训练副产物"到"独立可分发模型"的蜕变。下一实验给它
穿上"出厂包装"：实验 07：[Ollama 打包发布](../07_ollama_package/README.md)，
一条 `ollama run` 命令即得领域助手。
