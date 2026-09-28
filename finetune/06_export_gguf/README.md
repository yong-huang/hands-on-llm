# 06 · 合并与导出 GGUF：从 LoRA adapter 到「我的模型.gguf」

> 实验 05 的整改 adapter 还只是 MLX 世界的内部产物。本篇把它合并回底座、反量化、转成 GGUF、再量化成 Q4_K_M——最终得到 `my-model-Q4_K_M.gguf`（2.3GB），并让 llama-server 加载它正确回答 Godot 题。

## Background

微调完成后，adapter（LoRA——低秩适配，一种只训练少量旁路权重、不动底座的微调方法——训练出的那组旁路权重）躺在训练目录里。要用它，只能按实验 04 的方式挂载运行：每次都带上 4bit 底座，整套东西仍是 MLX（Apple 官方的机器学习框架，Mac 上训练/推理模型的专用生态）生态的内部格式。

内部格式卡住两件事：一是分发——把模型交给别人或部署到服务器，需要一个独立、自包含的文件；二是跨生态——llama.cpp 这套广泛使用的推理工具读不了 MLX 权重，通用分发格式是 GGUF（llama.cpp 生态的单文件模型格式）。

直接转还有体积问题：合并时会把 4bit 底座反量化（量化——用更少的比特存储权重以缩小体积——的逆操作，即把压缩权重还原成完整浮点数）成 fp16（每参数 2 字节的浮点格式），文件约 7.5GB，不符合部署档位。因此完整链路是三步：fuse 合并、convert 换格式、quantize 压回 4bit 档。

## What

导出流水线由三步组成：`mlx_lm fuse` 把 LoRA 修正合并进底座权重（同时反量化到 fp16，即每参数 2 字节的浮点格式）；`convert_hf_to_gguf.py` 把权重转成 GGUF 发行格式；`llama-quantize` 把 F16 压成 Q4_K_M 量化档。

Q4_K_M 是 llama.cpp 量化档位的命名：Q4 表示每参数约 4 bit，K_M 为中等规格的分块量化方案（本例实测每参数约 4.64 bit）。

可以把这条流水线想象成书的出版：fuse 相当于把批注并进正式定稿，convert 相当于排成通用开本，quantize 相当于印口袋便携版。但和出版不同的是，quantize 是有损压缩——便携版的「字迹」会糊一点（困惑度——衡量模型预测能力的指标，数值越低越好——会略升），不像印刷那样无损。

| 步骤 | 工具 | 输入 → 输出 | 体积 |
|---|---|---|---|
| fuse 合并 | `mlx_lm fuse --dequantize` | 4bit 底座 + adapter → fp16 完整模型 | 约 7.5GB |
| convert 换格式 | `convert_hf_to_gguf.py` | fp16 模型 → F16 GGUF | 约 7.5GB |
| quantize 压缩 | `llama-quantize` | F16 GGUF → Q4_K_M GGUF | 约 2.3GB |

## When to Use

典型场景：

- 模型交付：训练闭环完成后，产出一个能独立分发、拷走即用的模型文件；
- 跨生态部署：目标运行时是 llama.cpp / Ollama 等 GGUF 系工具，而非 MLX；
- 体积控制：fp16 全量对部署太大，需要压回 4bit 档。

何时不用它：

- 还在实验迭代、要频繁换 adapter 对比 → 运行时挂载更灵活，fuse 等定型后再做；
- 只在 Mac 的 MLX 生态内部使用 → MLX 原生格式直接可用，不必绕行 GGUF。

| 产物形态 | 体积 | 灵活性 | 什么时候选它 |
|---|---|---|---|
| 底座 + 挂载 adapter | 2.1GB + 极小 | 随时换/卸 adapter | 实验与评估 |
| F16 GGUF | 7.5GB | 独立分发但太重 | 需要无损备份时 |
| Q4_K_M GGUF（本篇） | 2.3GB | 独立分发 + 部署档位 | 交付默认选它 |

## Quick Start

前置条件：实验 03 的 `adapters/`（实验 05 整改后的最终权重）与 4bit 底座就绪；磁盘需容纳约 8GB 中间产物；全流程约 10 分钟。

```bash
cd finetune/06_export_gguf
./export_gguf.sh           # 默认 all：fuse → GGUF → 量化 → 验证（约 10 分钟）
./export_gguf.sh observe   # 幂等重跑（重复执行，已完成步骤自动跳过、结果不变）
./export_gguf.sh clean     # 杀服务、删 fused 中间产物（保留最终 Q4_K_M）
```

导出产物链（真实数据）：

| 产物 | 大小 | 说明 |
|---|---|---|
| MLX 4bit 底座（对照） | 约 2.12 GB | fuse 的输入 |
| fuse 导出 GGUF（F16 级） | 7.49 GB | 反量化后的完整模型 |
| **再量化 Q4_K_M（最终产物）** | 2.33 GB | 每参数约 4.64 bit |

诚实预期：`*.gguf` 被 .gitignore 排除，不入库；F16 中间产物占 8GB，Q4 导出并验证后即可删（clean 会处理）。

## How It Works

### fuse：把 LoRA 修正「焊」进权重

fuse 读入 4bit 底座与 adapter，把底座反量化到 fp16，再把 LoRA 的修正量加进对应权重，输出一个自包含的完整模型。体积链自洽：fp16 ≈ 参数量 × 2 字节，Q4_K_M 回到 4bit 档——合并没有凭空增加知识，只是把 LoRA 的修正焊进了权重。

### llama.cpp 加载验证

用 llama-server（llama.cpp 自带的 HTTP 推理服务）加载最终 GGUF，问一道 Godot 题，得到的回答：

```
CharacterBody2D.move_and_slide() 是 2D 游戏移动的主力函数。它会按角色的
velocity（相对地面）滑动并躲避障碍（可选）。跳跃后在上升阶段会自动减速，
下落时会加速，这是 2D 重力移动的标配写法。
```

回答引用了训练集的核心事实（move_and_slide / velocity）——合并后的模型真的带上了领域知识。

### YAML 关键字段

`configs/export_gguf.yaml`：

```yaml
model: "~/models/mlx/Qwen3-4B-Instruct-2507-4bit"   # 底座 = 训练时的同一份
adapter_dir: "../03_qlora_train/adapters"            # 实验 05 整改后的最终权重
fused_dir: "export/fused"                            # fp16 中间产物（可删）
gguf_q4: "export/my-model-Q4_K_M.gguf"               # 最终交付物
quant_type: "Q4_K_M"
```

## Pitfalls & Q&A

真实踩过的坑（前两条是本篇的核心教学点）：

- **fuse 必须加 `--dequantize`**：不加会保留 4bit 的 scales/biases 张量（量化时的缩放与偏移参数），llama.cpp 转换器直接报 `Can not map tensor 'model.embed_tokens.biases'`（实测）；
- **MLX 自带的 `--export-gguf` 不支持 qwen3 架构**：报 "Model type qwen3 not supported"——qwen3 要走 llama.cpp 的 `convert_hf_to_gguf.py`（网络不通时从 jsdelivr 按 b5153 标签取脚本，脚本会自动下载到 tmp/）；
- 转换脚本依赖 torch + gguf + sentencepiece（脚本会自动通过清华源安装）；
- github 直连不通的网络实测 jsdelivr 可用；
- fused 中间产物（8GB）在 Q4 导出后即可删除，clean 会处理。

**Q1：fuse 和运行时挂载 adapter 怎么选？**
运行时挂载（实验 04 的评估方式）可以随时换 adapter、多个领域热切换；fuse 合并后是独立模型，分发与部署简单。**实验用挂载，交付用 fuse**。

**Q2：为什么合并后要再量化一次，质量会不会两次受损？**第一次「量化」（4bit QLoRA——在量化底座上做 LoRA 微调的训练方式——底座）在训练中已经把知识写进 LoRA；

fuse 是把 LoRA 修正加到反量化权重上（fp16），信息无损；第二次 Q4_K_M 量化是新的一次有损压缩——与推理系列实验 05 的量化性质相同，PPL（困惑度，模型对文本的预测误差指标）实测可接受。

**Q3：为什么 MLX 的 GGUF 导出不支持 qwen3？**
mlx_lm 的 GGUF 导出只为 llama/mistral 等少数架构写了映射。qwen3 等新架构在 llama.cpp 的转换脚本里支持——两条生态的工具链互补但不通用，这本身就是实验 12「格式即生态护城河」结论的又一证据。

**Q4：F16 GGUF 7.5GB 比 MLX bf16 分片 7.5GB 还大吗？**
基本相同（fp16 与 bf16 同为 2 字节/参数），格式不同而已。真正省体积的是 Q4_K_M 量化那一步。

**Q5：导出的 Q4_K_M 与推理系列实验 05 下载的官方 Q4_K_M 有什么区别？**
权重内容差了一份 LoRA 修正（Godot 领域知识），量化算法相同。用同一套 llama-server/评测口径可以直接对比两者——这就是「你的模型」的价值验证方式。
