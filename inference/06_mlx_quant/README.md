# 06 · MLX 量化与双格式对比：同一份权重的两条路

> Mac 上除了 GGUF（llama.cpp 生态的量化权重文件格式）还有另一条技术栈：MLX（Apple 官方推出、专为 Apple 芯片优化的机器学习框架）的 affine 量化。本篇不下载别人转好的——**从本地 bf16（bfloat16，16 位浮点精度，每参数 2 字节）亲手转出 4bit/8bit**，验证「自转版 ≈ 社区版」，再让 MLX 与 GGUF 在同档位上对齐比一轮体积、速度、内存。

## Background

需要 MLX 量化权重时，常规做法是去 mlx-community（社区权重镜像组织）下载现成的 4bit 版本。这把量化变成了黑盒：它转没转过你要的模型、参数怎么选的、质量与官方转换有无差别，全靠信任。

「双框架」还是 Mac 推理绕不开的现实：MLX 与 llama.cpp（跨平台的本地 LLM 推理引擎，GGUF 格式的主要使用者）各有生态，各自的量化产品长什么样、性能走势如何，没有同机同口径的数据就谈不上选型。

本篇的解法是亲手转：`mlx_lm convert` 一条命令完成 affine（仿射）量化——用一组缩放因子和零点把浮点权重线性映射到整数档位（详见文末 Q1）。

随后理解 bits 与 group-size 两个旋钮，再把自转版与社区版、MLX 与 GGUF 在同档位上对齐比较——实验 05 的三角因此有了对照组，结论直接喂给实验 08 的服务选型。

## What

MLX 量化把 bf16 权重按 affine 方式压到 4bit/8bit：每 group_size 个权重共享一组缩放参数，线性映射到整数档位。bits 决定体积与速度，group_size 决定精度与元数据的折中。

可以把两条量化路线想象成同一批原料的两条罐头产线：原料（bf16 权重）相同、装罐算法确定性一致，产品差异主要在包装规格（生态）而非内容（质量）。但和罐头不同的是，两条产线的「开罐速度」不同——反量化内核决定了 decode 速度差异。

| 路线 | 量化方式 | 产物 |
|---|---|---|
| MLX | affine，group 64 | 4bit / 8bit 目录 |
| GGUF | k-quants 混合精度 | Q4_K_M / Q8_0 单文件 |

k-quants 是 GGUF 侧的量化家族：把权重切成大小两级块（super-block 与子块）分层管理缩放，并对重要张量用更高比特（Q4_K_M 中的 K 即此意）。

## When to Use

典型场景：

- 社区没转过你要的模型/档位：一条命令自转，不再等别人；
- 双框架选型：同机同口径比较 MLX 与 GGUF 的体积、速度、内存；
- 验证信任：确认自转版与社区版等价，量化黑盒变白盒。

何时不用它：

- 社区版现成且与底座同版 → 直接下载省一次转换（约 2 分钟）；
- 非 Apple 平台 → MLX 不可用，走 GGUF 一条路即可。

| | MLX | GGUF + llama.cpp |
|---|---|---|
| 生态 | Apple 官方，Mac 专属 | 最广，跨平台 |
| 4bit decode（本机） | 107.0 tok/s | 91.1 t/s |
| 适用 | Mac 日常推理 | 服务化与分发 |

## Quick Start

前置条件：实验 02 的 bf16 权重（7.5GB）就绪；对比实验同机同时段跑，不要与其他 GPU 任务并行。

```bash
cd inference/06_mlx_quant
./mlx_quant.sh            # 默认 all：自转 4bit/8bit → 四关对比 → 对比卡
./mlx_quant.sh observe    # 权重已转好时直接对比（可重复重跑）
./mlx_quant.sh clean      # 删自转产物（bf16 可随时重转），社区版与 GGUF 保留
```

体积全家福：

```
bf16                                  7.5G
MLX-4bit社区                          2.1G
MLX-4bit自转                          2.1G
MLX-8bit自转                          4.0G
GGUF-Qwen3-4B-Instruct-2507-Q4_K_M    2.3G
GGUF-Qwen3-4B-Instruct-2507-Q8_0      4.0G
```

MLX 三份权重的速度与内存（真实输出）：

```
MLX-4bit(社区)   104.3 tok/s   峰值 2.17 GB
MLX-4bit(自转)   104.7 tok/s   峰值 2.17 GB
MLX-8bit(自转)    55.9 tok/s   峰值 4.04 GB
```

GGUF 对齐档位（用 llama-bench——llama.cpp 自带的基准工具——测 tg128，即逐 token 生成 128 个的平均速度）：

| 档位 | GGUF | MLX | 解读 |
|---|---|---|---|
| 4bit 级 | Q4_K_M 91.1 t/s | 4bit 107.0 tok/s | MLX 在本机 decode 快约 17% |
| 8bit 级 | Q8_0 57.6 t/s | 8bit 60.4 t/s | 8bit 段两家几乎打平 |

诚实预期：对比卡写入 `results/mlx_gguf_card.md`。两个运行时的绝对值不可直接互比（后端、调度、内核不同），要看相对趋势；llama-bench 跨轮次方差有 ±15%（实验 05 那轮 Q4_K_M 是 79.7，本轮 91.1）——单轮数字不可迷信。

## How It Works

### 第〇关：自转版 ≈ 社区版（确定性验证）

```
{'自转': '“', '社区': '“'}
首个 token 一致：是 ✓
```

同一 prompt、同种子下，自转 4bit 与 mlx-community 4bit 的 logits（词表上每个候选的原始分数）首选完全一致，峰值内存同为 2.17GB、速度 104.7 vs 104.3 tok/s——**affine group-64 是确定性算法**，社区转换没有魔法。

### 体积与速度的规律

体积规律自洽：每参数字节数 × 参数量 ≈ 体积——4bit≈0.5B/参数、8bit≈1B/参数，两个生态都严格遵守（GGUF 的 Q4_K_M 略大于纯 4bit，因为重要张量用了 6bit）。

速度规律：体积翻倍 → 速度近乎减半（104 → 55.9 tok/s）。decode 每步搬全部权重，**带宽就是速度**——实验 04 的结论在这里再次兑现。

### YAML 关键字段

`configs/quant_matrix.yaml`：

```yaml
conversions:
  - name: MLX-4bit(自转)
    out_dir: "~/models/mlx-converted/Qwen3-4B-Instruct-2507-4bit"
    q_bits: 4          # 每权重比特数：体积与速度的第一旋钮
    q_group_size: 64   # 每 64 个权重共享一对缩放因子：越小越准、元数据越多
    q_mode: affine     # 缩放+零点的经典仿射量化（mxfp4：另一种按硬件块对齐的 4bit 浮点格式，本文不展开）
community_4bit: "~/models/mlx/..."   # 对照物：验证自转没有跑偏
```

## Pitfalls & Q&A

真实踩过的坑：

- `mlx_lm convert` 的输出参数是 `--mlx-path` 不是 `-m`（后者是 generate 的）；
- `clean` 只删自转产物：社区版 4bit 是实验 02/03 的依赖，GGUF 是实验 05 的依赖，删错了全系列都要重下；
- 对比实验同机同时段跑：llama-bench 与 MLX bench 混着跑会互相抢 GPU（实验 04 的坑在这里同样适用）。

**Q1：affine 量化到底做了什么？**
每 group_size 个权重拟合一组 (scale, zero-point)，把浮点权重线性映射到 2^bits 个整数档位；反量化时 x ≈ scale × (q - zero)。group 越小拟合越细、质量越好，代价是缩放因子的元数据开销。

**Q2：为什么 MLX 4bit 比 GGUF Q4_K_M 快（本机）？**

两者量化格式不同（affine group-64 vs k-quant 混合块），反量化内核也不同；

MLX 的 Metal（Apple 的 GPU 编程接口）内核为统一内存专门优化，4bit 的解包路径更短。8bit 段差距消失，说明差距主要来自 4bit 解包效率而非带宽。

**Q3：自转与社区版有差别吗？**
无。首 token 一致、tok/s 差 0.4%、体积相同——量化是确定性函数。选社区版的唯一理由是省一次转换（约 2 分钟）。

**Q4：什么时候选 8bit？**
磁盘与内存宽裕、且对质量有执念时。本机数据：8bit 比 4bit 慢一半，困惑度差异（实验 05）却只有百分之几——4bit 的性价比在两个生态里都成立。

**Q5：GGUF 与 MLX 权重能互相转换吗？**
理论上都从 bf16 出发可以各转各的，但 GGUF↔MLX 直接互转没有官方工具——因为量化块结构不同（k-quants 的 super-block vs affine group）。这也解释了为什么两条生态的权重不通用：格式即生态的护城河。
