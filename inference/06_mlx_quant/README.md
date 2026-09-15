# 06 · MLX 量化与双格式对比：同一份权重的两条路

> 实验 05 把权重压成了 GGUF 三档，但 Mac 上还有另一条技术栈：MLX 的 affine 量化。
> 本实验不下载别人转好的——**从本地 bf16 亲手转出 4bit/8bit**，验证「自转版 ≈
> 社区版」，再让 MLX 与 GGUF 在同档位上对齐比一轮体积、速度、内存。

## 1. 为什么需要它

- **量化不该是黑盒下载**：`mlx_lm convert` 一条命令完成 affine 量化，理解
  bits/group-size 两个旋钮，你就不再依赖 mlx-community 有没有转过你要的模型。
- **「双框架」是 Mac 推理的现实**：MLX 与 llama.cpp 各有生态，知道各自的量化
  产品长什么样、性能走势如何，才谈得上选型。
- **实验 05 的三角需要对照组**：GGUF Q4_K_M vs MLX 4bit，同参数量同机对比，
  结论直接喂给实验 08 的服务选型。

## 2. 总览：核心机制一图看懂

![双格式对比](images/dual-format.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/06_mlx_quant/images/dual-format.html)
> （或本地打开 [`images/dual-format.html`](images/dual-format.html)）。

**怎么看这张图**：左边一份 bf16 原料（7.5GB），右边两条路线各自量化——上带
MLX（affine，group 64）出 4bit/8bit，下带 GGUF（k-quants 混合精度）出
Q4_K_M/Q8_0；两条路在同体积档位上互为参照。

**心智模型一句话**：量化算法是确定性的，路线差异在生态不在质量。

## 3. 快速开始

```bash
cd inference/06_mlx_quant
./mlx_quant.sh            # 默认 all：自转 4bit/8bit → 四关对比 → 对比卡
./mlx_quant.sh observe    # 权重已转好时直接对比（幂等）
./mlx_quant.sh clean      # 删自转产物（bf16 可随时重转），社区版与 GGUF 保留
```

## 4. 核心概念

### 4.1 第〇关：自转版 ≈ 社区版（确定性验证）

```
{'自转': '“', '社区': '“'}
首个 token 一致：是 ✓
```

同一 prompt、同种子下，自转 4bit 与 mlx-community 4bit 的 logits 首选完全一致，
峰值内存同为 2.17GB、速度 104.7 vs 104.3 tok/s——**affine group-64 是确定性
算法**，社区转换没有魔法。

### 4.2 第一关：体积全家福

```
bf16                                  7.5G
MLX-4bit社区                          2.1G
MLX-4bit自转                          2.1G
MLX-8bit自转                          4.0G
GGUF-Qwen3-4B-Instruct-2507-Q4_K_M    2.3G
GGUF-Qwen3-4B-Instruct-2507-Q8_0      4.0G
```

规律自洽：每参数字节数 × 参数量 ≈ 体积——4bit≈0.5B/参数、8bit≈1B/参数，
两个生态都严格遵守（GGUF 的 Q4_K_M 略大于纯 4bit，因为重要张量用了 6bit）。

### 4.3 第二关：MLX 三份权重的速度与内存（真实输出）

```
MLX-4bit(社区)   104.3 tok/s   峰值 2.17 GB
MLX-4bit(自转)   104.7 tok/s   峰值 2.17 GB
MLX-8bit(自转)    55.9 tok/s   峰值 4.04 GB
```

体积翻倍 → 速度近乎减半：decode 每步搬全部权重，**带宽就是速度**（实验 04 的
结论在这里再次兑现）。

### 4.4 第三关：GGUF 对齐档位（llama-bench tg128，同机实测）

| 档位 | GGUF | MLX | 解读 |
|---|---|---|---|
| 4bit 级 | Q4_K_M 91.1 t/s | 4bit 107.0 tok/s | MLX 在本机 decode 快约 17% |
| 8bit 级 | Q8_0 57.6 t/s | 8bit 60.4 tok/s | 8bit 段两家几乎打平 |

**对比卡已写入 `results/mlx_gguf_card.md`**。注意口径：两个运行时的绝对值
不可直接互比（后端、调度、内核不同），要看的是**相对趋势**——4bit→8bit 都是
「体积翻倍、速度近半」，而 MLX 的 4bit 档在本机占优。另一个诚实的数据点：
llama-bench 跨轮次的运行间方差有 ±15%（实验 05 那轮 Q4_K_M 是 79.7，本轮
91.1），单轮数字不可迷信——这也是基线思维反复强调「同口径、多轮次」的原因。

## 5. YAML 关键字段

`configs/quant_matrix.yaml`：

```yaml
conversions:
  - name: MLX-4bit(自转)
    out_dir: "~/models/mlx-converted/Qwen3-4B-Instruct-2507-4bit"
    q_bits: 4          # 每权重比特数：体积与速度的第一旋钮
    q_group_size: 64   # 每 64 个权重共享一对缩放因子：越小越准、元数据越多
    q_mode: affine     # 缩放+零点的经典仿射量化（mxfp4 是另一种路线）
community_4bit: "~/models/mlx/..."   # 对照物：验证自转没有跑偏
```

**坑清单**：
- `mlx_lm convert` 的输出参数是 `--mlx-path` 不是 `-m`（后者是 generate 的）；
- `clean` 只删自转产物：社区版 4bit 是实验 02/03 的依赖，GGUF 是实验 05 的依赖，
  删错了全系列都要重下；
- 对比实验同机同时段跑：llama-bench 与 MLX bench 混着跑会互相抢 GPU（实验 04
  的坑在这里同样适用）。

## 6. 文件结构

```
inference/06_mlx_quant/
├── README.md                        # 本文件
├── mlx_quant.sh                     # 主演示脚本（apply|observe|clean|all）
├── demo_mini_bench.py               # 轻量基准：tok/s + 峰值内存（口径同实验 04）
├── demo_summary.py                  # 汇总《MLX vs GGUF 双格式对比卡》
├── configs/
│   └── quant_matrix.yaml            # 转换与对比矩阵（声明式）
├── images/
│   ├── dual-format.architecture.json  # 图源（Typed JSON IR）
│   ├── dual-format.html               # 交互版架构图
│   └── dual-format.svg                # 双主题矢量版（README 内嵌）
└── （结果写往仓库根 results/mlx_gguf_card.md）
```

## 7. 深入要点

**Q1：affine 量化到底做了什么？**
每 group_size 个权重拟合一组 (scale, zero-point)，把浮点权重线性映射到
2^bits 个整数档位；反量化时 x ≈ scale × (q - zero)。group 越小拟合越细、
质量越好，代价是缩放因子的元数据开销。

**Q2：为什么 MLX 4bit 比 GGUF Q4_K_M 快约 30%（本机）？**
两者量化格式不同（affine group-64 vs k-quant 混合块），反量化内核也不同；
MLX 的 Metal 内核为统一内存专门优化，4bit 的解包路径更短。8bit 段差距消失，
说明差距主要来自 4bit 解包效率而非带宽。

**Q3：自转与社区版有差别吗？**
无。首 token 一致、tok/s 差 0.4%、体积相同——量化是确定性函数。选社区版的
唯一理由是省一次转换（约 2 分钟）。

**Q4：什么时候选 8bit？**
磁盘与内存宽裕、且对质量有执念时。本机数据：8bit 比 4bit 慢一半，困惑度差异
（实验 05）却只有百分之几——4bit 的性价比在两个生态里都成立。

**Q5：GGUF 与 MLX 权重能互相转换吗？**
理论上都从 bf16 出发可以各转各的，但 GGUF↔MLX 直接互转没有官方工具——因为
量化块结构不同（k-quants 的 super-block vs affine group）。这也解释了为什么
两条生态的权重不通用：格式即生态的护城河。

## 8. 总结

量化从「下载别人转好的」变成「自己一条命令转」，双格式的体积/速度/内存账本也
对齐完毕：MLX 4bit 是本机日常首选，GGUF 赢在生态与服务端。下一实验正式把
GGUF 挂上 OpenAI 兼容服务——实验 07 已就位，实验 08 让两个服务同台竞技：
[MLX server 与双框架对比](../08_mlx_server/README.md)。
