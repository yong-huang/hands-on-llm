# 01 · 硬件定档与工具链：先探明你的 Mac 能跑什么，再把推理栈立起来

> 跑 LLM 推理的第一课不是模型，而是**内存账本**：Mac 的 CPU 与 GPU 共享同一块
> 统一内存，"显存"就是"内存"，一个 4bit 的 4B 模型要吃约 2.3GB，KV cache 和
> 系统进程也要从同一口锅里舀饭。不先定档就开跑，轻则爆内存被 macOS 杀进程，
> 重则整机卡死。本实验产出一张**机器档位档案**，它是后续 12 个实验的对照组起点。

## 1. 为什么需要它

- **统一内存是 Mac 跑 LLM 的唯一硬约束**：`16GB` 只能跑小杯量化，`32GB` 舒适跑
  7-8B 量化，`64GB+` 才有"全精度 4B、量化 14B"的自由度——同一份清单在不同档位
  上要做不同选择，所以第一件事是**实测定档**，而不是抄别人的命令。
- **工具链版本是所有实验的对照组**：后续每个实验测出的 tokens/s、TTFT 都依赖
  本实验装好的 `mlx-lm` / `llama.cpp` / `ollama` 版本，版本变了数据就不可比。
- **验收一个"能跑"的底线**：MLX 认到 Metal GPU（`Device(gpu, 0)`）、llama-server
  可执行、ollama 服务在线——三者齐了，全系列 13 个实验的运行时才算立起来。

## 2. 总览：核心机制一图看懂

![Mac 单机 LLM 推理栈全景](images/inference-stack.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/inference/01_hw_tier/images/inference-stack.html)
> （或本地打开 [`images/inference-stack.html`](images/inference-stack.html)）。

**怎么看这张图**：左边一个终端入口，中间三条运行时路线（`mlx_lm`、
`llama-server`、`ollama`）各管一种权重格式，右边 Metal GPU 与统一内存垫在所有
路线之下——权重**不**拷贝进独立显存，GPU 直接在统一内存上零拷贝读写。

**心智模型一句话**：Mac 跑 LLM =「权重文件按字节数吃掉统一内存，运行时决定
谁来调度 Metal GPU」。

## 3. 快速开始

```bash
cd inference/01_hw_tier
./hw_tier.sh            # 默认 all：探测定档 + 装环境 + 观察推理栈
./hw_tier.sh observe    # 只看推理栈各层版本（幂等，随时重跑）
./hw_tier.sh clean      # 删除 profile.txt，回到实验前状态
```

真实输出（Apple M5 Pro / 64GB 机器实录）：

```
=====> [apply] 探测硬件：芯片 / 统一内存 / 磁盘 / 系统
芯片       : Apple M5 Pro
统一内存   : 64GB   ← Mac 跑 LLM 的唯一硬约束（CPU/GPU 共享）
CPU 核心数 : 18
磁盘可用   : 88GB（权重文件放得下才有得聊）
macOS      : 26.5.2    系统 Python: 3.13

=====> [apply] 对照 configs/tier_matrix.yaml 定档
定档结果   : 64GB+ 档
结论       : 更自由：4B 全精度、14B 量化随便跑，本系列实验全程无压力
推荐模型   : Qwen3-4B bf16 / Qwen3-14B（4bit）；上下文 ≤ 128K

=====> [observe] 推理栈各层：CLI 工具 → 服务 → Python 运行时 → GPU 后端
[看什么] llama.cpp 的 llama-server —— GGUF 路线的 OpenAI 兼容服务端（实验 05-10 主角）
version: 9910 (f5525f7e7)
[看什么] ollama —— 模型管理器 + API 服务（实验 02 用它跑第二路线）
ollama version is 0.34.0
[看什么] MLX 后端是否认到 Metal GPU —— 输出 Device(gpu, 0) 才算数
mlx device: Device(gpu, 0)
[看什么] Python 推理栈版本清单（后续实验的对照组基准）
mlx        : 0.32.2
mlx_lm     : 0.29.1
transformers: 4.57.6
llama_cpp  : 0.3.35
```

**验证方法**：`cat profile.txt` 应有与上表一致的 `tier` 行；`./hw_tier.sh clean`
后再看文件应消失。

## 4. 核心概念

### 4.1 统一内存：为什么"显存"就是"内存"

传统 GPU 有独立显存，模型权重要**拷贝**过去；Apple Silicon 的 GPU 与 CPU 共享
同一块内存池，Metal 直接在统一内存上计算——省了拷贝，但也意味着**模型、KV
cache、浏览器标签页都在抢同一块内存**。验证：

```bash
sysctl hw.memsize            # 统一内存总量（字节）
sysctl iogpu.wired_limit_mb  # GPU 可锁定的上限，0 = 默认策略（约 75%）
```

### 4.2 档位表：能跑什么由内存一字节一字节决定

粗略账：**4bit 量化模型体积 ≈ 参数量 × 0.5 字节**（如 4B → 约 2.3GB），再留
30%~50% 给 KV cache 与激活值，所以"模型文件 ≤ 内存一半"是稳妥线。这层账本
被声明成 `configs/tier_matrix.yaml`，脚本实测内存后自动选档——把档位逻辑做成
数据而不是硬编码，改表就能适配新机器。

### 4.3 双技术栈：GGUF+llama.cpp vs MLX

| | GGUF + llama.cpp | MLX（Apple 官方） |
|---|---|---|
| 权重格式 | `.gguf`（单文件，自带元数据） | safetensors（目录） |
| 生态 | 最广，量化档位最多（Q4_K_M…） | 较新，但为统一内存深度优化 |
| 本系列实验 | 05-08、10（服务化/压测） | 02-04、06、09、11 |

`ollama` 站在 llama.cpp 肩上负责模型管理；两者都可给出 OpenAI 兼容 API，
同一套客户端代码两边通吃（实验 07/08 验证）。

## 5. YAML 关键字段

`configs/tier_matrix.yaml` 全文不到 20 行，每个字段都在回答"为什么"：

```yaml
tiers:                      # 从上往下找第一个满足 min_mem_gb 的档（列表有序！）
  - tier: "64GB+ 档"
    min_mem_gb: 48          # 判据是"实测内存 ≥ 此值"，不是等值匹配
    conclusion: "更自由：…" # 直接给结论，脚本只负责选档与打印，不写业务判断
    models: "Qwen3-4B bf16 / Qwen3-14B（4bit）；上下文 ≤ 128K"
    note: "…默认 GPU 可用上限约为其 75%…"   # 容易踩的坑写进 note，不靠口口相传
```

**坑清单**：
- 档位表**必须按 `min_mem_gb` 升序排列**——脚本是"取最后一个满足项"，乱序会选错档；
- `16GB 档` 的 `min_mem_gb` 设成 8 而不是 16：给"不到 16GB 但想跑 1B 级"留出口，
  否则表会对 12GB 机器输出"无适配档"。

## 6. 文件结构

```
inference/01_hw_tier/
├── README.md                        # 本文件：为什么 / 怎么看 / 怎么跑
├── hw_tier.sh                       # 主演示脚本（apply|observe|clean|all）
├── configs/
│   └── tier_matrix.yaml             # 声明式档位表：内存档 → 结论 + 推荐模型
├── images/
│   ├── inference-stack.architecture.json  # 图源（Typed JSON IR，改图改这里）
│   ├── inference-stack.html         # 交互版架构图（自包含单文件，可缩放/追边）
│   └── inference-stack.svg          # 双主题矢量版（README 内嵌的就是它）
└── profile.txt                      # 产出物：机器档位档案（clean 会删）
```

## 7. 深入要点

**Q1：为什么 Mac 不需要"显存够不够"这件事，却仍要定档？**
因为统一内存是共享预算。Linux + A100 服务器上"模型 8GB 显存放得下就跑"，Mac 上
还要给系统、KV cache、并发请求留余量。定档的本质是给后面的实验定**变量控制
边界**：内存不同，同样的压测数据不可比。

**Q2：为什么装独立 uv venv（~/venvs/llmlab）而不直接用 anaconda base？**
base 是全局共享环境，装 `mlx-lm` 会连带升降级 `transformers`/`click` 等依赖，
可能弄坏你已有的工具链（本系列实测就踩过 conda-forge 直连失败 + base 被污染的
坑）。独立环境牺牲一点磁盘，换来"删掉重装"的自由：`rm -rf ~/venvs/llmlab`。

**Q3：mlx、mlx_lm、llama_cpp 各是什么？**
`mlx` 是 Apple 的数组计算框架（类 NumPy，跑在 Metal 上）；`mlx_lm` 是它之上的
LLM 推理库（加载/生成/量化 API）；`llama_cpp` 是 llama.cpp 的 Python 绑定
（本系列主要用它的 CLI `llama-server`，绑定备用）。验证：脚本 observe 段打印
的四个版本号。

**Q4：为什么脚本用 `sysctl` 实测而不是写死"本机是 64GB"？**
档位表是数据、机器是变量——同一份仓库要能在 16GB/32GB/64GB 机器上各自定档。
写死路径/参数是演示脚本最常见的腐化起点（见 `docs/llm_inference.md` 项目 1
"首步实测定档"的要求）。

**Q5：`iogpu.wired_limit_mb` 是 0，为什么还能跑大模型？**
0 不是"无限制"而是"用系统默认策略"（约占统一内存 75%）。要给 GPU 更多配额才
需要显式设置（有OOM整机的风险，系列内不推荐动它）。

## 8. 总结

本实验立起了全系列的**账本**（统一内存档位）与**工具链**（MLX / llama.cpp /
ollama 三条路线），产出 `profile.txt` 作为对照组起点。下一步自然是往这台机器
上放第一个模型并跑出第一句话——实验 02：[第一个本地模型](../02_first_model/README.md)。
