# 01 · 硬件定档与工具链：先探明你的 Mac 能跑什么，再把推理栈立起来

> 跑 LLM 推理的第一课不是模型，而是内存账本：Mac 的 CPU 与 GPU 共享同一块统一内存，「显存」就是「内存」，一个 4bit（量化档位，每参数约 0.5 字节存储）的 4B（约 40 亿参数）模型要吃约 2.3GB，KV cache（推理时缓存的上下文状态）和系统进程也要从同一口锅里舀饭。本篇产出一台机器的档位档案与三条推理栈，它是后续 12 个实验的对照组起点。

## Background

照着网上教程抄命令是跑本地 LLM 的常见起点：`ollama run`、`llama-server` 一把梭，别人能跑我也能跑。

在 Mac 上这样做有实际风险。Apple Silicon 的 CPU 与 GPU 共享同一块统一内存，模型、上下文缓存、系统进程全在同一口锅里抢饭吃；16GB 只能跑小杯量化模型（量化：用更低精度存储权重以缩小体积），64GB 才有跑大模型的自由度。不先定档就开跑，轻则爆内存被 macOS 杀进程，重则整机卡死。

另一件常被忽略的事是工具链版本：后续实验测出的 tokens/s（每秒输出的 token 数，token 是模型生成文本的最小单位）、TTFT（Time To First Token，首 token 延迟）都依赖本篇装好的 `mlx-lm` / `llama.cpp` / `ollama` 版本，版本一变数据就不可比。

因此第一件事是实测定档 + 固定工具链版本，产出一份机器档位档案。

## What

硬件定档由两部分组成：用 `sysctl`（macOS 内核参数查询命令）实测芯片、统一内存、磁盘，对照档位表自动选档；再验收三条推理路线（`mlx_lm`、`llama-server`、`ollama`）各自可用。

可以把统一内存想象成一口全家共用的锅：权重、缓存、浏览器标签页都从锅里盛饭，没有谁有单独的小灶。但和分餐不同的是，锅的容量就是硬上限——盛满了不是慢，是被杀。

| 部件 | 检查什么 | 通过标准 |
|---|---|---|
| 硬件探测 | 芯片 / 内存 / 磁盘 / 系统 | 对照 tier_matrix.yaml 定档 |
| MLX 路线 | MLX 是否认到 Metal GPU | `Device(gpu, 0)` |
| llama.cpp 路线 | llama-server 可执行 | 打印版本号 |
| ollama 路线 | 服务在线 | 打印版本号 |

Metal 是 Apple 的 GPU 编程接口；KV cache（推理时保存已算过上下文的缓存，实验 09 的主角）与激活值（模型每层计算中间结果的临时占用）也要占统一内存。

## When to Use

典型场景：

- 新 Mac 上开始本地 LLM：先知道自己的档位能跑什么量级的模型，再决定下载哪个；
- 多机共用同一仓库：16GB / 32GB / 64GB 机器各自定档，同一份脚本到处能跑；
- 建立性能对照组：后续任何 tokens/s 数据都以本篇固化的版本为基准。

何时不用它：

- 已有档位档案且硬件、系统没变——重跑只是复述；
- Linux + 独立显卡的机器是另一套账（显存独立、拷贝语义不同），本篇档位表不适用。

| | GGUF + llama.cpp | MLX（Apple 官方） |
|---|---|---|
| 权重格式 | `.gguf`（llama.cpp 生态的单文件权重格式，自带元数据） | safetensors（目录） |
| 生态 | 最广，量化档位最多（如 Q4_K_M，llama.cpp 命名体系里的 4bit 档位） | 较新，但为统一内存深度优化 |
| 本系列实验 | 05-08、10（服务化/压测） | 02-04、06、09、11 |

`ollama` 站在 llama.cpp 肩上负责模型管理；两者都可给出 OpenAI 兼容 API，同一套客户端代码两边通吃（实验 07/08 验证）。

## Quick Start

前置条件：macOS 机器、Python 3.10+；脚本会装独立 uv venv（uv 是 Python 包/环境管理器，venv 即虚拟环境），不污染系统环境。

```bash
cd inference/01_hw_tier
./hw_tier.sh            # 默认 all：探测定档 + 装环境 + 观察推理栈
./hw_tier.sh observe    # 只看推理栈各层版本（幂等，随时重跑）
./hw_tier.sh clean      # 删除 profile.txt，回到实验前状态
```

真实输出：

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

验证方法：`cat profile.txt` 应有与上表一致的 `tier` 行；`./hw_tier.sh clean` 后再看文件应消失。诚实预期：输出里的定档结论依机器内存而异——16GB 机器会落到小杯档，这是档案在工作，不是脚本出错。

## How It Works

### 统一内存：为什么「显存」就是「内存」

传统 GPU 有独立显存，模型权重要**拷贝**过去；Apple Silicon 的 GPU 与 CPU 共享同一块内存池，Metal 直接在统一内存上计算——省了拷贝，但也意味着模型、KV cache、浏览器标签页都在抢同一块内存。验证：

```bash
sysctl hw.memsize            # 统一内存总量（字节）
sysctl iogpu.wired_limit_mb  # GPU 可锁定的上限，0 = 默认策略（约 75%）
```

### 档位表：能跑什么由内存一字节一字节决定

粗略账：**4bit 量化模型体积 ≈ 参数量 × 0.5 字节**（如 4B → 约 2.3GB），再留 30%~50% 给 KV cache 与激活值，所以「模型文件 ≤ 内存一半」是稳妥线。

这层账本被声明成 `configs/tier_matrix.yaml`，脚本实测内存后自动选档——把档位逻辑做成数据而不是硬编码，改表就能适配新机器。

```yaml
tiers:                      # 从上往下找第一个满足 min_mem_gb 的档（列表有序！）
  - tier: "64GB+ 档"
    min_mem_gb: 48          # 判据是"实测内存 ≥ 此值"，不是等值匹配
    conclusion: "更自由：…" # 直接给结论，脚本只负责选档与打印，不写业务判断
    models: "Qwen3-4B bf16 / Qwen3-14B（4bit）；上下文 ≤ 128K"
    note: "…默认 GPU 可用上限约为其 75%…"   # 容易踩的坑写进 note，不靠口口相传
```

Quick Start 输出里的「定档结果 : 64GB+ 档」就是这张表对实测 64GB 内存选出的档；你自己的机器会落到别的行。

## Pitfalls & Q&A

真实踩过的坑：

- 档位表**必须按 `min_mem_gb` 升序排列**——脚本是「取最后一个满足项」，乱序会选错档；
- `16GB 档` 的 `min_mem_gb` 设成 8 而不是 16：给「不到 16GB 但想跑 1B 级」留出口，否则表会对 12GB 机器输出「无适配档」。

**Q1：为什么 Mac 不需要「显存够不够」这件事，却仍要定档？**
因为统一内存是共享预算。Linux + A100 服务器上「模型 8GB 显存放得下就跑」，Mac 上还要给系统、KV cache、并发请求留余量。定档的本质是给后面的实验定**变量控制边界**：内存不同，同样的压测数据不可比。

**Q2：为什么装独立 uv venv（~/venvs/llmlab）而不直接用 anaconda base？**
base 是全局共享环境：装 `mlx-lm` 会连带升降级 `transformers`/`click` 等依赖，可能弄坏你已有的工具链。

本系列实测踩过 conda-forge 直连失败与 base 被污染的坑。

独立环境牺牲一点磁盘，换来「删掉重装」的自由：`rm -rf ~/venvs/llmlab`。

**Q3：mlx、mlx_lm、llama_cpp 各是什么？**`mlx` 是 Apple 的数组计算框架（类 NumPy，跑在 Metal 上）；`mlx_lm` 是它之上的 LLM 推理库（加载/生成/量化 API）；

`llama_cpp` 是 llama.cpp 的 Python 绑定（本系列主要用它的 CLI `llama-server`，绑定备用）。验证：脚本 observe 段打印的四个版本号。

**Q4：为什么脚本用 `sysctl` 实测而不是写死「本机是 64GB」？**
档位表是数据、机器是变量——同一份仓库要能在 16GB/32GB/64GB 机器上各自定档。写死路径/参数是演示脚本最常见的腐化起点。

**Q5：`iogpu.wired_limit_mb` 是 0，为什么还能跑大模型？**
0 不是「无限制」而是「用系统默认策略」（约占统一内存 75%）。要给 GPU 更多配额才需要显式设置（有 OOM 整机的风险，系列内不推荐动它）。
