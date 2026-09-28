# 07 · Ollama 打包发布：一条 `ollama run` 即得领域助手

> 裸 GGUF 需要 llama-server 起服务、每次请求手动带 system prompt——那是「程序员的用法」。本篇用 Ollama 的 Modelfile 把权重、领域人设、推理参数打包成一个模型名：`ollama run godot-helper`，任何人一条命令即得 Godot 助手。

## Background

实验 06 产出的 GGUF（一种单文件模型权重格式，把权重、词表、推理配置打包成一个 .gguf 文件）是裸权重文件。

用它的一条路是 llama-server（llama.cpp 自带的推理服务进程，通过 HTTP 对外提供对话）起服务，每次请求手动带上 system prompt（设定助手身份的开场指令）与推理参数——这套流程适合写程序调用的开发者。

对最终使用者这套流程不友好：分发一个裸权重，等于把「启动命令 + 调用约定 + 默认参数」的说明书一起交出去，任何一步忘传，模型就「裸奔」——没有领域人设、参数随机。

Ollama（本地大模型运行与管理工具，负责下载/导入模型、起后台服务）的解法是 Modelfile 打包：把权重来源、SYSTEM 人设、默认参数固化成一个模型定义，`ollama create` 之后分发物缩成一个模型名。这是模型从「实验产物」走向「产品形态」的最后一步。

## What

Modelfile（Ollama 的模型定义文件）由三件套组成：FROM 指定权重来源，SYSTEM 写入领域人设，PARAMETER 设默认推理参数。`ollama create` 把它注册成一个模型名。

可以把 Modelfile 打包想象成给裸权重穿上「出厂设置」：开箱即得正确的人设与参数。但和刷机出厂设置不同的是，打包完全没有改动权重——能力不变，变的只是默认行为与使用成本。

| 部件 | 作用 | 本篇取值 |
|---|---|---|
| FROM | 权重来源 | 实验 06 的 Q4_K_M（4bit 量化档位，约 0.5 字节/参数）GGUF |
| SYSTEM | 领域人设 | Godot 助手（与训练数据一致） |
| PARAMETER | 默认推理参数 | temperature 0.3（采样温度：控制生成随机性，越低越确定）、num_ctx 4096（上下文窗口，单位是 token） |

## When to Use

典型场景：

- 分发给非程序员：对方只会敲 `ollama run 模型名`，不该要求他理解 system prompt；
- 固化默认安全：没传 system 的客户端也自动得到领域人设，忘传不再裸奔；
- 本机日常使用：一条命令进入领域助手会话，参数有出厂默认。

何时不用它：

- 程序化调用要最大灵活性（每次请求都自定义模板与参数）→ 直接用 llama-server 形态（实验 06 的验证方式）；
- 还在频繁换 adapter 做对比实验 → 打包是定型后的动作。

| | raw GGUF（llama-server） | Modelfile 打包（ollama） |
|---|---|---|
| system prompt | 每次请求自带 | 模型定义固化 |
| 推理参数 | 每次请求决定 | 有出厂默认 |
| 分发 | 权重文件 + 启动命令 + 调用约定 | 一个模型名 |
| 灵活性 | 最高（每次可覆盖） | 够用（请求仍可覆盖） |

## Quick Start

前置条件：实验 06 的 `my-model-Q4_K_M.gguf` 就绪，ollama 服务在线。

```bash
cd finetune/07_ollama_package
./ollama_package.sh         # 默认 all：生成 Modelfile → create → 对话 → 对比
./ollama_package.sh observe # 幂等重跑
./ollama_package.sh clean   # ollama rm godot-helper（权重文件保留）
```

`ollama show --modelfile` 的真实输出：

```
SYSTEM 你是 Godot 游戏开发助手，回答准确、简洁，必要时给出 GDScript 示例。
PARAMETER num_ctx 4096
PARAMETER temperature 0.3
```

三件套已固化进模型定义。诚实预期：对话测试取训练分布内的简单 GDScript 题，正常应答即验收通过——本篇验证的是「打包」，模型能力上限见 [实验 04](../04_eval/README.md) 的评估报告。

## How It Works

### 打包改变了什么、没改变什么

权重完全相同——打包不改变能力，改变的是使用成本。Quick Start 输出里的三行就是固化结果：SYSTEM 与实验 02 训练数据里的 system 一致（分布纪律：训练与使用的人设相同），PARAMETER 提供出厂默认，用户请求里仍可逐项覆盖。

### Modelfile 模板与生成物分离

入库的是 `Modelfile.template`（FROM 为相对占位路径），脚本运行时写入绝对路径生成实际 `Modelfile`：

```dockerfile
FROM ./export/my-model-Q4_K_M.gguf
SYSTEM """你是 Godot 游戏开发助手，……"""
PARAMETER temperature 0.3
```

生成的 `Modelfile` 含机器特定路径，已 .gitignore——模板可提交，生成物不入库。

## Pitfalls & Q&A

真实踩过的坑：

- **ollama 0.34 的 FROM 必须是绝对路径**——相对路径报 `400 Bad Request: invalid model name`（实测，脚本已改为运行时写绝对路径）；
- 模板与生成物分离：`Modelfile.template` 入库，`Modelfile` 为生成物（已 .gitignore，内含机器特定路径）；
- ollama `run` 的模型若对话模板带思考链（先输出一段推理过程再给答案），会把思考过程原样打印——本模型的 Qwen3 Instruct（无思考链的指令版底座）无此问题。

**Q1：Modelfile 打包会复制一份权重吗？**
会。ollama 把 GGUF 复制导入自己的 blobs 存储（ollama 管理模型的内部内容仓库，约 2.5GB）。磁盘紧张时打包前先 `ollama rm` 旧模型；原始 GGUF 与 blob 二选一删除。

**Q2：SYSTEM 与请求里的 system 冲突时听谁的？**
请求里的会覆盖模型定义的 SYSTEM。固化的意义是「默认安全」——没传 system 的客户端也得到领域人设。

**Q3：为什么 temperature 定 0.3 而不是 0？**
0.3 保持回答稳定又留一点措辞弹性（实验 03 结论：小数据微调 + 贪心容易复读）。生产可按场景再调。

**Q4：能直接把 ollama 模型分发给朋友吗？**
`ollama cp` + 网盘传输 blobs，或直接发 GGUF + Modelfile 让对方自己 create。企业内网常用私有 registry（ollama push 到自建服务端）。

**Q5：实验 06 的 F16 GGUF 有必要打包进 ollama 吗？**
没必要：F16 7.5GB 是转换中间产物，Q4_K_M 2.3GB 才是分发形态。保留 F16 仅供重新量化出其他档位（Q5_K_M 等）。
