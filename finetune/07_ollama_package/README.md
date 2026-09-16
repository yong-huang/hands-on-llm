# 07 · Ollama 打包发布：一条 `ollama run` 即得领域助手

> 裸 GGUF 需要 llama-server 起服务、每次请求手动带 system prompt——那是"程序
> 员的用法"。Ollama 的 Modelfile 把权重、领域人设、推理参数**打包成一个模型
> 名**：`ollama run godot-helper`，任何人一条命令即得 Godot 助手。

## 1. 为什么需要它

- **分发语义**：把"权重 + 模板 + 人设 + 参数"固化成一个名字，是模型产品的
  最终形态；
- **人设固化**：实验 04 评估时每次都要传 system prompt——打包后由模型定义
  自带，忘传也不再"裸奔"；
- **与 raw 跑法的边界**：理解打包改变了什么、没改变什么，才算真懂 Modelfile。

## 2. 总览：核心机制一图看懂

![Ollama 打包](images/ollama-package.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/finetune/07_ollama_package/images/ollama-package.html)
> （或本地打开 [`images/ollama-package.html`](images/ollama-package.html)）。

**怎么看这张图**：my-model GGUF 作为 FROM 被 Modelfile 引用，连同 SYSTEM
人设与 PARAMETER 一起 `ollama create` 成模型 `godot-helper`——权重不变，
固化的是"默认请求模板与参数"。

**心智模型一句话**：Modelfile = 给裸权重穿上"出厂设置"。

## 3. 快速开始

```bash
cd finetune/07_ollama_package
./ollama_package.sh         # 默认 all：生成 Modelfile → create → 对话 → 对比
./ollama_package.sh observe # 幂等重跑
./ollama_package.sh clean   # ollama rm godot-helper（权重文件保留）
```

前置：实验 06 的 `my-model-Q4_K_M.gguf` + ollama 服务在线。

## 4. 核心概念

### 4.1 打包验证（真实输出）

```
SYSTEM 你是 Godot 游戏开发助手，回答准确、简洁，必要时给出 GDScript 示例。
PARAMETER num_ctx 4096
PARAMETER temperature 0.3
```

`ollama show --modelfile` 确认三件套已固化进模型定义。对话测试（训练分布内
的基础 GDScript 题）正常应答——**一个模型名即得领域助手**。验证题刻意取
分布内的简单题：本幕验证的是「打包」，模型能力上限见实验 04 的评估报告。

### 4.2 Modelfile 三件套

```dockerfile
FROM <绝对路径>/my-model-Q4_K_M.gguf
SYSTEM """你是 Godot 游戏开发助手，……"""
PARAMETER temperature 0.3
PARAMETER num_ctx 4096
```

- **FROM**：权重来源（本实验的 Q4_K_M 产物）；
- **SYSTEM**：领域人设，与训练数据里的 system 一致（实验 02 的分布纪律）；
- **PARAMETER**：默认推理参数，用户仍可在请求里覆盖。

### 4.3 与 raw GGUF 跑法的对比

| | raw GGUF（llama-server） | Modelfile 打包（ollama） |
|---|---|---|
| system prompt | 每次请求自带 | 模型定义固化 |
| 推理参数 | 每次请求决定 | 有出厂默认 |
| 分发 | 权重文件 + 启动命令 + 调用约定 | 一个模型名 |
| 灵活性 | 最高（每次可覆盖） | 够用（请求仍可覆盖） |

权重完全相同——打包不改变能力，改变的是**使用成本**。

## 5. YAML 关键字段 / 坑清单

`Modelfile.template`（模板，脚本运行时写入绝对路径生成实际 Modelfile）：

```dockerfile
FROM ./export/my-model-Q4_K_M.gguf
SYSTEM """你是 Godot 游戏开发助手，……"""
PARAMETER temperature 0.3
```

**坑清单**：
- **ollama 0.34 的 FROM 必须是绝对路径**——相对路径报
  `400 Bad Request: invalid model name`（实测，脚本已改为运行时写绝对路径）；
- 模板与生成物分离：`Modelfile.template` 入库，`Modelfile` 为生成物
  （已 .gitignore，内含机器特定路径）；
- ollama `run` 的模型若在思考型模板下可能输出思考过程——本模型的 Qwen3
  Instruct 底座无此问题。

## 6. 文件结构

```
finetune/07_ollama_package/
├── README.md                        # 本文件
├── ollama_package.sh                # 主演示脚本（apply|observe|clean|all）
├── Modelfile.template               # 模板（入库；FROM 为相对占位）
├── Modelfile                        # 生成物（含绝对路径，.gitignore）
├── images/
│   ├── ollama-package.architecture.json  # 图源（Typed JSON IR）
│   ├── ollama-package.html               # 交互版架构图
│   └── ollama-package.svg                # 双主题矢量版（README 内嵌）
└── （上游产物：../06_export_gguf/export/my-model-Q4_K_M.gguf）
```

## 7. 深入要点

**Q1：Modelfile 打包会复制一份权重吗？**
会。ollama 把 GGUF 导入自己的 blobs 存储（约 2.5GB）。磁盘紧张时打包前先
`ollama rm` 旧模型；原始 GGUF 与 blob 二选一删除。

**Q2：SYSTEM 与请求里的 system 冲突时听谁的？**
请求里的会覆盖模型定义的 SYSTEM。固化的意义是"默认安全"——没传 system 的
客户端也得到领域人设。

**Q3：为什么 temperature 定 0.3 而不是 0？**
0.3 保持回答稳定又留一点措辞弹性（实验 03 结论：小数据微调 + 贪心容易复读）。
生产可按场景再调。

**Q4：能直接把 ollama 模型分发给朋友吗？**
`ollama cp` + 网盘传输 blobs，或直接发 GGUF + Modelfile 让对方自己 create。
企业内网常用私有 registry（ollama push 到自建服务端）。

**Q5：实验 06 的 F16 GGUF 有必要打包进 ollama 吗？**
没必要：F16 7.5GB 是转换中间产物，Q4_K_M 2.3GB 才是分发形态。保留 F16 仅供
重新量化出其他档位（Q5_K_M 等）。

## 8. 总结

微调模型的两种形态齐了：llama-server 形态给程序调用（实验 13 收官），ollama
形态给人使用。最后一实验把两者合一并汇编全部数据：实验 08：[🏁 你的模型上线
服务](../08_capstone/README.md)。
