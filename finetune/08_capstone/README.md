# 08 · 🏁 收官：我的模型上线服务 + 微调实验档案

> 全系列终点：把 `my-model-Q4_K_M.gguf` 跑成 OpenAI 兼容服务，过一遍压测，
> 然后把 01-07 的数据汇编成《微调实验档案》。从这一刻起，"你的领域模型"
> 不再是一个训练产物，而是一个**可调用、可压测、可追溯**的服务。

## 1. 为什么需要它

- **训练的终点是服务**：模型要能被 `curl` 调用、能扛住并发、出错可查，
  才算"上线"；
- **档案让结论可追溯**：数据集构成 → 训练曲线 → 评估判决 → 超参表 → 导出
  产物，一条故事线串起 01-07；
- **复盘清单是下一轮的起点**：哪些该改已写入档案，下次微调先读它。

## 2. 总览：核心机制一图看懂

![微调收官服务](images/ft-capstone.svg)

> 🌐 **交互版**：[在线打开（GitHub Pages）](https://hyhit.github.io/hands-on-llm/finetune/08_capstone/images/ft-capstone.html)
> （或本地打开 [`images/ft-capstone.html`](images/ft-capstone.html)）。

**怎么看这张图**：Godot 开发者的 OpenAI 客户端打 :8902 的 llama-server，
加载的是微调合并产物 my-model Q4_K_M；压测器打点产出服务报告，与全部数据
卡一起汇入 `results/` 的微调实验档案。

**心智模型一句话**：微调的产出不是 adapter，是一台带着领域知识的服务。

## 3. 快速开始

```bash
cd finetune/08_capstone
./capstone_ft.sh           # 默认 all：起服务 → 压测 → 汇档案 → 收服务
./capstone_ft.sh serve     # 只起服务（保持运行，供日常使用）
./capstone_ft.sh clean     # 收服务 + 清 tmp/
```

手动验证（服务运行时）：

```bash
curl http://127.0.0.1:8902/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"GDScript 怎么写状态机？"}]}'
```

## 4. 核心概念

### 4.1 服务报告（真实数据）

| 并发 | 吞吐 (tok/s) | TTFT P50 (ms) | P99 (ms) | 错误 |
|---|---|---|---|---|
| 1 | ~78 | ~60 | ~270 | 0 |
| 2 | ~127 | ~78 | ~213 | 0 |
| 4 | ~195 | ~89 | ~270 | 0 |

与推理系列实验 10 的基线轮吻合（同量化档、同口径）——**微调没有牺牲推理
性能**（LoRA 合并的权重体积与速度特征与底座量化一致）。

### 4.2 微调实验档案：一条故事线

`results/finetune_experiment_archive.md` 按"故事线 + 数据表"组织：

1. **管线验证**（01）：LoRA 16.5M 参数手算零误差；
2. **食粮**（02）：120 条 Godot 问答，三道质检，90/20/10；
3. **首训**（03）：600 步，train 0.02 / valid 3.98——记忆化警告；
4. **判决**（04）：领域改善率 5/10、通用回退 1 例——过拟合现形；
5. **定位与整改**（05）：lr 影响大于 r；混入通用数据重训 → 领域 7/10、
   遗忘 0——闭环；
6. **出品**（06-08）：fuse → GGUF → Q4_K_M → Ollama/llama-server 双形态。

### 4.3 收官验收清单（对照清单要求）

- `curl /v1/chat/completions` 用 my-model 对话成功 ✓
- 压测 0 错误、峰值吞吐与实验 10 基线一致 ✓
- 档案覆盖 01-08 全部关键数据 ✓
- 复盘清单 ≥6 条 ✓（见本 README §8 与档案文末）

## 5. YAML 关键字段

`configs/capstone_ft.yaml`：

```yaml
service:
  gguf: "../06_export_gguf/export/my-model-Q4_K_M.gguf"  # 实验六的交付物
  port: 8902            # 独立于推理系列端口（8901/8932…），可并行运行
  slots: 4              # 与推理甜点一致：微调不改变并发特性
bench:
  levels: [1, 2, 4]     # Godot 助手的真实并发画像，无需 8 路排队压测
```

**坑清单**：
- 这版 llama-server **没有** `--system-prompt-file` 旗标——服务端人设省略，
  领域人设靠 Ollama 形态（实验 07）固化，或客户端请求自带 system；
- 压测时独占 GPU：不要与训练/评估并行（推理系列实验 04 的教训）；
- my-model 的 GGUF 被 .gitignore 排除（*.gguf），档案记录其路径与大小即可。

## 6. 文件结构

```
finetune/08_capstone/
├── README.md                        # 本文件
├── capstone_ft.sh                   # 主演示脚本（apply|serve|bench|archive|…）
├── demo_loadgen.py                  # 压测器（实验 10 同口径）
├── demo_archive.py                  # 《微调实验档案》汇编
├── configs/
│   └── capstone_ft.yaml             # 服务与压测参数（声明式）
├── images/
│   ├── ft-capstone.architecture.json  # 图源（Typed JSON IR）
│   ├── ft-capstone.html               # 交互版架构图
│   └── ft-capstone.svg                # 双主题矢量版（README 内嵌）
└── （结果写往 results/finetune_service_report.md 与 finetune_experiment_archive.md）
```

## 7. 深入要点

**Q1：微调模型与基座的推理速度为什么几乎一样？**
LoRA 合并后权重形状与量化档位与底座量化产物一致，decode 每步的搬运量不变。
微调改变的是"输出分布"，不是计算图——性能对比请看数据（§4.1 vs 实验 10）。

**Q2：为什么选 llama-server 形态做压测而不是 ollama？**
压测要可控变量：llama-server 的参数与口径在推理系列已标定。ollama 形态的
价值在分发与人设固化，两者互补（实验 07/08 各管一摊）。

**Q3：这套微调闭环还缺什么？**
缺"持续迭代"：数据扩充（200→1000 条）、评估扩容（盲评真实打分）、回归
基线（每次重训自动跑实验 04）。闭环已经能转，扩容只是加大半径。

**Q4：Godot 问答模型答错怎么办？**
领域事实错误说明数据覆盖不足或答案有误——回 godot_raw_qa.py 修语料重训。
这就是"数据即代码"的微调工程观：改模型不如改数据，改完必须复测。

**Q5：这套方法论迁移到其他领域要改什么？**
只改三处：语料（换领域问答）、system prompt（换身份）、评估关键词（换
考点）。脚本、流程、判定标准全部复用——这就是把微调做成工程的意义。

## 8. 全系列总结

从 LoRA 参数手算到上线服务：**8 个实验、3 个阶段、7 张数据卡、4 张架构图**，
外加一次教科书级的"过拟合发现 → 定位 → 整改 → 复测"完整闭环。你现在的
回答是：给定需求，数据怎么造、超参怎么选、效果怎么证明——全部有自己
机器上的数据背书。
