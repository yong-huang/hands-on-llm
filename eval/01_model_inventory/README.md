# 01 · 评测对象目录：16 格被测矩阵的统一注册与探针

> 评测模型前先回答：有哪些模型、配哪种引擎（加载模型文件、对外提供推理服务的运行时）、
> 起得来吗、输出可复现吗。本篇把全部被测对象声明进一份注册表（registry，被测对象清单），
> 逐格探活并验证温度 0（解码温度设为 0：每步都选概率最高的词，即贪心解码）双问逐字一致。

## Background

没有注册表时，各实验各写各的路径：脚本里硬编码 `~/models/mlx/...`，换个实验换份写法。
一是路径漂移：权重（模型的参数文件，引擎加载它才能提供服务）挪了目录，三个
脚本改三处，漏改的深夜跑完两小时才发现是空服务；二是端口暗坑：不检查端口就连上别人
没关的旧服务，测了一小时「模型 A」其实是「模型 B」。

工程解法是「单一事实源」：被测对象集中声明在一份配置里，其余脚本只引用不定义。但声明只
解决「有哪些」；「可信吗」由逐格探活补上——把「能不能测」也变成一条能跑的断言。

## What

评测对象目录是一种「注册表 + 探针」的双层装置：注册表声明被测矩阵的每一格（哪份权重 ×
哪种引擎 × 哪个精度档），探针逐格做加载、双问、逐字比对，产出「能不能进评测」的判决。

可以把整套装置想象成运动会前的检录处：名单（注册表）先定谁参赛，检录员（探针）逐个
核对身份再放进场。但和检录不同的是，探针还要验证「同一运动员跑两次成绩逐字相同」——
评测里叫确定性（determinism），它不是检录而是资格赛。

| 部件 | 文件 | 职责 |
|---|---|---|
| 注册表 | `configs/models.yaml` | 16 格声明：权重路径、引擎、精度、预期结论、入选理由 |
| 探针 | `inventory_probe.py` | 逐格：起服务 → 就绪计时 → 温度 0 双问 → 逐字比对 |
| 产物 | 数据卡 + `tmp/inventory.json` | 人读的判决卡；机器可读的逐格结果，后续实验引用 |

![被测对象注册表与统一探针](images/inventory-map.svg)

> 🌐 **交互版**：本地打开 [`images/inventory-map.html`](images/inventory-map.html)（左列声明、中间被测端点、右侧逐格结论出口）。

## When to Use

典型场景：

- 评测线（eval/ 目录的实验系列）开工前，或接入新模型/新精度档时：先注册探活再写脚本；
- 换机器或重装环境后：一条命令确认全部被测对象仍然就绪；
- 分数出现可疑波动时：回来重跑确定性断言，先排除「引擎不可复现」这一层。

何时不用：只调试单个模型的一次性脚本时，直接起服务更快，注册表是给「会被反复引用
的被测集合」用的。另外它只回答「能不能测」，不回答「测出来多少」——分数是后续实验的事。

| 做法 | 差异 | 什么时候选它 |
|---|---|---|
| 脚本里硬编码路径 | 快，但路径漂移与端口暗坑都要人肉兜底 | 一次性调试 |
| 兼容性矩阵（qa 线实验 09；qa 线验收引擎质量） | 每格跑 6 步验收，回答「引擎接得住吗」 | 引擎接入验收 |
| 本篇的注册表 + 探针 | 每格 3 步，回答「能不能测、可复现吗」，清单被全线共享 | 需要反复评测同一批对象 |

## Quick Start

前置条件：

- Apple Silicon Mac；`~/venvs/llmlab` 已建好（inference 线——推理服务系列实验——的
  实验 01 产物，全仓库共用的 Python 环境）
- `~/models/` 下已有 11 份权重：6 份 MLX 4bit、2 份 bf16、3 份 GGUF（llama.cpp 的单文件
  权重格式）。MLX 是 Apple 的机器学习框架；bf16 是 16 位浮点原精度，4bit 是量化档
  （压到 4 位整数，更小更快、略有精度损失）；`llama-server` 已装（`brew install llama.cpp`）

```bash
cd eval/01_model_inventory
./model_inventory.sh list     # 只打印注册表，不起服务
./model_inventory.sh          # 默认 all：apply 校验环境 → observe 逐格探查（约 5 分钟）
```

`list` 的真实输出（节选）：

```
格子             家族        引擎       精度     预期           权重
q06-mlx-bf16   Qwen3     mlx      bf16   ok           ~/models/Qwen3-0.6B
q06-llama-q4   Qwen3     llama    q4     ok           ~/models/gguf/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf
glm-mv-4bit    GLM-4     minivll  4bit   unsupported  ~/models/mlx/GLM-4-9B-0414-4bit
  ...（共 16 行）
```

`observe` 的真实输出（节选）：

```
[ 1/16] q06-mlx-bf16（mlx/bf16，1.4GiB）…
       ✅ READY：就绪 2.1s｜两次温度 0 输出逐字一致
  ...（中略：第 2-11、13、15、16 格全部 READY）
[12/16] glm-mv-4bit（minivll/4bit，4.9GiB）…
       ✅ UNSUPPORTED：加载阶段进程退出（3.6s，未带病运行）｜日志尾：… KeyError: 'layers.0.attn.q_norm.weight' …

结论：READY 14 / UNSUPPORTED 2 / FAIL 0 → …/results/eval_01_inventory_card.md
```

诚实预期：UNSUPPORTED 不是失败。注册表预期 minivll（engine 线——自研推理引擎系列——
的产物）只映射了 Qwen3 架构；GLM-4 与 DeepSeek（矩阵里用的是 R1 蒸馏版，底层是 Qwen2
架构，故归入 Qwen2 系）两格就该在加载阶段报错，同样给 ✅。

全程约 5 分钟；端口被占用时脚本会拒绝起服务并指明端口，先 `./model_inventory.sh clean` 再跑。

## How It Works

### 注册表：一格一条声明

每格用一行 YAML 声明，`expect` 字段是关键——它把「预期失败」也变成可验断言：

```yaml
- {id: q4b-mlx-4bit, family: Qwen3, engine: mlx, precision: 4bit,
   path: "~/models/mlx/Qwen3-4B-Instruct-2507-4bit", expect: ok,
   note: 大杯主力：推理线/评测线的对照组模型}
- {id: glm-mv-4bit,  family: GLM-4, engine: minivll, precision: 4bit,
   path: "~/models/mlx/GLM-4-9B-0414-4bit", expect: unsupported, note: ...}
```

`expect: unsupported` 表示「这格预期加载失败」，探针据此反向断言：服务居然起成了才算
FAIL——没有这个字段，不支持架构的格子要么被当 bug 查半天，要么带病混进评测。

### 探针：起一个、探一个、收一个

起服务与收进程复用 `qa/framework/serving.py`（端口空闲检查、就绪探针轮询 `/v1/models`
或 `/health`、退出必收进程）。本实验在其上加两件事：就绪计时，以及确定性双问：

```python
# 节选自 inventory_probe.py；temperature: 0 在 chat_once 的请求体内写死
can1, text1 = chat_once(srv.base, srv.model, probe_cfg["prompt"], probe_cfg["max_tokens"], 180)
can2, _text2 = chat_once(srv.base, srv.model, probe_cfg["prompt"], probe_cfg["max_tokens"], 180)
same = can1 == can2                                             # 逐字一致才 READY
```

### 比对的是整条 message，不是 content 字段

思考型模型（Qwen3 默认开思考、DeepSeek-R1 全程思考）把推理写进 `reasoning_content`；
`max_tokens`（单次回复最多生成的 token 数，token 是模型切分文本的最小单位）用尽还没进
正文时，`content` 字段直接缺失——第一版探针就在这里 KeyError。

修法：比对整条 message 的规范化 JSON（字段排序后序列化），不挑字段，两次不一致必被抓到。

## Pitfalls & Q&A

- **端口占用连到别人的服务**：请求「成功」但答案驴唇不对马嘴。serving.py 起服务前已做
  `port_free()` 检查；残留进程用 `./model_inventory.sh clean` 收。
- **把 UNSUPPORTED 当 bug 查**：进程退出先看 `expect` 列——「加载即拒、不出半截输出」
  正是断言内容，日志尾的 `KeyError` 行是「缺哪块权重映射」的证据。
- **思考型模型把判分脚本带崩**：`content` 缺失导致 KeyError（见上文）；解析模型输出的
  代码都要按「字段可能缺失」来写。

**Q：后续实验怎么引用这份注册表？**
`yaml.safe_load` 取 `cells`、按 `expect == "ok"` 过滤，逐格结果在 `tmp/inventory.json`；
格子增删只改这一份 YAML，下游实验自动跟上。

**Q：为什么温度 0 还要问两次？一次不行吗？**
一次只验证「服务活着」，两次才验证「输出可复现」。贪心解码理论上是确定性的，但批处理、
缓存、浮点归约顺序都可能让它变成「基本一致」——双问逐字比对把理论假设变成实测断言，
这是后续所有评测分数可复现的地基。
