# ⚙️ LLM 推理引擎开发 20 小项目学习清单 · Todo List（Mac 单机 · 从零造迷你 vLLM）

> 通过 20 个小项目（每项目 100-300 行代码）亲手把一个 LLM 推理引擎从零做出来：手写
> Transformer 前向 → 采样与 KV cache → 分页内存与连续批处理 → OpenAI 兼容服务 → 投机解码 → 过压测收官
> **已对齐约束**（未答项取推荐默认）：语言栈 **Python + PyTorch 全程**（nano-vLLM 同款路线）；
> 终局形态 **迷你 vLLM 服务引擎**；仅 MacBook（M5 Pro/64GB 实测）、免费零云依赖、模型走 ModelScope
> **串联机制**：完整系统型——全部项目共同生长为 `engine/` 下的自研引擎 **minivll**，
> 每阶段末 ⛓️ 集成点接线（项目 5、15），项目 20 🏁 终极串联
> 预计周期：8 周（每天 2-3 小时）

## 🏗️ 终极蓝图（项目 20 完成时的 minivll）

```
                     ┌────────────────────────────────────────────┐
 /v1/chat/completions│            🏁 minivll（自研引擎）            │
 (OpenAI SDK/SSE) ──▶│  AsyncEngine  asyncio 事件循环      [15]    │
                     │   └─ Scheduler  连续批处理/抢占      [13]    │
                     │        ├─ BlockManager 分页KV+CoW   [11-12] │
                     │        ├─ PrefixCache 前缀复用      [8]     │
                     │        └─ Speculator 投机解码       [16-17] │
                     │  ModelRunner  varlen 批前向         [14]    │
                     │   └─ Qwen3 前向（28 层手写）         [3-5]   │
                     │        ├─ 分块 attention            [9]     │
                     │        ├─ int8/int4 量化            [10]    │
                     │        └─ Sampler 采样链             [6]     │
                     │  Metrics  TTFT/TPOT/吞吐/命中率      [19]    │
                     └────────────────────────────────────────────┘
   [n] = 贡献该模块的项目编号；贯穿底座模型 Qwen3-0.6B（28 层 GQA 16Q/8KV、QK-Norm、SwiGLU、tied embedding）
```

## 🗺️ 知识地图

```
 手写前向(01-05)          解码核心(06-10)           内存与调度(11-15)         加速与收官(16-20)
 权重解剖→tokenizer→     采样链→KV cache→         PagedAttention→CoW→      投机解码×2→性能工程→
 算子三件套→GQA→         prefix复用→分块attn→      调度器→varlen批前向→      基准套件→🏁过压测
 ⛓️第一句话               量化                      ⛓️OpenAI API             引擎
```

## 🤖 AI 辅助提示词速查

| 场景 | 提示词 |
|:---|:---|
| **开始一个新项目** | `我要开始 LLM 推理引擎项目「[名称]」（自研包 minivll，PyTorch 2.14，Mac MPS，底座 Qwen3-0.6B，只依赖 torch/numpy，禁止 import transformers 做计算）。请给我完整代码约 [行数] 行，含验收断言。只输出代码。` |
| **logits 对不上** | `我的手写引擎与 HF transformers 输出的 logits 最大差 [数值]（精度 [fp32/bf16]），配置：[粘贴 config 与 shape]。请按 residual 流/RoPE/QK-Norm/GQA 顺序帮我定位差异。` |
| **MPS 算子报错** | `我在 MPS 后端遇到这个报错：[粘贴]。请给我最小复现 + 两种修复（MPS 等价写法 / CPU fallback 自动切换）。` |
| **性能不达预期** | `我的引擎 decode 单步 [X] ms（对比 llama-server [Y] ms），profile 数据：[粘贴]。请分析瓶颈在 kernel 还是调度，给优化优先级。` |

## 📊 总进度

进度：███████████████░░░░░░░ 15/20 (75%)

| 阶段 | 项目数 | 已完成 |
|:---|:---:|:---:|
| 第一阶段：手写 Transformer 前向 | 5 | 5 |
| 第二阶段：解码核心 | 5 | 5 |
| 第三阶段：内存与调度（vLLM 的灵魂） | 5 | 5 |
| 第四阶段：加速与收官 | 5 | 0 |
| **合计** | **20** | **15** |

---

## 🗂️ 第一阶段：手写 Transformer 前向（项目 1-5）

> **目标**：不 import transformers 做任何计算，纯 torch 把 Qwen3-0.6B 的前向亲手写出来，
> 并用 HF transformers 作为"标准答案"逐算子对齐——这是后面一切优化的地基。

### [x] 项目 1：解剖引擎地基——工程骨架与权重文件

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行 |
| **核心知识点** | safetensors 二进制格式、权重命名映射、fp32/fp16/bf16 精度、MPS 设备、config.json 字段 |
| **产出模块** | `engine/` 包骨架 + `minivll/weights.py`（header 解析 + 权重映射表） |
| **技术栈** | torch 2.14 MPS（✅ 实测可用）、ModelScope 下载（✅ inference 线已验证通道） |
| **验收标准** | ① 只读 header 不加载张量，打印全部权重名+shape，与 config.json 推算值 diff=0；② fp32/fp16/bf16 同算子三精度数值对比表产出并存档 |
| **⚠️ 风险** | Qwen3-0.6B 需下载 ~1.5GB（ModelScope 主通道，fallback hf-mirror，封装见 `scripts/load_resources.sh`） |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「工程骨架与权重文件」。请给我完整 Python 代码约 150 行：safetensors header 解析（不加载张量）、Qwen3-0.6B 权重名→模块路径映射表生成、config.json 字段解读、fp32/fp16/bf16 精度对比实验（MPS 后端）。附验收命令。只输出代码。`

**完成日期**：2026-10-11（`engine/01_weights_skeleton/`，实测 311 张量对账 diff=0，含 tied 冗余 lm_head 处理）
**踩坑记录**：modelscope ≥1.35 无 `__main__` 入口（已修 `scripts/load_resources.sh`）；MPS 不支持 float64（误差计算先搬回 CPU）；Qwen3-0.6B 与 4B 对 tied lm_head 的落盘行为不同（0.6B 冗余照存、4B 不存）

---

### [x] 项目 2：Tokenizer——BPE 原理与 Qwen 分词器

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | BPE 训练与合并表、byte-level 编码、特殊 token、chat template、词表 151936 |
| **产出模块** | `minivll/tokenizer.py`（自训 MiniBPE 教学版 + HF tokenizer 薄封装） |
| **验收标准** | ① 自训 BPE 在 1MB 中文语料训练后，全语料 encode→decode 逐字节还原；② HF 封装对 100 条中英混文本的 id 序列与 `AutoTokenizer` 输出完全一致；③ chat template 拼串与 `apply_chat_template` 逐字符一致 |
| **⚠️ 风险** | 不从零复刻 15 万词表 BPE（无教学增益）：原理用小语料自训验证，生产用 HF 封装——llama.cpp 同样是"转换而非重训"路线 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「Tokenizer」。请给我完整 Python 代码约 200 行：minbpe 风格 byte-level BPE（train/encode/decode），1MB 中文语料训练；再加 HF AutoTokenizer 薄封装类（encode/decode/apply_chat_template 三个方法）。附 roundtrip 与一致性验收断言。只输出代码。`

**完成日期**：2026-10-11（`engine/02_tokenizer_bpe/`，三验收全绿：1MB 语料 roundtrip 逐字节还原 / 封装 100 条 id 一致 / 模板 6 例逐字符一致）
**踩坑记录**：静态方法误按模块函数导入（ImportError）；重叠对 `aaa` 无脑全换会错位（按下标排序跳过相邻命中）；bincount 数组随 id 上限平方增长（用动态 base 控制）；Qwen3 config.vocab_size=151936 ≠ len(tokenizer)=151,669（267 是 embedding 对齐填充，两本账不能混用）

---

### [x] 项目 3：算子三件套——RMSNorm / RoPE / SwiGLU

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~180 行 |
| **核心知识点** | RMSNorm、RoPE（复数旋转视角）、SwiGLU 门控、QK-Norm（Qwen3 特有的 q/k RMSNorm）、数值容差 |
| **产出模块** | `minivll/layers.py` |
| **前置** | 项目 1 |
| **验收标准** | ① 三个算子加载 HF 同名权重后，输出与 transformers 对应模块 allclose（fp32 atol=1e-5）；② RoPE 的 prefill（2D 位置）与 decode（单步）两种调用形状结果一致 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「算子三件套」。请给我完整 Python 代码约 180 行：手写 RMSNorm、RoPE（支持 prefill 2D 与 decode 单步两种形状）、SwiGLU、QK-Norm；配一个用 transformers 加载 Qwen3-0.6B 对应模块做 allclose(atol=1e-5) 验证的测试脚本（transformers 仅作对照）。只输出代码。`

**完成日期**：2026-10-11（`engine/03_ops_trio/`，实测全部 0.000e+00：三算子与 transformers 逐位一致，RoPE prefill/decode 自洽）
**踩坑记录**：RMSNorm 的 mean(x²) 必须内部 fp32（bf16 丢方差，纪律写进 layers.py）；transformers 4.57 的 Qwen3MLP/Qwen3RotaryEmbedding 构造吃 config 对象、rotary_emb 的 position_ids 要 [batch, seq] 二维（inspect.signature 现查现用）；RoPE 频率表只有 head_dim/2 个（0,2,4..维共用）

---

### [x] 项目 4：GQA Attention 手写

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~180 行 |
| **核心知识点** | scaled dot-product、causal mask、GQA repeat_kv（16Q/8KV）、head_dim=128≠hidden/heads、SDPA 对照 |
| **产出模块** | `minivll/attention.py`（朴素全矩阵版） |
| **前置** | 项目 3 |
| **验收标准** | ① 固定输入下手写输出与 transformers eager 模式 attention allclose（fp32 atol=1e-4）；② 单测覆盖：Q 投影输出维度=16×128=2048 的 reshape 正确性（head_dim 独立于 hidden size 的坑） |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「GQA Attention 手写」。请给我完整 Python 代码约 180 行：naive 全矩阵 attention（含 causal mask、repeat_kv、QK-Norm 接入），显式处理 Qwen3 head_dim=128 与 hidden=1024 不整除的 reshape；配与 transformers eager attention 的 allclose 测试。只输出代码。`

**完成日期**：2026-10-11（`engine/04_gqa_attention/`，实测：prefill vs HF eager 逐位 0.000e+00，decode 单步自洽 ~1e-5，reshape 单测全过）
**踩坑记录**：transformers 4.57.6 起（含本机 5.17.0）Qwen3Attention 构造吃 config 对象、_attn_implementation 要显式设 eager（否则 SDPA 内核非同算式）；GQA 分组必须 repeat_interleave（相邻共享），用 repeat 会换搭档；带 KV 过去时 causal 边界要对齐全局位置而非块内下标；解包笔误 `d, ok = f(), None` 直接 TypeError

---

### [x] ⛓️ 项目 5：完整前向与第一句话

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | 28 层块组装、residual 流、tied embedding、safetensors 加载、greedy 解码循环 |
| **产出模块** | `minivll/model.py`（Qwen3ForCausalLM 手写版）+ `minivll/generate_cli.py` |
| **前置** | 项目 1-4 |
| **验收标准** | ① `python -m minivll.generate_cli --prompt "你好"` 吐出通顺中文；② 同 prompt 下手写引擎与 HF transformers 的 logits max_abs_diff < 1e-3（bf16），greedy 前 100 token 序列完全一致 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「完整前向与第一句话」。请给我完整 Python 代码约 250 行：把 weights/layers/tokenizer/attention 组装成 Qwen3ForCausalLM 手写版（28 层、tied embedding、residual 流），加载 safetensors，实现 greedy 生成 CLI；配与 HF transformers 的 logits diff 和 token 序列一致性断言。只输出代码。`

**完成日期**：2026-10-12（`engine/05_first_forward/`，实测：bf16 logits 0.000e+00、强制 100 token 逐位一致、CLI「你好！有什么可以帮助你的吗？」）
**踩坑记录**：chat 模板漏 add_generation_prompt 时两侧同错、对照仍绿（须与官方路径比对才暴露）；bf16 逐位一致要求与 HF「同形同序」（3D/4D 布局 + F.linear，2D/einsum 内核累积顺序不同）；HF 5.17 的 RoPE 把 cos/sin 收到输入 dtype；min_new_tokens 语义是「禁 eos 再 argmax」而非「取了再无视」；MPS 对 fp32/bf16 混算严格报错（CPU 静默提升）

---

## 🗂️ 第二阶段：解码核心（项目 6-10）

> **目标**：让生成「准」（采样链）、「快」（KV cache 与前缀复用）、「小」（量化），
> 并理解 FlashAttention 的省内存本质——inference 线测过的行为，这里全部亲手实现。

### [x] 项目 6：采样器全家桶

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~180 行 |
| **核心知识点** | temperature、top-k、top-p、min-p、repetition penalty、logit 处理器链、可复现种子 |
| **产出模块** | `minivll/sampler.py` |
| **前置** | 项目 5 |
| **验收标准** | ① 固定种子同参数连跑 3 遍 token 序列完全一致；② 构造已知分布的单测验证 min-p 只保留 prob ≥ min_p×top1 的 token；③ top_p→0 退化为 greedy |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「采样器全家桶」。请给我完整 Python 代码约 180 行：logit 处理器链式架构（temperature/top-k/top-p/min-p/repetition penalty 可组合、顺序正确），种子可复现；配三个单元断言（min-p 行为、top-p 退化 greedy、复现性）。只输出代码。`

**完成日期**：2026-10-12（`engine/06_sampler/`，八项断言全绿：min-p/top-p/penalty 单测、退化贪心、合成+端到端 3 遍复现、采样≠贪心）
**踩坑记录**：复现①a 三遍复用同一 Sampler（随机流状态递进，序列本就该不同）——可复现语义是「同种子 + 全新实例」；penalty 单测选中 logit=0.0 的 token，断言空转通过（要构造能让公式产生可见变化的输入）；multinomial 随机流绑定设备（MPS/CPU 是两条流，复现须注明设备口径）

---

### [x] 项目 7：KV Cache v1 与生成循环

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **产出模块** | `minivll/cache.py`（朴素追加式）+ `minivll/generate.py`（prefill/decode 分离 + stop 条件 + 计时） |
| **核心知识点** | 逐层 KV 追加、prefill/decode 两阶段、attention mask 演化、TTFT/tokens/s 计时 |
| **前置** | 项目 5、6 |
| **验收标准** | ① 512 token 生成：有 cache 总耗时 ≤ 无 cache 全量重算版的 1/5；② 两者 greedy 输出 token 序列一致；③ 基线卡（MPS/CPU 双后端、prefill/decode 分离计时）落盘 `results/` |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「KV Cache v1 与生成循环」。请给我完整 Python 代码约 250 行：逐层追加式 KVCache、prefill/decode 分离路径、stop 条件与 max_tokens、TTFT 与 tokens/s 计时；配「有 cache ≤ 1/5 无 cache 耗时」与「输出 token 级一致」两个断言及基线卡输出。只输出代码。`

**完成日期**：2026-10-12（`engine/07_kv_cache/`，实测：fp32 两路贪心逐位一致、CPU 收益比 8.5%（≤20% 达标）、GPU 51.3%（诚实口径）、112 KB/token）
**踩坑记录**：KVCache.update 让再 cat 一次=缓存每步翻倍（拼接单点职责必须在 Attention）；bf16 下有/无缓存两路会在近平局翻转 argmax（第 45 步实测）——一致性断言放 fp32、计时放 bf16；MPS 首调内核编译把 TTFT 抬到 691ms（先预热）；KV 内存账首版把 bf16 当 4 字节算出 224 KB，实测 112 KB；GPU 上 prefill 并行使重算只慢 ~2×，1/5 是 CPU 世界结论

---

### [x] 项目 8：Prefix KV 复用

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~150 行 |
| **核心知识点** | 前缀精确匹配、KV 拼接续算、TTFT 优化、命中率统计 |
| **产出模块** | `minivll/prefix_cache.py` |
| **前置** | 项目 7 |
| **验收标准** | ① 相同 1K-token system prompt 二次请求 TTFT 降幅 ≥50%（实测记录）；② 命中/未命中两条路径的 greedy 输出一致 |
| **⚠️ 风险** | 本项目是 token 级精确匹配的朴素版；块级共享留给项目 12 的 CoW，不要提前实现 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「Prefix KV 复用」。请给我完整 Python 代码约 150 行：基于前缀 token 序列精确匹配的 KV 复用（命中则只算剩余部分），命中率统计；配 TTFT 降幅 ≥50% 与输出一致性断言的测试脚本。只输出代码。`

**完成日期**：2026-10-12（`engine/08_prefix_cache/`，实测：TTFT 降幅中位 76.3%（3 轮 74-80%）、fp32 命中/未命中逐位一致、真 miss 正确回退）
**踩坑记录**：缓存切片是非连续 view，MPS 的 cat 走慢路径（17-token 前向 181ms→.contiguous() 后 39ms，降幅 29%→78%）；单次计时抖动击穿断言（同代码 40%↔78%）——改 3 轮中位数；「无关请求」场景设计错（共享 SYS 就该命中，真 miss 要无 system prompt）；报告表格数据混轮（A 行命中列误用演示轮）

---

### [x] 项目 9：分块 Attention（FlashAttention 思想）

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | online softmax、分块 tiling、峰值内存、数值等价性 |
| **产出模块** | `minivll/flash_attn.py`（教学版） |
| **前置** | 项目 4、7 |
| **验收标准** | ① 8K 上下文下手写分块版峰值内存 < 朴素全矩阵版 1/3（实测记录）；② 输出与朴素版 allclose（fp32 atol=1e-4）；③ 与 `torch.nn.functional.scaled_dot_product_attention` 的延迟对照表产出 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「分块 Attention」。请给我完整 Python 代码约 200 行：online softmax 分块 attention 教学实现（Q/K/V 沿序列维分块、逐块更新 running max/sum），内存峰值测量；配 8K 上下文「峰值内存 <1/3 朴素版」与 allclose 断言、SDPA 延迟对照。只输出代码。`

**完成日期**：2026-10-12（`engine/09_flash_attn/`，实测：8K 峰值 8.66 GB→344 MB（朴素版 4.0%，阈值 <1/3）、与朴素版 allclose 差异 ~5e-07、SDPA 延迟对照表产出）
**踩坑记录**：MPS 无峰值内存接口——用 torch profiler 事件时间线按时间序累积 `self_cpu_memory_usage` 取最大（先小规模探针验证比例再上 8K）；口算「块占比 12.5%」实测 4.0%——profiler 把输入/临时块/第二份 softmax 巨物一并计入，实测是唯一可信口径；`exp(m − m_new)` 首块置零靠 m=-inf 初始化的数学巧合而非特判代码，改初始化必须重推

---

### [x] 项目 10：Weight-only 量化

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | per-channel 对称 int8、group-wise int4（g=128）、scale/zero-point、反量化前向、质量-体积-速度三角 |
| **产出模块** | `minivll/quantize.py` + 量化权重导出脚本 |
| **前置** | 项目 5 |
| **验收标准** | ① int8 权重文件 ≤ 原始 safetensors 的 55%、int4 ≤ 30%（du 实测）；② int8 下 20 条固定 prompt 的 greedy 输出与 fp 版 top-1 重合率 ≥90%；③ decode 速度变化实测入表 |
| **⚠️ 风险** | 反量化 on-the-fly 在 MPS 上未必比 fp16 快（内存受限场景才受益）——如实记录，不追求"量化必加速"结论 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「Weight-only 量化」。请给我完整 Python 代码约 250 行：per-channel 对称 int8 与 group-wise int4（g=128）量化器、量化权重导出（safetensors 自定义 dtype 字段）、反量化前向接入 minivll/model.py；配体积比例、top-1 重合率 ≥90%、速度表三个验收。只输出代码。`

**完成日期**：2026-10-12（`engine/10_quantize/`，实测：int8 29.4%/int4 20.5% 体积、单步 top-1 一致率 95.9%（≥90% 达标）、即时反量化 2.64× 慢（诚实））
**踩坑记录**：端到端 greedy 重合率 55% 误判失败——贪心链式放大（一步翻转整段报废），改双口径（teacher-forced 单步一致率断言 + 序列重合率参考）；tied lm_head 量化噪声直入 15 万维 logits——排除 embed 后单步一致率 55%→95.9%（工业惯例同款）；1D 权重名含点号，用后缀 .q/.qp/.s/.qs 判断而非名字含点

---

## 🗂️ 第三阶段：内存与调度——vLLM 的灵魂（项目 11-15）

> **目标**：从"一次服务一个请求"升级到"批量服务一堆请求"：PagedAttention 分页内存、
> 写时复制共享、连续批处理调度、变长批前向，最终把自己包装成 OpenAI 兼容服务。

### [x] ⛓️ 项目 11：PagedAttention——BlockManager

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **核心知识点** | block table 逻辑-物理映射、物理块池、分配/释放、按块 gather 的 attention、显存碎片 |
| **产出模块** | `minivll/block_manager.py` + attention 分页改造 |
| **前置** | 项目 7 |
| **验收标准** | ① 分配/释放 10,000 次压测后空闲块数守恒（无泄漏）；② 分页 cache 与朴素 cache 的 greedy 输出 token 级一致；③ 单测覆盖逻辑块非连续排列时 attention 结果正确 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「PagedAttention BlockManager」。请给我完整 Python 代码约 300 行：block_size=16 的物理块池、block table 逻辑-物理映射、分配/释放/free 列表、按 block table gather KV 的 attention 改造；配 1 万次分配释放守恒、与朴素 cache 输出一致两个断言。只输出代码。`

**完成日期**：2026-10-12（`engine/11_paged_attention/`，实测：万次压测守恒、乱序布局 gather torch.equal、分页 vs 朴素 greedy 64 token 级一致、reset 256/256 归还）
**踩坑记录**：跨层共享一个 written 长度——第 0 层 update 后其余 27 层被卫语句整层吞掉（乱码而形状正常）；get 未截断未写槽位——seq_len 每步 +16、块数暴涨；K/V 共池——v 覆盖 k；update 契约要求传「含历史全量」（单测传单步会被静默吞，走真实调用路径才有效）

---

### [x] 项目 12：写时复制与前缀共享

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | 引用计数、copy-on-write、跨序列共享物理块、内存节省量化（RadixAttention 思想的块级简化版） |
| **产出模块** | `minivll/block_manager.py` v2（ref_count + CoW） |
| **前置** | 项目 11、8 |
| **验收标准** | ① 8 个共享 512-token 前缀的并发请求，物理块占用 < 独立分配的 60%（实测记录）；② 分叉后各自生成路径的输出与独立 cache 版一致 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「写时复制与前缀共享」。请给我完整 Python 代码约 200 行：在 BlockManager 上加引用计数、跨序列共享块、分叉时 copy-on-write；配 8 请求共享前缀「物理块 <60% 独立分配」与输出一致性断言、内存节省报告输出。只输出代码。`

**完成日期**：2026-10-12（`engine/12_cow_prefix/`，实测：共享 1288 块 vs 独立 7952 块 = 16.2%（省 83.8%）、CoW 196 次、父缓存快照逐位不变、fp32 三子逐位一致）
**踩坑记录**：裸 SYS ids 不是 chat prompt 的前缀（父必须存完整请求，子 truncate 到公共前缀）；独立反事实按跨层口径（Σ每请求块数 × 28 层），单层口径会得出「共享更费」的荒谬结论；前缀取非 16 倍数逼出 CoW（满块对齐会静默跳过）；exp11 的 free_block 语义演进为 release（引用计数），压测回归守恒

---

### [x] 项目 13：Continuous Batch Scheduler

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **核心知识点** | continuous batching、请求生命周期、prefill/decode 调度策略、抢占与 recompute 恢复、公平性 |
| **产出模块** | `minivll/scheduler.py` |
| **前置** | 项目 12 |
| **验收标准** | ① 50 个泊松到达的模拟请求全部完成、无死锁，最老请求等待时间不超过阈值（防饿死断言）；② 批大小随时间变化的并发度时间线图产出落盘 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「Continuous Batch Scheduler」。请给我完整 Python 代码约 300 行：请求队列（到达时间交错模拟）、每步调度（先 prefill 后 decode、块不够时抢占最年轻请求并 recompute）、批时间线记录；配 50 请求全部完成、无饿死、时间线图三个验收。只输出代码。`

**完成日期**：2026-10-12（`engine/13_scheduler/`，实测：50 泊松请求 887 步全部完成无死锁、最长等待 111 步（防饿死阈值 800 内）、抢占 1666 次、120 块池无泄漏、时间线图落盘）
**踩坑记录**：decode 押后自己在 `for req in self.running` 里 remove——后续元素被跳过（构建 still 新列表循环后整体替换）；同批准入挤爆池——准入检查看的是准入前空闲数，reserved 累计预留修复；prefill 中途 MemoryError 时缓存半写不能续写——必须整缓存 reset 重来；MockModel 不加载模型也要走公共脚手架（PYTHONPATH 漏 export 直接 ModuleNotFoundError）

---

### [x] 项目 14：Varlen 批前向

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | padding-free 变长批、block-tables 驱动的批 attention、批 decode 单步、吞吐公式 |
| **产出模块** | `minivll/model_runner.py` |
| **前置** | 项目 11、13 |
| **验收标准** | ① 8 条不同长度序列的批前向输出与逐条前向 allclose（fp32 atol=1e-4）；② 批 8 的 decode 单步耗时 < 8× 单序列耗时的 50%（批吞吐 ≥2×，实测记录） |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「Varlen 批前向」。请给我完整 Python 代码约 250 行：ModelRunner 把多个请求的 KV 按 block table 拼成批（padding-free），一次 forward 完成多请求 decode；配批输出与逐条 allclose、批 8 单步耗时 <50% 串行两个断言。只输出代码。`

**完成日期**：2026-10-21（`engine/14_varlen_batch/`，实测：批 8 decode 耗时 10.8%（阈值 <50%）、fp32 批/逐条 teacher-forced 48/48 argmax 一致、跨形状 bf16 噪声地板 ~1e-4（同形同序纪律的跨形状推广））
**踩坑记录**：`logits[0, b, -1]` 在 decode 形状下取到标量——argmax 恒 0（数值 diff 仅 8e-05 与全错并存，说明错在提取不在计算；凡 argmax 恒定先查索引维度）；批 attention 的 keys 漏掉各请求新 token 自己——自注意力因果包含自身，输出全错；GQA 拼接 K/V 是 8 头，与 16 头 q 前须 repeat_kv 补齐；teacher-forced 每行只喂最后一个 token（整个嵌套列表传下去形状语义双错）；MPS 计时前先预热（首调内核编译慢一个量级）

---

### [x] ⛓️ 项目 15：AsyncEngine 与 OpenAI API 服务

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **核心知识点** | asyncio 事件循环、流式 SSE、OpenAI 兼容协议、/v1/chat/completions、/v1/completions、/v1/models |
| **产出模块** | `minivll/engine.py` + `minivll/api_server.py` |
| **前置** | 项目 13、14 |
| **验收标准** | ① `openai` Python SDK 与 curl 流式各 4 路并发全部成功；② 同 prompt 流式拼接输出与一次性输出 token 级一致；③ `/v1/models` 返回合法模型对象 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「AsyncEngine 与 OpenAI API」。请给我完整 Python 代码约 300 行：asyncio 引擎（submit/abort/流式迭代）、FastAPI 实现 /v1/chat/completions（stream=true 走 SSE）与 /v1/completions、/v1/models；配 openai SDK 4 并发与流式拼接一致性断言。只输出代码。`

**完成日期**：2026-10-21（`engine/15_async_api/`，产出 `minivll/async_engine.py` + `minivll/api_server.py`。实测四断言全绿：①openai SDK 4 路并发流式 4/4；②服务空闲独占口径流式拼接==非流式 4/4 逐字符一致；③curl SSE 裸协议 data:/[DONE] 合规；④并发 4 路总耗时 37%（阈值 <75%）。/v1/models 端点返回合法模型对象；/v1/completions 未做——诚实边界）
**踩坑记录**：把 Generation 列表当 caches 传给 decode_batch_logits——引擎任务抛 AttributeError 后 asyncio 静默死亡（异常不打印直到被 await），请求永久挂起（传 [g.cache...] + _loop 加 traceback 兜底）；遗留服务进程占 8321——新服务绑定失败、请求打到旧代码，health 照样 ok 掩盖一切（lsof 排查；sh 已加 free_port 护栏）；hold-one-token 之前的三连错——按字符长度切增量丢字「可」→「�能」→ 只查替换符结尾不够 → 尾块守卫 + 收尾 flush；sse 闭包引用 startup 才赋值的 tok——nonlocal 时序防御

---

## 🗂️ 第四阶段：加速与收官（项目 16-20）

> **目标**：让引擎更快（两种投机解码、算子融合、prefill chunking）、更可观测（指标与压测套件），
> 最后全特性集成过压测，并与 nano-vLLM 源码对照复盘——知道自己做出了什么、还差什么。

### [ ] 项目 16：Prompt Lookup 投机解码

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行 |
| **核心知识点** | n-gram 起草（从 prompt 复制）、验证循环、接受率、贪心下输出等价性 |
| **产出模块** | `minivll/speculator.py`（lookup 模式） |
| **前置** | 项目 7 |
| **验收标准** | ① 代码类/重复文本输入加速比 ≥1.5×（实测记录）；② greedy 模式下输出 token 序列与无投机完全一致（等价性断言） |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「Prompt Lookup 投机解码」。请给我完整 Python 代码约 200 行：n-gram 匹配 prompt 起草 k 个候选、单次前向并行验证、接受率统计；配代码类输入加速比 ≥1.5× 与 greedy 输出等价两个断言。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 17：草稿模型投机解码

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | draft/verify 双模型、链式草案、贪婪与采样验证、EAGLE-3/MTP 为什么强（2025-2026 主流，阅读笔记） |
| **产出模块** | `minivll/speculator.py` draft 模式 |
| **前置** | 项目 16 |
| **技术栈** | Qwen3-0.6B 起草 + Qwen3-4B-Instruct-2507 验证（✅ 4B 已在 ModelScope 缓存，直接复用） |
| **验收标准** | ① QA 类 10 条 prompt 平均加速比 ≥1.2×（实测）；② 平均接受长度随草案深度变化的曲线图产出 |
| **⚠️ 风险** | 草稿与目标必须同 tokenizer——同族 Qwen3 无此问题；4B 目标需 ~8GB 内存（64GB 充裕） |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「草稿模型投机解码」。请给我完整 Python 代码约 250 行：Qwen3-0.6B 起草 k 个 token、Qwen3-4B 单次前向并行验证、贪婪+采样两种验证、接受长度统计；配 QA 输入加速比 ≥1.2× 断言与接受长度曲线输出。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 18：性能工程——融合与图捕获

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~250 行 |
| **核心知识点** | QKV 合并投影、算子融合（RMSNorm+RoPE）、torch.compile 在 MPS 的现状、prefill chunking |
| **产出模块** | `minivll/model.py` 优化版 + 优化对比报告 |
| **前置** | 项目 15 |
| **验收标准** | ① decode 单步延迟相对项目 15 基线提升 ≥15%（实测表）；② 融合前后输出 allclose；③ 报告含每项优化独立开关的前后数据 |
| **⚠️ 风险** | torch.compile 对 MPS 后端支持不全——能编的图记录下来，编不了的回退手写融合，不硬磕 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「性能工程」。请给我完整 Python 代码约 250 行：QKV 合并投影、RMSNorm+RoPE 融合算子、prefill chunking（每块 512 token）三个独立开关的优化版前向，decode 单步计时对比；配提速 ≥15%、数值 allclose、逐项数据表三个验收。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 项目 19：可观测性与基准套件

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~300 行 |
| **核心知识点** | TTFT/TPOT/吞吐/缓存命中率/抢占次数指标、/metrics 端点、并发压测器、报告生成 |
| **产出模块** | `minivll/metrics.py` + `bench/`（压测器 + 报告生成器） |
| **前置** | 项目 15 |
| **验收标准** | ① 一条命令产出完整 markdown 报告（4 项指标 × 1/2/4/8 并发），落盘 `results/`；② 同参数下 minivll 与 llama-server 的对照表 4 项指标齐全 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「可观测性与基准套件」。请给我完整 Python 代码约 300 行：metrics 收集器（TTFT/TPOT/吞吐/命中率/抢占数）挂到 /metrics 端点，异步压测器（并发梯度 × 长短 prompt 混合），markdown 报告生成（含 minivll vs llama-server 对照位）；配一键跑通出报告的验收。只输出代码。`

**完成日期**：________
**踩坑记录**：________

---

### [ ] 🏁 项目 20：过压测的迷你 vLLM + 引擎实验档案

| 项目信息 | 详情 |
|:---|:---|
| **行数** | ~200 行（集成收尾）+ 档案文档 |
| **核心知识点** | 全特性集成、负载测试、容量规划、与 nano-vLLM 对照复盘、前沿差距（MLA/MoE/TP/CUDA graph） |
| **产出模块** | 完整 `minivll` + 《引擎实验档案》（`results/`） |
| **前置** | 项目 1-19 |
| **验收标准** | ① 1-8 并发梯度 × 长短 prompt 混合共 500 请求 0 失败，p99 TTFT/TPOT/吞吐三数入档；② 与 nano-vLLM 源码对照复盘文档 ≥10 条差异分析（如无 TP、无 CUDA graph、无 chunked prefill 生产级实现、无 MLA/MoE——每条注明对方怎么做） |
| **⚠️ 风险** | 选做深化：想继续冲单机性能可读 BaseRT（arXiv 2026-07，绕过 MLX 直接写原生 Metal 的推理运行时），与 infra 线 Metal 项目 1-5 联动 |

**🤖 开始提示词**：
> `我要开始 LLM 推理引擎项目「过压测的迷你 vLLM 收官」。请帮我：① 把 minivll 全特性（分页+CoW+连续批处理+投机+prefix cache+API+metrics）集成联调；② 写 500 请求压测脚本（1-8 并发、长短混合、0 失败断言、p99 统计）；③ 给出与 nano-vLLM 源码的对照复盘文档骨架（≥10 条差异分析）。只输出代码与文档。`

**完成日期**：________
**踩坑记录**：________

---

## 📅 周计划

| 周次 | 内容 | 项目数 |
|:---|:---|:---:|
| **第 1 周** | 项目 1-3（骨架/权重、tokenizer、算子三件套） | 3 |
| **第 2 周** | 项目 4-5（GQA attention、⛓️ 完整前向第一句话） | 2 |
| **第 3 周** | 项目 6-8（采样链、KV cache、prefix 复用） | 3 |
| **第 4 周** | 项目 9-10（分块 attention、量化） | 2 |
| **第 5 周** | 项目 11-12（⛓️ PagedAttention、CoW 共享） | 2 |
| **第 6 周** | 项目 13-14（调度器、varlen 批前向） | 2 |
| **第 7 周** | 项目 15-17（⛓️ API 服务、投机解码 ×2） | 3 |
| **第 8 周** | 项目 18-20（性能工程、基准套件、🏁 收官压测） | 3 |

## 🏆 里程碑

- [x] **完成项目 1-5** → 「手写前向派」：不依赖 transformers 计算，纯 torch 跑通 Qwen3 生成第一句话
- [x] **完成项目 6-10** → 「解码内核派」：采样/缓存/复用/量化四大件全部自己实现
- [x] **完成项目 11-15** → 「迷你引擎派」：自己的引擎能被 OpenAI SDK 当作后端调用
- [ ] **全部完成** → 「造引擎的人」：过 500 请求压测的自研引擎 + 与 nano-vLLM 对照复盘档案

## 📝 每日日志

| 日期 | 项目 | 耗时 | 收获 | 踩坑 |
|:---|:---|:---:|:---|:---|
| | | | | |

## 🔧 环境配置

```bash
# 0. 已就绪（2026-10-11 实测）
#    Apple M5 Pro / 64GB 统一内存
#    ~/venvs/llmlab：python 3.12 + torch 2.14.0（MPS ✅）
#    llama-server（brew）/ ollama —— 项目 19/20 的性能对照组
#    Qwen3-4B-Instruct-2507（HF safetensors）已在 ModelScope 缓存 → 项目 17 直接复用

# 1. 需补装（llmlab venv 内，一次性）
source ~/venvs/llmlab/bin/activate
uv pip install fastapi uvicorn openai transformers
#    transformers 仅用于：对照验证（项目 3-5）、tokenizer 封装（项目 2）——引擎本体不 import 它做计算

# 2. 模型下载（国内 ModelScope 主通道，封装已有）
source scripts/load_resources.sh && ensure_modelscope_model "Qwen/Qwen3-0.6B"

# 3. 每项目开工前自检
python -c "import torch; assert torch.backends.mps.is_available(), 'MPS 不可用'"
```

## ⚠️ 与已有清单的关系

| 已有清单 | 关系 |
|:---|:---|
| `docs/llm_inference.md`（推理服务 13 项，✅ 全部完成） | **互补视角**：那条线是"用现成引擎"（llama.cpp/MLX），本清单是"造引擎"。概念闭环——实验 03 采样 / 09 KV cache / 11 投机解码在那边是**实测行为**，在本清单项目 6-7 / 16-17 是**亲手实现**；实验 04 基线卡与 10 并发压测方法直接复用为项目 19/20 的对照组 |
| `docs/llm_infra.md`（AI Infra 20 项，10/20） | **部分衔接**：infra 线项目 1-5 用 mlx.core 写 Metal kernel（vector_add/reduction/GEMM），是本清单性能深化的姊妹视角（那边写 kernel、这边搭架构）；K8s 部分（项目 6-10）与本清单无关。选做联动见项目 20 |
| `docs/llm_finetune.md`（微调 8 项） | **无重叠**：一条管权重怎么来，一条管权重怎么跑 |

## 📚 来源（2026-10 联网调研）

- [nano-vllm（GeeeekExplorer）](https://github.com/GeeeekExplorer/nano-vllm)——15k+ stars 的轻量 vLLM 复刻，本清单第三阶段架构的主要参照（PagedAttention/连续批处理/调度器）
- [Deep Dive into Efficient LLM Inference with nano-vLLM](https://cefboud.com)——nano-vLLM 逐模块深读（2026-04）
- [llama2.c（karpathy）](https://github.com/karpathy/llama2.c)——单文件 C 推理引擎教学经典，本项目第一阶段的"极简精神"来源
- [minbpe（karpathy）](https://github.com/karpathy/minbpe)——项目 2 自训 BPE 的蓝本
- [Easy, Fast, and Cheap LLM Serving with PagedAttention（vLLM 官方博客）](https://blog.vllm.ai/2023/06/20/vllm.html)——项目 11-12 的论文级背景
- [vAttention: Dynamic Memory Management for Serving LLMs（arXiv）](https://arxiv.org/abs/2403.19738)——分页内存的后续演进，复盘时对照
- [vLLM Speculative Decoding 官方文档](https://docs.vllm.ai)——项目 16-17 的工程参照（EAGLE-3 已是 2025-2026 两大引擎的标配）
- BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal（arXiv 2026-07，检索关键词 BaseRT Metal）——Mac 原生 Metal 深化路线的选读
