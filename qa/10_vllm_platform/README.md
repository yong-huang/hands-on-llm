# 10 · vLLM 平台插件架构与无卡 CI：新芯片怎么接进来，测试怎么在没 GPU 的地方跑

> JD 要求「熟悉 vLLM / PyTorch 的插件机制，能接入新硬件」；测试开发的现实是有卡机器少而贵。
> 本篇两件事：读 vLLM 源码回答「一个新后端要提供什么」，再用一个无卡容器证明「74 条用例在没有
> MLX / torch / GPU 的环境里全绿」。读完能回答：新平台接入的测试面有多大、哪些用例必须下放到无卡 CI。

## Background

vLLM 把「硬件差异」收敛在一个 Platform 抽象后面：引擎其余部分不写 `if cuda`。接入新芯片 =
实现一个 Platform 子类 + 一个 Worker + attention backend，再用 setuptools 的 entry point 注册。

这也是几乎所有推理引擎的共同结构——学会读 vLLM 的接缝，就学会了给任何推理栈写接入测试。

有卡机器是稀缺资源：CI 里大多数提交不该碰 GPU。做法是把用例分层——纯逻辑标 `nocard` 在
容器跑；需要真加速器的标 `gpu` 在宿主机跑，没装 MLX 时整文件 `importorskip`（跳过而不是报错）。

## What

- **vLLM 源码笔记**（本篇 How It Works 一节，从 vLLM main 分支源码提取），要点：

  entry point 组名 `vllm.platform_plugins`；内置插件表 `{tpu, cuda, rocm, xpu, cpu}`。

  `resolve_current_platform_cls_qualname()` 的规则：OOT（out-of-tree）插件最多激活 1 个，
  多个直接 `RuntimeError`；内置插件探测失败只 debug 级日志。

  Platform 接口的职责面：`supported_dtypes`、`get_attn_backend_cls`、`check_and_update_config`、
  `get_device_total_memory`、`verify_quantization`、`is_pin_memory_available`……

  每个都是新芯片可能说谎的地方（见测试点清单）。

  WorkerBase 的方法链：`init_device → load_model → compile_or_warm_up_model → execute_model →
  sample_tokens`——冒烟测试照这条链排。

  `vllm bench serve` 的指标键 `median_ttft_ms / median_tpot_ms / median_itl_ms / p99_*`，
  TPOT = `latency_minus_ttft / (output_len − 1)`——与项目 05 的口径一致，数据可互比。

  EngineArgs 关键字段：`max_model_len`、`gpu_memory_utilization`、`max_num_seqs`、
  `enable_prefix_caching`、`kv_cache_dtype`、`enforce_eager`、`block_size`。

- **本地后端抽象** `framework/platform.py`：`detect()` 按 mlx → mps → cpu 回退；构造函数懒加载
  （没装 MLX 的机器上构造不炸）；`probe_bf16()` 真算一次才认这个精度。

- **无卡 CI**：`Dockerfile.nocard`（python:3.12-slim，只有 pytest/numpy/httpx/fastapi）+
  `tests/test_nocard/` 51 条用例 + 容器实测 **74 通过 / 0 失败 / 4 跳过**
  （`results/stackqa_10_nocard_card.md`）。

## When to Use

- 给新芯片 / 新 runtime 写接入测试计划：先抄 Platform 职责面列测试点，再排有卡/无卡。
- 团队 CI 资源紧张：把本篇的 marker 分层抄过去，无卡容器 90 秒跑完 74 条。
- 评审厂商「已适配 vLLM」的声明：对照测试点清单逐条问，缺一条就是一个未验证的接缝。

## Quick Start

```bash
cd qa
docker build -f 10_vllm_platform/Dockerfile.nocard -t qa-nocard . \
  --build-arg HTTP_PROXY=http://host.docker.internal:7890 --build-arg HTTPS_PROXY=http://host.docker.internal:7890
docker run --rm -v "$PWD/10_vllm_platform/tmp:/out" qa-nocard        # 容器内 74 绿，JUnit 落 /out
PYTHONPATH=. python 10_vllm_platform/nocard_card.py 10_vllm_platform/tmp/junit.xml \
  --out results/stackqa_10_nocard_card.md --backend-file 10_vllm_platform/tmp/backend.txt
```

宿主机分层跑：`pytest tests -m nocard`（快）与 `pytest tests -m "not slow and not nocard"`（有卡矩阵）。

## How It Works

### 接入一个新平台，vLLM 要求什么（源码结论）

一个 entry point 就够了：

```python
# pyproject.toml
[project.entry-points."vllm.platform_plugins"]
my_npu = "my_npu.plugin:register"

# register() 返回 Platform 子类的 qualname 字符串；探测不到硬件就返回 None
```

引擎启动时逐个调用注册函数，探测成功的插件就是当前平台；`VLLM_TARGET_DEVICE=cpu` 之类的
显式指定优先于自动探测。Platform 子类按接口职责回答引擎的问题：支持哪些 dtype、用哪个 attention backend、显存多少、
pin memory 有没有、量化方式认不认。

每个回答都对应一类测试。

### 新平台接入的测试点清单（22 条，按接缝排）

| # | 测试点 | 抓什么谎 |
|:--|:---|:---|
| 1 | `available()` 探测：无硬件时返回 False 且不抛异常 | 装了驱动但没权限 / 驱动版本不匹配 |
| 2 | `supported_dtypes`：声称的 dtype 真算一遍（`probe_bf16` 式） | 声称 bf16 实际静默降级 fp16 |
| 3 | fp16 / bf16 矩阵乘与 CPU fp64 对拍（项目 02 矩阵） | 精度承诺 |
| 4 | 算子级容差标定（项目 03 的 lognormal 3σ） | 容差表拍脑袋 |
| 5 | 逐层对拍定位（项目 04）接入新后端 | 缺陷定位流程在新栈上可跑 |
| 6 | `get_device_total_memory` 与实测一致 | KV cache 预算虚高 → OOM |
| 7 | `gpu_memory_utilization` 边界：0.9 / 0.95 / 超卖 | 显存挤占崩溃 |
| 8 | `max_model_len` 上限：ISL+OSL=声称值时成功，+1 明确报错 | 长度截断静默发生 |
| 9 | `max_num_seqs` 并发上限：达到上限不崩、超出的排队 | 调度器越界 |
| 10 | `enable_prefix_caching` 开关：同前缀第二次 TTFT 显著低，关掉后消失 | 缓存假命中 |
| 11 | `kv_cache_dtype` fp8 / fp16：输出分布对比 | KV 量化精度谎言 |
| 12 | `enforce_eager` 开与关：结果一致、性能有差 | 图编译改变数值 |
| 13 | `block_size` 变化：吞吐与内存的权衡符合声明 | paged attention 实现 |
| 14 | `verify_quantization`：不支持的量化方式启动即报错 | 静默用别的量化跑 |
| 15 | Worker 生命链冒烟：init_device → load_model → warm_up → execute → sample | 初始化顺序依赖 |
| 16 | load_model 加载错误权重：明确报错不挂死 | 权重映射表 |
| 17 | 服务起来后 `/v1/models` 的 model id 与请求一致 | 路由错位 |
| 18 | 并发阶梯（项目 05 矩阵）在新后端重跑 | 接入层 backlog / 吞吐声明 |
| 19 | 流式 / 非流式一致性：同一 prompt 文本一致（温度 0） | 采样路径分叉 |
| 20 | 长稳缩时版（项目 08，1 小时）+ RSS 斜率 | 新后端的内存泄漏 |
| 21 | 平台探测互斥：两个 OOT 插件同时激活必须 RuntimeError | 抢占式注册 |
| 22 | 无卡环境：`-m nocard` 全绿，有卡用例是 skip 不是 error | CI 分层不被破坏 |

### 无卡 CI 在容器里抓到的三个真问题（都在本仓库修掉）

1. **急切 import**：Platform 构造函数里 `import mlx`，没装 MLX 的容器直接炸，`available()`
   根本没机会说"不"——改成懒加载属性。
2. **工具缺席**：容器没有 `ps` / `lsof`，`rss_mb` 抛 FileNotFoundError——按"取不到记 NaN /
   -1"的约定兜住，绝不能记 0（会被当成"没占用"）。
3. **阈值环境敏感**：mock 检出率用例在吵闹的容器里 10% 退化偶尔漏检。

   判定阈值本来就随基线 CV 自适应，断言跟着放宽（CV > 2% 时要求 ≥7/10）。

   这不是判定器坏了。

## Pitfalls & Q&A

**Q: 为什么 74 条而不是 51 条？**

`tests/test_nocard/` 里 51 条是本篇新写的。此外 `test_rdma_sim`（14）、`test_release_gate`（3）、
`test_trace_tools`（3）、`test_tolerance`（1）这些纯逻辑用例本来就该无卡可跑。

它们与 `test_perf_gate` 规则用例（2）一并纳入 marker 分层——74 是容器实测通过的总数。

**Q: 容器里 mock 标定为什么放宽到 10%？**
CI 机器负载不可控，asyncio sleep 的精度跟着抖。

本机标定仍是 5%（项目 05）；两处用的是同一个 mock_server，只是验收线不同，差异写在用例注释里。

**Q: 新芯片厂商说"vLLM 已适配"，怎么验收？**

按 22 条清单从上往下问。

经验顺序：先 2 / 6 / 8（dtype、显存、长度这三个最常说谎），再 3-5（精度三件套）。

性能类放最后：前 8 条全过再谈压测，否则是浪费时间。

**Q: PyTorch 的 PrivateUse1 后端机制和这个是什么关系？**
同一个思想的两处落地：PyTorch 用后端 key 注册算子，vLLM 用 entry point + Platform 类注册服务栈。

测试视角相同——把「声明的能力」逐条变成可执行断言。
