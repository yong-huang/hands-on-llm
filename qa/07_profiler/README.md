# 07 · 性能剖析：慢，慢在哪一行？用 trace 证据说话

> 性能问题的最后一步是把「慢」变成「慢在哪」：不是靠猜，是靠 trace 里的事件计数与耗时。
> 本篇给 8 层 Transformer 解码循环植入 4 个典型性能缺陷，每个缺陷给出三类证据——修复前后
> 提速倍数、trace 里的算子计数差、与 Perfetto trace_processor 的交叉验证。读完能回答：
> 四类最常见性能缺陷各自在 trace 里长什么样、为什么要交叉验证、MPS 上 profiler 的边界在哪。

## Background

profiler 是性能问题的「定位器」，但拿到一堆火焰图不等于会定位。工程上最有效的训练法是
**变异测试的反向操作**：故意把快代码改慢，看 trace 里哪些数字变了——以后排查真实性能问题
时，看到的数字模式就能直接对号入座。

四类缺陷覆盖了芯片栈测试面试与实战中最常出现的模式：多余的同步、重复搬运、GPU↔CPU 往返、
该批量的小循环。它们有个共同点：**功能完全正确，只是慢**——功能测试抓不到，只有 trace 能。

## What

- **被测对象** `framework/perf_defects.py`：8 层 Transformer block + KV cache 的解码循环
  （torch MPS，d=1024，16 头，prefill 256 token），带 4 个可开关的缺陷。
- **驱动** `profile_run.py` + `profiler.sh`：每个缺陷计时 3 遍取中位数 → torch.profiler 采
  Chrome Trace → 自写分析器（`framework/trace_tools.py`：热点表 / 空闲间隙 / 同步计数）→
  Perfetto trace_processor 用 SQL 对同一份 trace 交叉验证。
- **实测结论**（4 个缺陷全部 ≥ 1.5× 阈值，交叉验证 Top3 一致且误差 0.000%）：

| 缺陷 | 每步耗时 | 相对基线 | trace 证据 |
|:---|---:|---:|:---|
| extra_sync：每个算子后多余 synchronize | 16.44ms | **9.80×** | 空闲间隙总时长 38.6 → 270.2ms（次数不变、每次更长） |
| rebuild_graph：每步把权重重新搬上 GPU | 17.44ms | **10.41×** | 搬运类算子 508 → 2684 次；最热算子变成 aten::to |
| cpu_roundtrip：每层 .item() 查 NaN | 3.51ms | **2.10×** | aten::item 0 → 136 次：每层一次 GPU→CPU 往返 |
| slow_attention：按头 Python 循环 | 16.69ms | **9.96×** | matmul+softmax 调用 816 → 7344 次（16 个小 kernel） |

## When to Use

- 排查真实性能问题前，先在本篇的「缺陷指纹表」里对号：最热算子变成搬运类 → 重复搬运；
  空闲间隙暴涨 → 多余同步；小算子次数爆炸 → 该批量的循环。
- 验证性能修复：修复前后各采一份 trace，用计数差（不是体感）证明修复有效。
- 评审推理引擎代码：这四类模式就是 review 时要扫的关键词（sync/item/to/for head in heads）。

## Quick Start

```bash
cd qa/07_profiler
./profiler.sh apply      # 校验 venv、torch MPS、trace_processor_shell
./profiler.sh all        # 4 缺陷 × (计时 + trace + 交叉验证) + 耗时拆解 → 数据卡
./profiler.sh clean
```

约 5 分钟。验收写死在驱动里：**交叉验证 Top3 不一致或误差 ≥1%，或提速 ≥1.5× 的缺陷不足
3 个，脚本非零退出**。数据卡：`results/stackqa_07_profiler_card.md`。

trace_processor 的安装（本机已装）：

```bash
curl -O https://getperfetto.appspot.com/exec/perfetto-latest-linux.zip   # macOS 用 mac-arm64 包
unzip perfetto-latest-linux.zip -d ~/tools/perfetto
```

## How It Works

### 每类缺陷的 trace 指纹（本次实测）

| 指纹 | 对应缺陷 | 原理 |
|:---|:---|:---|
| 空闲间隙总时长暴涨、次数不变 | extra_sync | synchronize 让 CPU 停下来等 GPU，每次等待都拉长已有的间隙 |
| 最热算子变成 aten::to / _to_copy | rebuild_graph | 权重本该驻留 GPU，每步重搬等于把带宽烧在重复劳动上 |
| aten::item / aten::_to_copy 净增 | cpu_roundtrip | .item() 把标量取回 CPU，流水线被打断 |
| 小算子次数 = 旧次数 × 头数 | slow_attention | 按头循环把一次批量 matmul 拆成 16 个小 kernel，launch 开销 × 16 |

### 为什么要交叉验证

自写分析器和 Perfetto 读的是同一份 trace，但解析路径完全独立（Python JSON vs C++ SQL）。
两边 Top3 一致且误差 < 1%，才能排除「分析器自己算错了」——本项目真踩过两脚：

1. **trace 元数据混进统计**：PyTorch Profiler 会在 trace 里塞字符串 tid 的元数据行，
   `int(tid)` 直接抛异常——分析器要兜底。
2. **口径没对齐**：Perfetto 全表统计时，「PyTorch Profiler (0)」这个会话级包装事件（cat=
   `Trace`，覆盖 368ms）稳居第一；限定 `cat='cpu_op'` 才与自写分析器可比——对齐后 5 份
   trace 全部 0.000%。

### 基线的耗时拆解（prefill / decode / 采样 / 框架开销）

| 阶段 | 耗时 | 口径 |
|:---|---:|:---|
| prefill | 12.6ms | 256 token 一次前向 |
| decode | 1.66ms / 步 | 一个 token 走完全部层 |
| 采样 | 0.624ms | lm_head（1024 → 32000）+ argmax |
| 框架开销 | 2.41ms / 步 | 算子间空闲（Python 循环、profiler 自身）——profiler 有放大效应，看相对值 |

### MPS 上的 profiler 边界

torch.profiler 在 MPS 后端**只有 CPU 侧算子事件**，没有 GPU kernel 时间（不像 CUDA）。

所以本篇的热点表是「谁占用了 CPU 提交路径」；GPU 上的真实耗时要用 Metal 系统级 capture
（Instruments）看——那是选做项目 16 的内容。

## Pitfalls & Q&A

**Q: 基线热点里 aten::randn 占 88.8%，是不是算子有大问题？**
不是。trace 采的是「整段脚本」，包含了输入张量的随机初始化——数据准备不是解码路径。
看热点先剔除数据准备段，或者像本篇这样：证据取「缺陷与基线的差值」，不取绝对值排名。

**Q: 提速倍数为什么是 2.10× ~ 10.41× 差这么多？**
缺陷打在 不同瓶颈上：rebuild_graph / slow_attention / extra_sync 直接乘在每步主路径上
（≈10×），cpu_roundtrip 每 8 层只往返一次（≈2×）。定位时也要按这个思路先算「瓶颈 × 频率」。

**Q: 为什么计时取 3 遍中位数还要先预热？**
首遍含 Metal kernel 编译与 MPS 缓存建立，能差 3-5 倍。中位数抗单次离群，预热去掉编译期。

**Q: trace 文件多大、Perfetto 会不会拖慢 CI？**
本实验 5 份 trace 各约 3MB，trace_processor 每份 SQL 查询毫秒级（2.96MB / 0.02s 加载）。
放在 nightly 跑交叉验证足够；PR 门禁只跑计时，不采 trace。
