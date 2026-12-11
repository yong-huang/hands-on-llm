# stackqa 07 · 性能剖析（4 个植入缺陷的定位证据）

- 机器：arm64，macOS 27.2；torch 2.14.0（MPS）；负载：8 层 Transformer block，d = 1024，16 头，prefill 256 token 后解码；耗时 0.3 分钟；生成时间 2026-12-07 23:48:26
- 工具：torch.profiler（MPS 下只有 CPU 侧算子事件，没有 GPU kernel 时间）→ Chrome Trace → 自写分析器 + Perfetto trace_processor 交叉验证

## 一、四个缺陷的证据与修复收益

| 缺陷 | 每步耗时 (ms) | 相对基线 | 定位证据（来自 trace） |
|:---|---:|---:|:---|
| baseline（修复后的状态） | 1.39 | 1.00× | 基线 |
| extra_sync：每个算子后多余一次 synchronize | 14.00 | 10.10× | 空闲间隙 3930 → 3930 次，总时长 26.1 → 243.8ms：CPU 频繁停下等 GPU |
| rebuild_graph：每步把权重从 CPU 重新搬到 GPU | 17.45 | 12.58× | 搬运类算子 508 → 2684 次；最热算子变成 aten::randn（49 次，290.2ms） |
| cpu_roundtrip：每层输出 .item() 检查 NaN（GPU→CPU 往返） | 2.65 | 1.91× | aten::item 0 → 136 次、aten::_to_copy 114 → 114 次：每层一次 GPU→CPU 往返 |
| slow_attention：注意力按头 Python 循环（16 个小 kernel） | 14.57 | 10.51× | aten::matmul + aten::softmax 调用 816 → 7344 次（按头循环，16 个小 kernel 代替批量计算） |

## 二、与 Perfetto trace_processor 交叉验证（同口径：所有事件按名字汇总）

| trace | Top3 算子（Perfetto SQL） | 最大相对误差 | 结论 |
|:---|:---|---:|:---:|
| baseline | aten::randn 286.0ms；aten::normal_ 285.7ms；aten::to 28.3ms | 0.000% | ✅ |
| extra_sync | aten::randn 293.9ms；aten::normal_ 293.6ms；aten::copy_ 26.6ms | 0.000% | ✅ |
| rebuild_graph | aten::randn 290.2ms；aten::normal_ 290.0ms；aten::to 284.0ms | 0.000% | ✅ |
| cpu_roundtrip | aten::randn 291.7ms；aten::normal_ 291.5ms；aten::item 45.2ms | 0.000% | ✅ |
| slow_attention | aten::randn 287.4ms；aten::normal_ 287.3ms；aten::matmul 124.2ms | 0.000% | ✅ |

## 三、基线的热点与空闲

| 算子（最外层） | 次数 | 总耗时 (ms) | 占比 |
|:---|---:|---:|---:|
| aten::randn | 49 | 285.96 | 87.1% |
| aten::to | 113 | 27.95 | 8.5% |
| aten::mul | 185 | 9.51 | 2.9% |
| aten::matmul | 816 | 2.24 | 0.7% |
| aten::rms_norm | 272 | 0.64 | 0.2% |
| aten::add | 272 | 0.35 | 0.1% |

主线程空闲间隙：3930 次，共 26.1ms（算子忙 328.5ms）

## 四、请求耗时拆解（基线）

| 阶段 | 耗时 | 口径 |
|:---|---:|:---|
| prefill | 8.6 ms | 256 个 token 一次前向 |
| decode | 1.38 ms / 步 | 一个 token 走完全部层 |
| 采样 | 0.502 ms | lm_head（d → 32000）+ argmax |
| 框架开销 | 1.630 ms / 步 | 算子之间的空闲间隙（Python 循环、profiler 自身） |
