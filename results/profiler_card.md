# Transformer Block 性能剖析（生成于 2026-12-01 00:14:19）

- 配置：d_model=512, heads=8, ff=2048, seq=512, 前向 5 次（MPS 后端）
- 设备侧总耗时 0.00 ms ｜ CPU 侧总耗时 1.47 ms（本表按CPU耗时排序）
- Chrome trace：`/Users/hyhit/Desktop/workspace/projects/hands-on-llm/results/transformer_block_trace.json`（拖入 chrome://tracing 或 ui.perfetto.dev 查看）

## 解读要点
- 大矩阵乘（aten::mm / addmm）占设备耗时大头——它们就是 GEMM（实验 04）
- LayerNorm/GELU 是访存密集型：快不快看带宽（实验 01 的账本）
- CPU 侧时间不可忽略时，说明瓶颈在调度而非计算——生产服务的常见真相

## 热点算子（Top 8）

| 算子 | 设备耗时 (μs) | 调用次数 |
|---|---|---|
| aten::linear | 483.5 | 20 |
| aten::bmm | 246.4 | 10 |
| aten::_softmax | 108.8 | 5 |
| aten::native_layer_norm | 105.4 | 10 |
| aten::where | 104.6 | 5 |
| aten::isneginf | 74.5 | 5 |
| aten::copy_ | 34.4 | 20 |
| aten::mul | 34.3 | 10 |