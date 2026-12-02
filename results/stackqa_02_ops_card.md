# stackqa 02 · 算子正确性验证（L0）

- 机器：arm64，macOS 27.2；Python 3.12.13，MLX 0.32.2，torch 2.14.0，pytest 9.2.0
- 矩阵：9 个算子 × 21 个（算子, 实现）组合 × 3 种 dtype × 7 类输入 → 420 格；pytest 共 426 条、失败 0、错误 0、耗时 15.2s
- 结论分布：{'PASS': 351, 'EXACT': 69}；生成时间 2026-12-02 21:00:36

## 一、算子 × 实现 × dtype：各输入用例里的最大偏差

| 算子 | 实现 | dtype | MaxAbsErr | RelL2 | MaxULP | 千分位超差占比 | 逐位相同格数 | 结论 |
|:---|:---|:---|---:|---:|---:|---:|:---:|:---:|
| add | mlx | bf16 | 1.6e+01 | 2.0e-03 | 0 | 71.4% | 1/7 | PASS |
| add | mlx | fp16 | 2.0e+00 | 2.3e-04 | 0 | 0.0% | 1/7 | PASS |
| add | mlx | fp32 | 2.4e-04 | 2.8e-08 | 0 | 0.0% | 1/7 | PASS |
| add | mps | bf16 | 1.6e+01 | 2.0e-03 | 0 | 71.4% | 1/7 | PASS |
| add | mps | fp16 | 2.0e+00 | 2.3e-04 | 0 | 0.0% | 1/7 | PASS |
| add | mps | fp32 | 2.4e-04 | 2.8e-08 | 0 | 0.0% | 1/7 | PASS |
| exp | mlx | bf16 | 1.4e-01 | 1.7e-03 | 0 | 63.7% | 1/6 | PASS |
| exp | mlx | fp16 | 3.0e-02 | 2.2e-04 | 0 | 0.0% | 1/6 | PASS |
| exp | mlx | fp32 | 6.6e-06 | 6.9e-08 | 2 | 0.0% | 1/6 | PASS |
| exp | mps | bf16 | 1.4e-01 | 1.7e-03 | 0 | 63.7% | 1/6 | PASS |
| exp | mps | fp16 | 3.0e-02 | 2.2e-04 | 0 | 0.0% | 1/6 | PASS |
| exp | mps | fp32 | 6.6e-06 | 6.9e-08 | 2 | 0.0% | 1/6 | PASS |
| gelu | mlx | bf16 | 8.4e-03 | 2.3e-03 | 80 | 76.1% | 1/7 | PASS |
| gelu | mlx | fp16 | 1.9e-03 | 4.0e-04 | 256 | 22.8% | 1/7 | PASS |
| gelu | mlx | fp32 | 5.3e-07 | 2.0e-07 | 280 | 0.1% | 1/7 | PASS |
| gelu | mps | bf16 | 7.8e-03 | 1.8e-03 | 0 | 64.3% | 1/7 | PASS |
| gelu | mps | fp16 | 9.8e-04 | 3.8e-04 | 1 | 21.8% | 1/7 | PASS |
| gelu | mps | fp32 | 3.0e-07 | 3.8e-08 | 147 | 0.1% | 1/7 | PASS |
| layer_norm | mlx | bf16 | 4.9e-02 | 2.1e-03 | 80 | 71.4% | 1/7 | PASS |
| layer_norm | mlx | fp16 | 4.1e-03 | 2.7e-04 | 66 | 4.6% | 1/7 | PASS |
| layer_norm | mlx | fp32 | 8.3e-07 | 6.3e-08 | 194 | 0.0% | 1/7 | PASS |
| layer_norm | mps | bf16 | 3.0e-02 | 1.7e-03 | 1 | 63.5% | 1/7 | PASS |
| layer_norm | mps | fp16 | 3.2e-03 | 2.1e-04 | 1 | 0.0% | 1/7 | PASS |
| layer_norm | mps | fp32 | 1.1e-06 | 5.4e-08 | 211 | 0.0% | 1/7 | PASS |
| matmul | metal | bf16 | 2.5e-01 | 1.7e-03 | 1 | 85.7% | 1/6 | PASS |
| matmul | metal | fp16 | 2.9e-02 | 2.1e-04 | 4 | 0.7% | 1/6 | PASS |
| matmul | metal | fp32 | 4.0e-05 | 2.9e-07 | 1.4e+03 | 0.0% | 1/6 | PASS |
| matmul | mlx | bf16 | 2.5e-01 | 1.7e-03 | 1 | 85.7% | 1/6 | PASS |
| matmul | mlx | fp16 | 2.9e-02 | 2.1e-04 | 2 | 0.7% | 1/6 | PASS |
| matmul | mlx | fp32 | 5.5e-02 | 7.7e-04 | 2.6e+06 | 31.4% | 1/6 | PASS |
| matmul | mps | bf16 | 2.5e-01 | 1.7e-03 | 1 | 85.7% | 1/6 | PASS |
| matmul | mps | fp16 | 2.9e-02 | 2.1e-04 | 2 | 0.7% | 1/6 | PASS |
| matmul | mps | fp32 | 4.0e-05 | 2.9e-07 | 1.4e+03 | 0.0% | 1/6 | PASS |
| rms_norm | metal | bf16 | 2.3e-02 | 2.2e-03 | 1 | 71.4% | 1/7 | PASS |
| rms_norm | metal | fp16 | 3.4e-03 | 2.2e-04 | 1 | 0.1% | 1/7 | PASS |
| rms_norm | metal | fp32 | 3.2e-06 | 2.0e-07 | 9 | 0.0% | 1/7 | PASS |
| rms_norm | mlx | bf16 | 4.3e-02 | 2.3e-03 | 1 | 85.7% | 1/7 | PASS |
| rms_norm | mlx | fp16 | 4.3e-03 | 2.9e-04 | 1 | 0.1% | 1/7 | PASS |
| rms_norm | mlx | fp32 | 1.0e-06 | 6.2e-08 | 3 | 0.0% | 1/7 | PASS |
| rms_norm | mps | bf16 | 2.3e-02 | 2.2e-03 | 1 | 71.4% | 1/7 | PASS |
| rms_norm | mps | fp16 | 3.4e-03 | 2.2e-04 | 1 | 0.1% | 1/7 | PASS |
| rms_norm | mps | fp32 | 1.0e-06 | 6.2e-08 | 3 | 0.0% | 1/7 | PASS |
| sdpa | mlx | bf16 | 9.5e-03 | 3.4e-03 | 132 | 82.6% | 2/6 | PASS |
| sdpa | mlx | fp16 | 1.4e-03 | 4.5e-04 | 167 | 25.3% | 2/6 | PASS |
| sdpa | mlx | fp32 | 2.8e-03 | 1.2e-03 | 1.91e+06 | 62.6% | 2/6 | PASS |
| sdpa | mps | bf16 | 6.8e-03 | 1.6e-03 | 1 | 63.1% | 2/6 | PASS |
| sdpa | mps | fp16 | 8.8e-04 | 2.0e-04 | 1 | 0.0% | 2/6 | PASS |
| sdpa | mps | fp32 | 6.1e-07 | 1.8e-07 | 583 | 0.0% | 2/6 | PASS |
| silu | mlx | bf16 | 1.9e-02 | 2.4e-03 | 2 | 76.4% | 1/7 | PASS |
| silu | mlx | fp16 | 5.8e-03 | 4.1e-04 | 512 | 23.0% | 1/7 | PASS |
| silu | mlx | fp32 | 1.4e-06 | 5.5e-08 | 4 | 0.3% | 1/7 | PASS |
| silu | mps | bf16 | 1.5e-02 | 1.8e-03 | 0 | 65.2% | 1/7 | PASS |
| silu | mps | fp16 | 2.5e-03 | 3.7e-04 | 1 | 22.3% | 1/7 | PASS |
| silu | mps | fp32 | 1.0e-06 | 4.7e-08 | 2 | 0.3% | 1/7 | PASS |
| softmax | metal | bf16 | 7.6e-04 | 1.8e-03 | 1 | 71.4% | 1/7 | PASS |
| softmax | metal | fp16 | 1.5e-04 | 2.7e-04 | 1 | 2.3% | 1/7 | PASS |
| softmax | metal | fp32 | 1.0e-07 | 5.1e-07 | 24 | 2.2% | 1/7 | PASS |
| softmax | mlx | bf16 | 9.5e-04 | 4.0e-03 | 6 | 100.0% | 1/7 | PASS |
| softmax | mlx | fp16 | 4.3e-04 | 5.6e-04 | 6 | 23.9% | 1/7 | PASS |
| softmax | mlx | fp32 | 1.0e-07 | 8.8e-08 | 10 | 2.2% | 1/7 | PASS |
| softmax | mps | bf16 | 7.6e-04 | 1.8e-03 | 1 | 71.4% | 1/7 | PASS |
| softmax | mps | fp16 | 1.5e-04 | 2.7e-04 | 1 | 2.3% | 1/7 | PASS |
| softmax | mps | fp32 | 1.0e-07 | 1.2e-07 | 7 | 2.2% | 1/7 | PASS |

MaxULP 只在大量级元素（|ref| ≥ 1e-3·max|ref|）上统计：量级每降一档，同样的相对误差对应的 ULP 数翻倍，近零元素上没有意义。

## 二、变异体检出：随机输入抓不到的缺陷

| 变异体 | 良性输入（常规随机） | 抓捕用例 | 抓捕用例上的失败指标 | 最坏元素 |
|:---|:---|:---|:---|:---|
| matmul_fp16_acc | 无：常规输入下同样超差 | random | **FAIL：max_abs 3.1e-01，rel_l2 2.4e-03，超差 99.4%** | [115, 214]：ref -38.97 / got -39.28 |
| rms_norm_eps_outside | PASS（rel_l2 1.5e-06） | tiny | **FAIL：max_abs 8.1e+00，rel_l2 9.0e+00，超差 100.0%** | [28, 218]：ref -0.9483 / got -9.077 |
| rms_norm_tail_oob | PASS（rel_l2 1.4e-07） | odd_shape | **FAIL：max_abs 9.0e-02，rel_l2 8.4e-03，超差 96.0%** | [27, 168]：ref 6.897 / got 6.807 |
| softmax_no_max | PASS（rel_l2 2.6e-07） | large | **CRASH：max_abs 0.0e+00，rel_l2 0.0e+00，超差 0.0%，非有限值 15306 处** | [0, 2]：ref 0 / got nan |

## 三、要记住的事实

1. **两个框架逐位一致 ≠ 互相验证**：MLX 与 torch MPS 的 fp16 / bf16 matmul 结果逐位相同（2 格全部 EXACT），底层是同一个 Metal kernel。参考实现必须来自独立路径——这里用的是 CPU fp64。
2. **只测随机输入会漏掉三类缺陷**：softmax 没减最大值、eps 加错位置、尾块越界读，在常规随机输入下全是绿的（见第二节「良性输入」列），分别只有极大值、极小值、非对齐形状的输入才抓得住。
3. **同名 dtype 不等于同精度**：fp32 matmul 的相对误差 MLX 7.7e-04（MaxULP 2.6e+06）、torch MPS 2.9e-07（MaxULP 1.4e+03）、手写 Metal kernel 2.9e-07——MLX 的 GPU fp32 matmul 是 fp16 精度乘，手写的朴素 kernel 反而更准。
4. **分级判定比「过 / 不过」信息量大**：CRASH（参考有限处出现 NaN/Inf）与 FAIL（超差）指向不同的排查方向——前者查溢出与特殊值，后者查精度与算法。
