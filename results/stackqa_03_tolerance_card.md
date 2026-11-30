# stackqa 03 · 容差标定（200 组采样 × 对数正态 3σ 上界 × 安全系数 2）

- 机器：arm64，macOS 27.2；MLX 0.32.2，torch 2.14.0，numpy 2.5.3
- 标定：63 个（算子, 实现, dtype）组合，每组 200 次采样；交叉验证每组 20 次新鲜采样，误报合计 0；耗时 64s；生成时间 2026-11-30 21:21:06

## 一、标定结果

| 算子/实现/dtype | atol | 实测 max_abs | 余量 | rtol | 量级前 10% 元素的最大相对误差 | 余量 | 新鲜采样误报 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| softmax/mlx/fp32 | 1.69e-08 | 8.43e-09 | 2× | 7.17e-07 | 3.40e-07 | 2× | 0/20 |
| softmax/mlx/fp16 | 5.87e-05 | 2.93e-05 | 2× | 5.51e-03 | 2.68e-03 | 2× | 0/20 |
| softmax/mlx/bf16 | 3.44e-04 | 1.72e-04 | 2× | 3.60e-02 | 1.68e-02 | 2× | 0/20 |
| softmax/mps/fp32 | 1.48e-08 | 7.40e-09 | 2× | 7.47e-07 | 3.64e-07 | 2× | 0/20 |
| softmax/mps/fp16 | 2.96e-05 | 1.48e-05 | 2× | 1.00e-03 | 4.88e-04 | 2× | 0/20 |
| softmax/mps/bf16 | 2.50e-04 | 1.22e-04 | 2× | 8.00e-03 | 3.89e-03 | 2× | 0/20 |
| softmax/metal/fp32 | 1.39e-07 | 6.94e-08 | 2× | 5.47e-06 | 2.74e-06 | 2× | 0/20 |
| softmax/metal/fp16 | 2.96e-05 | 1.48e-05 | 2× | 1.00e-03 | 4.89e-04 | 2× | 0/20 |
| softmax/metal/bf16 | 2.50e-04 | 1.22e-04 | 2× | 8.00e-03 | 3.89e-03 | 2× | 0/20 |
| rms_norm/mlx/fp32 | 3.08e-06 | 1.45e-06 | 2× | 4.34e-07 | 2.07e-07 | 2× | 0/20 |
| rms_norm/mlx/fp16 | 1.67e-02 | 7.75e-03 | 2× | 1.95e-03 | 9.74e-04 | 2× | 0/20 |
| rms_norm/mlx/bf16 | 1.33e-01 | 6.34e-02 | 2× | 1.57e-02 | 7.70e-03 | 2× | 0/20 |
| rms_norm/mps/fp32 | 3.08e-06 | 1.45e-06 | 2× | 4.34e-07 | 2.07e-07 | 2× | 0/20 |
| rms_norm/mps/fp16 | 9.59e-03 | 3.90e-03 | 2× | 9.82e-04 | 4.88e-04 | 2× | 0/20 |
| rms_norm/mps/bf16 | 8.28e-02 | 3.12e-02 | 3× | 7.83e-03 | 3.89e-03 | 2× | 0/20 |
| rms_norm/metal/fp32 | 2.27e-05 | 1.14e-05 | 2× | 2.77e-06 | 1.39e-06 | 2× | 0/20 |
| rms_norm/metal/fp16 | 9.59e-03 | 3.91e-03 | 2× | 9.83e-04 | 4.88e-04 | 2× | 0/20 |
| rms_norm/metal/bf16 | 8.28e-02 | 3.12e-02 | 3× | 7.83e-03 | 3.89e-03 | 2× | 0/20 |
| layer_norm/mlx/fp32 | 3.46e-06 | 1.73e-06 | 2× | 9.42e-07 | 4.71e-07 | 2× | 0/20 |
| layer_norm/mlx/fp16 | 1.64e-02 | 7.58e-03 | 2× | 3.82e-03 | 1.91e-03 | 2× | 0/20 |
| layer_norm/mlx/bf16 | 1.32e-01 | 6.01e-02 | 2× | 2.84e-02 | 1.42e-02 | 2× | 0/20 |
| layer_norm/mps/fp32 | 4.23e-06 | 2.11e-06 | 2× | 1.14e-06 | 5.62e-07 | 2× | 0/20 |
| layer_norm/mps/fp16 | 9.15e-03 | 3.91e-03 | 2× | 9.80e-04 | 4.88e-04 | 2× | 0/20 |
| layer_norm/mps/bf16 | 7.39e-02 | 3.12e-02 | 2× | 7.82e-03 | 3.89e-03 | 2× | 0/20 |
| matmul/mlx/fp32 | 1.43e-01 | 7.16e-02 | 2× | 7.95e-03 | 3.88e-03 | 2× | 0/20 |
| matmul/mlx/fp16 | 7.91e-02 | 3.13e-02 | 3× | 9.78e-04 | 4.88e-04 | 2× | 0/20 |
| matmul/mlx/bf16 | 6.41e-01 | 2.50e-01 | 3× | 7.80e-03 | 3.89e-03 | 2× | 0/20 |
| matmul/mps/fp32 | 1.28e-04 | 6.39e-05 | 2× | 8.21e-06 | 4.11e-06 | 2× | 0/20 |
| matmul/mps/fp16 | 7.91e-02 | 3.13e-02 | 3× | 9.78e-04 | 4.88e-04 | 2× | 0/20 |
| matmul/mps/bf16 | 6.41e-01 | 2.50e-01 | 3× | 7.80e-03 | 3.89e-03 | 2× | 0/20 |
| matmul/metal/fp32 | 1.28e-04 | 6.39e-05 | 2× | 8.21e-06 | 4.11e-06 | 2× | 0/20 |
| matmul/metal/fp16 | 7.91e-02 | 3.13e-02 | 3× | 9.79e-04 | 4.89e-04 | 2× | 0/20 |
| matmul/metal/bf16 | 6.41e-01 | 2.50e-01 | 3× | 7.80e-03 | 3.89e-03 | 2× | 0/20 |
| sdpa/mlx/fp32 | 1.01e-02 | 5.05e-03 | 2× | 1.41e-02 | 7.05e-03 | 2× | 0/20 |
| sdpa/mlx/fp16 | 5.53e-03 | 2.77e-03 | 2× | 1.03e-02 | 5.16e-03 | 2× | 0/20 |
| sdpa/mlx/bf16 | 3.33e-02 | 1.61e-02 | 2× | 7.67e-02 | 3.84e-02 | 2× | 0/20 |
| sdpa/mps/fp32 | 2.52e-06 | 1.26e-06 | 2× | 3.88e-06 | 1.94e-06 | 2× | 0/20 |
| sdpa/mps/fp16 | 3.02e-03 | 9.76e-04 | 3× | 9.92e-04 | 4.87e-04 | 2× | 0/20 |
| sdpa/mps/bf16 | 2.49e-02 | 7.80e-03 | 3× | 7.91e-03 | 3.89e-03 | 2× | 0/20 |
| gelu/mlx/fp32 | 1.09e-06 | 5.45e-07 | 2× | 8.83e-07 | 4.38e-07 | 2× | 0/20 |
| gelu/mlx/fp16 | 3.94e-03 | 1.92e-03 | 2× | 1.84e-03 | 9.20e-04 | 2× | 0/20 |
| gelu/mlx/bf16 | 1.67e-02 | 8.37e-03 | 2× | 1.23e-02 | 6.02e-03 | 2× | 0/20 |
| gelu/mps/fp32 | 8.37e-07 | 4.08e-07 | 2× | 2.80e-07 | 1.37e-07 | 2× | 0/20 |
| gelu/mps/fp16 | 1.95e-03 | 9.76e-04 | 2× | 9.64e-04 | 4.79e-04 | 2× | 0/20 |
| gelu/mps/bf16 | 1.55e-02 | 7.77e-03 | 2× | 7.56e-03 | 3.78e-03 | 2× | 0/20 |
| silu/mlx/fp32 | 7.24e-07 | 3.43e-07 | 2× | 3.23e-07 | 1.61e-07 | 2× | 0/20 |
| silu/mlx/fp16 | 5.79e-03 | 2.89e-03 | 2× | 1.94e-03 | 9.71e-04 | 2× | 0/20 |
| silu/mlx/bf16 | 3.51e-02 | 1.65e-02 | 2× | 1.55e-02 | 7.74e-03 | 2× | 0/20 |
| silu/mps/fp32 | 1.01e-06 | 4.84e-07 | 2× | 2.74e-07 | 1.35e-07 | 2× | 0/20 |
| silu/mps/fp16 | 6.12e-03 | 1.93e-03 | 3× | 9.60e-04 | 4.79e-04 | 2× | 0/20 |
| silu/mps/bf16 | 3.90e-02 | 1.54e-02 | 3× | 7.15e-03 | 3.57e-03 | 2× | 0/20 |
| exp/mlx/fp32 | 2.71e-05 | 1.35e-05 | 2× | 3.37e-07 | 1.59e-07 | 2× | 0/20 |
| exp/mlx/fp16 | 1.18e-01 | 5.91e-02 | 2× | 9.70e-04 | 4.71e-04 | 2× | 0/20 |
| exp/mlx/bf16 | 8.43e-01 | 4.21e-01 | 2× | 7.33e-03 | 3.49e-03 | 2× | 0/20 |
| exp/mps/fp32 | 2.71e-05 | 1.35e-05 | 2× | 3.37e-07 | 1.59e-07 | 2× | 0/20 |
| exp/mps/fp16 | 1.18e-01 | 5.91e-02 | 2× | 9.70e-04 | 4.71e-04 | 2× | 0/20 |
| exp/mps/bf16 | 8.43e-01 | 4.21e-01 | 2× | 7.33e-03 | 3.49e-03 | 2× | 0/20 |
| add/mlx/fp32 | 4.77e-07 | 2.38e-07 | 2× | 1.19e-07 | 5.96e-08 | 2× | 0/20 |
| add/mlx/fp16 | 3.91e-03 | 1.95e-03 | 2× | 9.76e-04 | 4.88e-04 | 2× | 0/20 |
| add/mlx/bf16 | 3.13e-02 | 1.56e-02 | 2× | 7.78e-03 | 3.89e-03 | 2× | 0/20 |
| add/mps/fp32 | 4.77e-07 | 2.38e-07 | 2× | 1.19e-07 | 5.96e-08 | 2× | 0/20 |
| add/mps/fp16 | 3.91e-03 | 1.95e-03 | 2× | 9.76e-04 | 4.88e-04 | 2× | 0/20 |
| add/mps/bf16 | 3.13e-02 | 1.56e-02 | 2× | 7.78e-03 | 3.89e-03 | 2× | 0/20 |

## 二、误差随 K 的变化（手写 matmul kernel，相对 L2 误差）

| K | fp32 累加 · fp32 输入 | fp16 累加 · fp32 输入 | fp32 累加 · bf16 输入 | fp16 累加 · bf16 输入 |
|---:|---:|---:|---:|---:|
| 64 | 1.44e-07 | 1.25e-03 | 2.81e-03 | 2.99e-03 |
| 256 | 2.92e-07 | 2.31e-03 | 2.95e-03 | 3.68e-03 |
| 1024 | 5.50e-07 | 4.46e-03 | 2.85e-03 | 5.38e-03 |
| 4096 | 1.16e-06 | 9.21e-03 | 2.93e-03 | 9.85e-03 |
| 8192 | 1.61e-06 | 1.33e-02 | 2.99e-03 | 1.40e-02 |

## 三、fp16 注意力 logits 溢出扫描（MLX softmax 作用在 (q·kᵀ)·d^-0.5，d=128，序列长 256）

| dtype | 输入放大倍数 | logits 非有限占比 | softmax 输出 NaN 占比 |
|:---|---:|---:|---:|
| fp16 | ×1 | 0% | 0% |
| fp16 | ×5 | 0% | 0% |
| fp16 | ×10 | 0% | 0% |
| fp16 | ×20 | 0% | 0% |
| fp16 | ×50 | 2% | 88% |
| fp16 | ×100 | 56% | 100% |
| bf16 | ×1 | 0% | 0% |
| bf16 | ×5 | 0% | 0% |
| bf16 | ×10 | 0% | 0% |
| bf16 | ×20 | 0% | 0% |
| bf16 | ×50 | 0% | 0% |
| bf16 | ×100 | 0% | 0% |
| fp32 | ×1 | 0% | 0% |
| fp32 | ×5 | 0% | 0% |
| fp32 | ×10 | 0% | 0% |
| fp32 | ×20 | 0% | 0% |
| fp32 | ×50 | 0% | 0% |
| fp32 | ×100 | 0% | 0% |

## 四、与 torch.testing.assert_close 默认容差并排对照

同一批采样输入换成 assert_close 的默认容差（fp32 rtol 1.3e-6 / atol 1e-5；fp16 1e-3 / 1e-5；bf16 1.6e-2 / 1e-5）会怎么判：

| 算子/实现/dtype | 标定 atol / rtol | assert_close 默认下 5 次判定 |
|:---|:---|:---|
| softmax/mlx/fp32 | 1.7e-08 / 7.2e-07 | PASS PASS PASS PASS PASS |
| softmax/mlx/fp16 | 5.9e-05 / 5.5e-03 | PASS PASS PASS PASS PASS |
| softmax/mlx/bf16 | 3.4e-04 / 3.6e-02 | PASS PASS PASS PASS PASS |
| softmax/mps/fp32 | 1.5e-08 / 7.5e-07 | PASS PASS PASS PASS PASS |
| softmax/mps/fp16 | 3.0e-05 / 1.0e-03 | PASS PASS PASS PASS PASS |
| softmax/mps/bf16 | 2.5e-04 / 8.0e-03 | PASS PASS PASS PASS PASS |
| softmax/metal/fp32 | 1.4e-07 / 5.5e-06 | PASS PASS PASS PASS PASS |
| softmax/metal/fp16 | 3.0e-05 / 1.0e-03 | PASS PASS PASS PASS PASS |
| softmax/metal/bf16 | 2.5e-04 / 8.0e-03 | PASS PASS PASS PASS PASS |
| rms_norm/mlx/fp32 | 3.1e-06 / 4.3e-07 | PASS PASS PASS PASS PASS |
| rms_norm/mlx/fp16 | 1.7e-02 / 1.9e-03 | PASS PASS PASS PASS PASS |
| rms_norm/mlx/bf16 | 1.3e-01 / 1.6e-02 | PASS PASS PASS PASS PASS |
| rms_norm/mps/fp32 | 3.1e-06 / 4.3e-07 | PASS PASS PASS PASS PASS |
| rms_norm/mps/fp16 | 9.6e-03 / 9.8e-04 | PASS PASS PASS PASS PASS |
| rms_norm/mps/bf16 | 8.3e-02 / 7.8e-03 | PASS PASS PASS PASS PASS |
| rms_norm/metal/fp32 | 2.3e-05 / 2.8e-06 | PASS PASS PASS PASS PASS |
| rms_norm/metal/fp16 | 9.6e-03 / 9.8e-04 | PASS PASS PASS PASS PASS |
| rms_norm/metal/bf16 | 8.3e-02 / 7.8e-03 | PASS PASS PASS PASS PASS |
| layer_norm/mlx/fp32 | 3.5e-06 / 9.4e-07 | PASS PASS PASS PASS PASS |
| layer_norm/mlx/fp16 | 1.6e-02 / 3.8e-03 | FAIL FAIL FAIL FAIL FAIL |
| layer_norm/mlx/bf16 | 1.3e-01 / 2.8e-02 | FAIL FAIL FAIL FAIL FAIL |
| layer_norm/mps/fp32 | 4.2e-06 / 1.1e-06 | PASS PASS PASS PASS PASS |
| layer_norm/mps/fp16 | 9.1e-03 / 9.8e-04 | PASS PASS PASS PASS PASS |
| layer_norm/mps/bf16 | 7.4e-02 / 7.8e-03 | PASS PASS PASS PASS PASS |
| matmul/mlx/fp32 | 1.4e-01 / 7.9e-03 | FAIL FAIL FAIL FAIL FAIL |
| matmul/mlx/fp16 | 7.9e-02 / 9.8e-04 | PASS PASS PASS PASS PASS |
| matmul/mlx/bf16 | 6.4e-01 / 7.8e-03 | PASS PASS PASS PASS PASS |
| matmul/mps/fp32 | 1.3e-04 / 8.2e-06 | FAIL FAIL FAIL FAIL FAIL |
| matmul/mps/fp16 | 7.9e-02 / 9.8e-04 | PASS PASS PASS PASS PASS |
| matmul/mps/bf16 | 6.4e-01 / 7.8e-03 | PASS PASS PASS PASS PASS |
| matmul/metal/fp32 | 1.3e-04 / 8.2e-06 | FAIL FAIL FAIL FAIL FAIL |
| matmul/metal/fp16 | 7.9e-02 / 9.8e-04 | PASS PASS PASS PASS PASS |
| matmul/metal/bf16 | 6.4e-01 / 7.8e-03 | PASS PASS PASS PASS PASS |
| sdpa/mlx/fp32 | 1.0e-02 / 1.4e-02 | FAIL FAIL FAIL FAIL FAIL |
| sdpa/mlx/fp16 | 5.5e-03 / 1.0e-02 | FAIL FAIL FAIL FAIL FAIL |
| sdpa/mlx/bf16 | 3.3e-02 / 7.7e-02 | FAIL FAIL FAIL FAIL FAIL |
| sdpa/mps/fp32 | 2.5e-06 / 3.9e-06 | PASS PASS PASS PASS PASS |
| sdpa/mps/fp16 | 3.0e-03 / 9.9e-04 | PASS PASS PASS PASS PASS |
| sdpa/mps/bf16 | 2.5e-02 / 7.9e-03 | PASS PASS PASS PASS PASS |
| gelu/mlx/fp32 | 1.1e-06 / 8.8e-07 | PASS PASS PASS PASS PASS |
| gelu/mlx/fp16 | 3.9e-03 / 1.8e-03 | FAIL FAIL FAIL FAIL FAIL |
| gelu/mlx/bf16 | 1.7e-02 / 1.2e-02 | FAIL FAIL FAIL FAIL FAIL |
| gelu/mps/fp32 | 8.4e-07 / 2.8e-07 | PASS PASS PASS PASS PASS |
| gelu/mps/fp16 | 2.0e-03 / 9.6e-04 | PASS PASS PASS PASS PASS |
| gelu/mps/bf16 | 1.6e-02 / 7.6e-03 | PASS PASS PASS PASS PASS |
| silu/mlx/fp32 | 7.2e-07 / 3.2e-07 | PASS PASS PASS PASS PASS |
| silu/mlx/fp16 | 5.8e-03 / 1.9e-03 | FAIL FAIL FAIL FAIL FAIL |
| silu/mlx/bf16 | 3.5e-02 / 1.5e-02 | PASS PASS PASS PASS PASS |
| silu/mps/fp32 | 1.0e-06 / 2.7e-07 | PASS PASS PASS PASS PASS |
| silu/mps/fp16 | 6.1e-03 / 9.6e-04 | PASS PASS PASS PASS PASS |
| silu/mps/bf16 | 3.9e-02 / 7.1e-03 | PASS PASS PASS PASS PASS |
| exp/mlx/fp32 | 2.7e-05 / 3.4e-07 | PASS PASS PASS PASS PASS |
| exp/mlx/fp16 | 1.2e-01 / 9.7e-04 | PASS PASS PASS PASS PASS |
| exp/mlx/bf16 | 8.4e-01 / 7.3e-03 | PASS PASS PASS PASS PASS |
| exp/mps/fp32 | 2.7e-05 / 3.4e-07 | PASS PASS PASS PASS PASS |
| exp/mps/fp16 | 1.2e-01 / 9.7e-04 | PASS PASS PASS PASS PASS |
| exp/mps/bf16 | 8.4e-01 / 7.3e-03 | PASS PASS PASS PASS PASS |
| add/mlx/fp32 | 4.8e-07 / 1.2e-07 | PASS PASS PASS PASS PASS |
| add/mlx/fp16 | 3.9e-03 / 9.8e-04 | PASS PASS PASS PASS PASS |
| add/mlx/bf16 | 3.1e-02 / 7.8e-03 | PASS PASS PASS PASS PASS |
| add/mps/fp32 | 4.8e-07 / 1.2e-07 | PASS PASS PASS PASS PASS |
| add/mps/fp16 | 3.9e-03 / 9.8e-04 | PASS PASS PASS PASS PASS |
| add/mps/bf16 | 3.1e-02 / 7.8e-03 | PASS PASS PASS PASS PASS |

## 五、要记住的事实

1. **容差是每个实现的属性**：同一 dtype 下不同算子、不同实现的误差可以差几个数量级，按 dtype 一刀切必然在一侧误报或放水。
2. **余量来自分布而不是拍脑袋**：上界 = exp(μ + 3σ) × 2，z、安全系数与样本数写在条目里，换一批种子验证误报为 0。
3. **累加精度决定误差起点，K 决定误差增长**：fp32 累加的误差从 1.4e-7 涨到 1.6e-6（K 增大 128 倍），fp16 累加从 1.3e-3 涨到 1.3e-2，差四个数量级；
   bf16 输入配 fp32 累加时误差恒定在 2.9e-3——输入舍入主导，与 K 无关。
4. **一个溢出的 logit 会毁掉整行**：fp16 下输入放大 50 倍时只有 2% 的 logits 非有限，softmax 输出却有 88% 是 NaN；bf16 与 fp32 在 100 倍以内不出问题。
