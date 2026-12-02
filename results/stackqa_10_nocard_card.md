# stackqa 10 · 无卡 CI 数据卡（pytest -m nocard）

- 运行环境：docker python:3.12-slim 容器（无 MLX / torch / GPU）；后端探测 detect() → cpu（容器内写出的探测结果，不是宿主机）
- 用例：通过 74，失败 0，跳过 4；墙钟 89.5s；生成时间 2026-12-02 19:04:12

| 文件 | 通过 | 跳过 | 失败 |
|:---|---:|---:|---:|
| test_nocard.test_bench_nocard | 11 | 0 | 0 |
| test_nocard.test_compare_nocard | 19 | 0 | 0 |
| test_nocard.test_mock_calibration_nocard | 1 | 0 | 0 |
| test_nocard.test_platform_nocard | 12 | 0 | 0 |
| test_nocard.test_soak_nocard | 8 | 0 | 0 |
| test_perf_gate | 2 | 0 | 0 |
| test_rdma_sim | 14 | 0 | 0 |
| test_release_gate | 3 | 0 | 0 |
| test_tolerance | 1 | 0 | 0 |
| test_trace_tools | 3 | 0 | 0 |
| （模块级跳过，无用例体） | 0 | 4 | 0 |

跳过的 4 条全部来自 模块级（模块顶层 `pytest.importorskip("mlx.core")`：没装 MLX 就整文件跳过，不是收集错误）。

验证点：① 无卡用例在没有任何加速器运行时的环境里全部通过；② 有卡用例是 skipped 而不是 error；③ mock 标定在容器里仍然 < 10%（基准客户端直连，不进系统代理）；④ 后端抽象在缺运行时的机器上构造不炸（懒加载），detect() 落到 cpu。

