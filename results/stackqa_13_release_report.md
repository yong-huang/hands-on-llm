# 版本测试报告（stackqa-20261202）

- 结论：**NO-GO**，原因 [compat] 兼容性矩阵通过率：实测 15/21（71%），要求 ≥ 80%；[stability] 长稳错误率：实测 20.9672%（5220/24896），要求 < 0.1%；[stability] 长稳 TTFT 首尾漂移：实测 +29.6%，要求 < 20%
- 环境：-；代码版本：fa479cc；生成时间：2026-12-02 23:48:42

## 门禁

| 类别 | 准则 | 实测 | 要求 | 结论 |
|:---|:---|:---|:---|:---:|
| function | 用例全部通过 | 505/505 | 100% | ✅ |
| precision | 变异体用例在跑 | 1 个文件 | ≥ 1 | ✅ |
| precision | 精度异常定位演练命中 | 5/5 | 100% | ✅ |
| compat | 兼容性矩阵通过率 | 15/21（71%） | ≥ 80% | ❌ |
| performance | TTFT 相对基线的回归 | +0.0% | ≤ 10% | ✅ |
| performance | TPOT 相对基线的回归 | +0.0% | ≤ 10% | ✅ |
| stability | 长稳错误率 | 20.9672%（5220/24896） | < 0.1% | ❌ |
| stability | 长稳 RSS 斜率 | +31.6 MB/h（R² 0.302） | < 20 MB/h | ✅ |
| stability | 长稳输出质量一致率 | 100% | ≥ 95% | ✅ |
| stability | 长稳 TTFT 首尾漂移 | +29.6% | < 20% | ❌ |
| defects | 未关闭的 P0 缺陷 | 0 个 | ≤ 0 | ✅ |
| defects | 未关闭的 P1 缺陷 | 0 个 | ≤ 0 | ✅ |
| defects | 未关闭的 P2 缺陷 | 1 个 | ≤ 5 | ✅ |

## 缺陷

| 缺陷 | 严重级 | 状态 | 标题 |
|:---|:---:|:---|:---|
| BUG-001 | P2 | open | 实验室机器上 8 并发偶发 1 个请求断连（复现率约 5%，未定位） |
| BUG-002 | P2 | deferred | 续写接口在数数 prompt 之外的长输出长度不可控（已知限制） |
| BUG-003 | P3 | closed | 数据卡里千分位超差占比列在小屏幕上换行 |

## 覆盖

共 505 条用例，失败 0，跳过 0；按文件：test_mutants 4，test_nocard.test_bench_nocard 11，test_nocard.test_compare_nocard 19，test_nocard.test_platform_nocard 12，test_nocard.test_soak_nocard 8，test_ops 420，test_perf_gate 1，test_platform_gpu 6，test_rdma_sim 14，test_release_gate 3，test_shared_kernel 2，test_tolerance 2，test_trace_tools 3
