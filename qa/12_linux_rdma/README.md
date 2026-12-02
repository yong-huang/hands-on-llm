# 12 · Linux 容器与 RDMA 拓扑：测试对象换到 Linux 服务器上，你要懂什么

> JD 里的「熟悉 RDMA / GPU 拓扑」不是让你会装网卡，而是出问题时知道往哪看。本篇在 Mac 上把
> 三件事做成可跑的：RDMA 的 QP / MR / CQ 语义（模拟器 + 14 条用例）、服务日志分析（造一份带
> 故障的日志再从中定位）、Linux 行为差异（Ubuntu 24.04 容器实测）。

## Background

推理芯片的软件栈跑在 Linux 服务器上：多卡互联靠 NVLink（机内）与 RDMA（跨机），性能问题里
一大类是「数据没走到位」——集合通信退到 PCIe、网卡绑错 NUMA、QP 状态机没走完。测试开发
不一定配这些硬件，但必须懂这些概念，否则日志和监控都读不懂。

另一个现实：开发在 Mac，测试对象在 Linux。glibc 版本、/proc 采样、工具链的有无都会造成
"我这能跑、那不能跑"。把这种环境差异提前暴露，是环境类测试的价值。

## What

- **RDMA 语义模拟器** `12_linux_rdma/rdma_sim.py`（纯 Python）：QP 状态机（RESET→INIT→RTR→RTS，
  只进不退）、MR 注册与 lkey/rkey、WRITE 与 SEND/RECV 两种语义、CQ 完成队列与门铃时序、
  状态码（OK / LOC_PROT_ERR / REMOTE_ACCESS_ERR / NO_RECV_BUF / CQ_OVERRUN）。
- **14 条用例** `qa/tests/test_rdma_sim.py`：状态机跳级拒绝、越界保护、rkey 翻译失败、
  没贴 recv 缓冲、门铃不敲不执行、完成顺序、CQ 溢出……每条对应真机上的一类故障。
- **服务日志工具**：`loggen.py` 造 400 请求的访问日志（泊松到达、1% 5xx、3% 慢请求），
  `logcheck.py` 算吞吐 / 分位数 / 错误率，标出「错误集中时段」与「慢 5 倍以上的离群请求」。
- **Linux 容器实测** `env_setup.sh`：Ubuntu 24.04 容器里确认 /proc/meminfo、ps 采样可用、
  rdma-core（libibverbs）缺席——宿主机与容器的行为差异写进 `tmp/` 的检查输出。
- **拓扑速记** `topology.md`：NVLink / RDMA / PCIe 三层的连接图、六类拓扑问题与测试抓法、
  真机命令清单（ibstat、nvidia-smi topo -m、nccl-tests、numactl）。

## When to Use

- 给推理集群写环境验收 / 拓扑检查脚本前，先用模拟器把概念对齐。
- 压测或长稳之后，服务端日志是「最不会骗人的证据」——logcheck 的三个问题（吞吐、分位数、
  错误集中时段）就是分析模板。
- 从 Mac 开发切到 Linux 部署前，跑一遍容器检查，把"工具在不在"提前变成已知项。

## Quick Start

```bash
cd qa/12_linux_rdma
./env_setup.sh all                        # Ubuntu 24.04 容器检查 + 宿主机侧模拟器与日志演练
# 单独跑：
PYTHONPATH=. python loggen.py --requests 400 --out tmp/serving.log
PYTHONPATH=. python logcheck.py tmp/serving.log
cd .. && python -m pytest tests/test_rdma_sim.py -m nocard -q     # 14 条全绿
```

logcheck 的输出（实测，种子 7）：

```text
窗口 2026-12-02 17:44:05 → 2026-12-02 18:43:59  请求 400（5xx 5，错误率 1.25%）
时长 p50 3.26s  p90 4.64s  p99 15.83s | TTFT p50 805ms  p99 6263ms
错误分散：无单秒 ≥2 个 5xx 的集中时段
慢 5 倍以上的离群请求 3 条（前 10）：... 16.5s，... 16.7s，... 17.3s
结论：错误率 1.25%（上限 2.0%）——通过
```

## How It Works

### 模拟器与真 RDMA 的对应

| 模拟器 | 真硬件 | 抓的故障 |
|:---|:---|:---|
| `Qp.modify(RESET→INIT→RTR→RTS)` | ibv_modify_qp | 状态机没走完链路起不来（测试点 5） |
| `reg_mr` 的 lkey/rkey | ibv_reg_mr | rkey 不对 → LOC_PROT_ERR，内存不被碰 |
| `post_send` 只挂队、`ring_doorbell` 才执行 | MMIO doorbell | 提交了没敲门铃，完成永远不来 |
| WRITE 直写对端内存 | RDMA WRITE | 越界 / 对端 MR 未开放写 → 保护错 |
| SEND 必须对端先 post_recv | RDMA SEND/RECV | RR 贴少了 → NO_RECV_BUF |
| CQ 满再完成 → CQ_OVERRUN | IBV_WC 系列状态 | 完成队列深度规划不足 |

用例与真实故障的映射举例：`test_qp_must_walk_states_in_order` 对应「重启后链路起不来先查
QP 状态」；`test_cq_overflow_records_overrun_not_silently_drops` 对应「长跑后吞吐下降先查
CQ 深度」。

### 日志分析回答的三个问题

1. **服务了多少、吞吐多少**：解析 access log 的请求行，窗口 + 计数 + 5xx 占比。
2. **延迟分布**：时长与 TTFT 的 p50 / p90 / p99——p99 与 p50 的比值是"卡顿感"的粗指标。
3. **坏在哪一刻**：按秒聚合 5xx，任何一秒 ≥2 个就报「错误集中时段」，配合系统事件对时间轴。

   离散的 5xx 更像业务错误，集中的 5xx 更像环境故障。

### 容器实测暴露的环境差异（Ubuntu 24.04，OrbStack）

- 基镜像**没有 python3**：CI 容器必须自带依赖——"我这能跑"的第一课。
- `/proc/meminfo`、`ps` 行为与 macOS 不同：任何按 `/proc` 采样的监控代码要在容器里复测。
- `ldconfig -p | grep libibverbs` 为 0：rdma-core 不在，所有 ibv_* 工具链的缺失路径要测
  "报错是否清晰"，而不是等用户撞上。

## Pitfalls & Q&A

**Q: 没有真 RDMA 网卡，模拟器学到的会不致错吗？**
概念层（状态机、key、完成语义）与 libibverbs 一一对应，名字都对齐（OK/LOC_PROT_ERR…）。

没建模的部分明确不做：内存注册上限、多 QP 路由、拥塞控制。这些去真环境验证（topology.md
有命令清单），模拟器只负责"把语义摆上桌面"。

**Q: loggen 的错误率 1% 会不会太少？**
可以调 `--error-rate`。1% 是"健康服务"的常见量级；把 `--max-err-rate` 收紧到 0.5% 再跑，
分析器会判超限——阈值是业务口径，工具只负责如实计算。

**Q: 为什么模拟器测试放 qa/tests/ 而不是 12_linux_rdma/tests/？**
qa/ 的 pytest.ini 统一收 `tests/`，`-m nocard` 一条命令跑全部无卡用例（含这 14 条）；CI 分层
不该因为目录而出现第二套入口。实验目录里只放工具与文档。

**Q: 真机上第一件事跑什么？**
`nvidia-smi topo -m`（GPU 互联矩阵，看 NV# 与 PIX/PXB/SYS 的距离）和 `ibstat`（RDMA 端口
State 是否 Active）。两台机器跑同样的集合通信测试带宽差一个数量级，多半是这两张图不一样。
