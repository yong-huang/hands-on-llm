# 集群拓扑速记（RDMA / GPU 互联，用本机能观察到的对应物做注脚）

为什么测试开发要懂拓扑：性能问题里有一大类不是「算得慢」而是「数据没走到位」——跨机梯度同步慢、
多卡集合通信被打到 PCIe 上、网卡绑错 NUMA。定位这些问题的第一步是看懂机器的连接图。

## 一张 8 卡 H100 服务器的连接层次

```
 node0                                    node1
 ┌──────────────────────────┐            ┌──────────────────────────┐
 │  GPU0 ─ NVLink ─ GPU1    │            │  GPU4 ─ NVLink ─ GPU5    │
 │    │ \        / │        │            │    │ \        / │        │
 │    │  NVSwitch─ │        │   RDMA     │    │  NVSwitch─ │        │
 │  GPU3 ─ NVLink ─ GPU2    │  (400Gb    │  GPU7 ─ NVLink ─ GPU6    │
 │    │            │        │  Infini-   │    │            │        │
 │  PCIe ── NIC0 ──┴─ CPU0  │   Band)    │  PCIe ── NIC0 ──┴─ CPU0  │
 │      ── NIC1 ───── CPU1  │ <───────>  │      ── NIC1 ───── CPU1  │
 └──────────────────────────┘            └──────────────────────────┘
```

- **NVLink / NVSwitch**：同节点 GPU 间的高速互联（H100 一代 ~900 GB/s 双向），集合通信（NCCL）
  优先走这里。对应本机：M 系列芯片的**统一内存**——GPU 与 CPU 共享同一份内存，`mx.array` 不需要
  拷贝，这就是「带宽无穷大的 NVLink」的教学替身。
- **RDMA 网卡（RNIC）**：跨节点的内存直读写。内核旁路（kernel bypass）：用户态直接下发 WR，
  硬件完成 DMA 后写 CQ，全程不进内核。对应本机：没有这块硬件 → `rdma_sim.py` 把
  QP / MR / rkey / CQ 的语义做成可跑的模型；有 OrbStack Linux 容器 → `env_setup.sh` 验证
  「rdma-core 缺席时的报错路径」。
- **PCIe**：GPU ↔ 网卡 ↔ CPU 的总线。NCCL 拿不到 NVLink 时退到 PCIe，带宽差一个数量级——
  「拓扑检测」就是提前发现这种退化。

## 常见拓扑问题与测试视角

| 现象 | 根因方向 | 测试怎么抓 |
|:---|:---|:---|
| 集合通信带宽只有理论值 1/10 | 环走了 PCIe / 走了 TCP（没有 RDMA） | 对比 `nccl-tests` 的 busbw 与 NVLink 理论值；本机对比模拟器里 WRITE 与 SEND 的路径差异 |
| 跨机延迟忽高忽低 | 网卡与 GPU 不在同 NUMA，中断跨 socket | `numactl --hardware`；压测时分 NUMA 部署再对比 |
| 大消息 OOM / 挂死 | MR 注册过多（pinned memory 上限） | `rdma_sim` 的 MR 越界 / CQ 溢出用例就是这类边界的缩小版 |
| 重启后链路起不来 | QP 状态机没走完（INIT→RTR→RTS） | `rdma_sim` 的 `test_qp_must_walk_states_in_order` |
| 长跑后吞吐下降 | 链路重传（RoCE 拥塞）或网卡丢包 | 服务日志分析 `logcheck.py`：错误集中时段 + 离群请求 |

## 本机演练清单

1. `rdma_sim.py`：12+ 条用例覆盖状态机、rkey、越界、SEND/RECV、CQ 溢出（`pytest tests/test_rdma_sim.py -m nocard`）。
2. `loggen.py` + `logcheck.py`：造一份带 1% 5xx 与 3% 慢请求的服务日志，分析器给出分位数与错误集中时段。
3. `env_setup.sh`：Ubuntu 24.04 容器里确认观测手段（/proc/meminfo、ps）与 rdma-core 缺席的报错路径——
   把「换台 Linux 机器我的工具还能跑吗」提前暴露。

## 真机上的对应命令（读会即可，本机没有）

```bash
ibstat                      # 网卡状态（Rate、State: Active）
ibv_devinfo                 # 设备与端口详情
nvidia-smi topo -m          # GPU 互联矩阵（NV# = NVLink 条数，PIX/PXB/SYS = PCIe 距离）
nccl-tests/all_reduce_perf -b 8 -e 2G -g 8     # 集合通信带宽（看 busbw 列）
numactl --hardware          # NUMA 拓扑（网卡中断绑核用）
perf query -e ibv_poll_cq   # 用户态轮询 CQ 的热点分析
```
