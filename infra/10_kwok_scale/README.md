# 10 · KWOK 模拟大规模 GPU 集群：100 个节点的调度压力测试

> 没有真实 GPU 集群也能学调度？KWOK（Kubernetes WithOut Kubelet）在 Mac 上模拟 100 个 8 卡 GPU 节点——节点是假的，**调度器是真的**。通过批量提交 GPU Pod（Pod：Kubernetes 的最小调度单元，一组一起部署的容器），观察调度器在 800 卡容量下的分配与耗尽行为。

## Background

调度器行为的验证通常需要规模：几十上百个节点、成百上千个 Pod，才能看到容量耗尽时的 Pending 潮（Pending：Pod 找不到可用资源而排队等待的状态，大量 Pod 同时积压即「潮」）与调度吞吐极限。

真实 GPU 集群按卡计费，拿来做调度实验是奢侈的。本实验里 100 个节点 × 8 卡 = 800 卡，提交足够多的占卡 Pod 后，超出容量的部分会批量停在 Pending。

Kind（实验 07-09 用的本地集群）帮不上这个忙：每个节点是真实 Docker 容器，100 个节点就是 100 个容器的开销，且它验证的是端到端功能而非规模。

KWOK（Kubernetes WithOut Kubelet）为此而生：节点只存在于 etcd（K8s 的存储层）里，没有 kubelet（每个真实节点上运行的代理进程，负责在本节点拉起并管理容器）、不执行容器，但调度器眼里它们与真节点无异——大规模调度测试不需要真集群。

## What

KWOK 集群 = 假节点 + 真调度器：节点对象由 KWOK 创建并注入资源容量，Pod 提交后调度器真实地做过滤与绑定，KWOK controller 再模拟 Pod 的状态变化（Pending → Running）。

可以把 KWOK 想象成航空管制模拟机：塔台（调度器）是真的，跑道（节点）是屏幕上的假目标——管制的每一个决策动作都被真实执行。但和模拟机不同的是，屏幕上的「航班落地」没有任何货物被真的搬动——它验证的是调度，不是运输。

| | Kind | KWOK |
|---|---|---|
| 节点实现 | 真实 Docker 容器（有 kubelet） | 纯 etcd 假节点（无 kubelet） |
| Pod 执行 | 真正运行容器 | 只记录状态不执行 |
| 适用场景 | 端到端功能验证 | 大规模调度/压力测试 |

## When to Use

典型场景：

- 容量规划演练：观察 800 卡容量被逐渐占满时的 Pending 潮，建立 GPU 集群容量直觉；
- 调度器压力测试：测调度吞吐、Pending 率、事件延迟；
- 集群管理学习：无真实集群条件下练习大规模节点/Pod 操作。

何时不用它：

- 需要验证容器真的能跑（功能测试）→ 用 Kind 或真集群；
- 单节点小规模实验 → Kind 更直接。

| 指标 | 含义 |
|---|---|
| 调度吞吐 | 单位时间成功绑定的 Pod 数 |
| Pending 率 | 资源不足时的排队比例 |
| 事件延迟 | 从 Pod 提交到产生 FailedScheduling（调度失败事件：Pod 无法绑定节点时调度器产生的事件）的间隔 |

## Quick Start

前置条件：已通过 `brew install kwok` 安装 kwokctl（脚本只校验不安装，缺失会直接报错退出），并已安装 kubectl 与 Docker；创建大规模集群需等待 API Server（Kubernetes 集群的统一请求入口）同步。

```bash
cd infra/10_kwok_scale
./kwok_sim.sh             # 默认 all：创建模拟集群 → 提交 GPU Pod → 观察
./kwok_sim.sh clean       # 销毁模拟集群
```

实测结果（真实数据，Apple M5 Pro / kwokctl 0.8.0）：

```
Ready 节点：100（其中 GPU 节点已注入容量）   ← 集群总容量 800 卡
提交 50 个 GPU Pod（每 Pod 1 卡）
Running：50 / 50        ← 全部调度成功
资源耗尽：100 个 8 卡 Pod 压穿容量（总需求 850 卡 > 800 卡）
8 卡 Pod：Running 74 / 100，Pending 26
```

诚实预期：Pod 状态由 KWOK controller 模拟而非真实执行——本实验验收的是调度行为（分配、过滤、排队），不是容器功能。

74 而非理论值 93（750 可用卡 ÷ 8）的原因：调度器默认打分把 Pod 摊开到全部节点，50 个 train-job 占掉 50 个节点的 1 卡后，这些节点各剩 7 卡装不下整 8 卡的 hog——**碎片化让可放置位置先于容量耗尽**，这正是大规模集群的真实痛点。

## How It Works

### 模拟链路

脚本创建 100 个 KWOK 节点，逐个 patch 注入 nvidia.com/gpu=8 的容量（JSON Patch 路径中的 `/` 需转义为 `~1`）；

随后批量提交 GPU Pod，调度器在 800 卡容量下做真实的过滤与绑定，容量耗尽后新 Pod 进入 Pending——实验 08 的单 Pod 逻辑在规模下的重演。

### 与实验 07-09 的关系

实验 07 的 node patch、实验 08 的调度过滤、实验 09 的配额排队，语义在 KWOK 集群上完全一致——KWOK 只是把「节点」从真实容器换成了 etcd 对象。三者组合起来，一台 Mac 就覆盖了从资源上报到规模压力的调度课程。

## Pitfalls & Q&A

真实踩过的坑：

- KWOK 的 fake 节点**不会真正运行 Pod**——Pod 状态由 KWOK controller 模拟，用于调度测试而非功能验证；
- node patch 注入 GPU 容量时，路径中的 `/` 需转义为 `~1`；
- 节点要靠 `kwokctl --name <集群> scale node --replicas N` 批量创建——`--name` 是全局旗标必须放在子命令前，后置时 kwokctl 会去找默认集群 `kwok` 的配置而报 `stat ~/.kwok/clusters/kwok/kwok.yaml: no such file`；
- 扩展资源（nvidia.com/gpu）的 Pod **必须同时设 requests 与 limits**——apiserver 校验「不可超卖资源必须有 limit」，只给 requests 会被拒；
- 脚本里的 `$变量` 后面**不要紧跟全角标点**（如 `$ready（`）——macOS 的 sh 是 bash 3.2 + C.UTF-8，会把多字节字符并进变量名报 `unbound variable`，要用 `${ready}（`；
- kwokctl 的配置可能残留而容器已失（宿主机重启后）——脚本先探活 API（带重试），持续不通就删除重建集群；
- 大规模集群创建需要等待 API Server 同步——批量操作间加 sleep。

**Q1：KWOK 和 Kind 能否同时运行？**
可以。两者是独立的 kube-apiserver + etcd 实例，通过 context（kubectl 的集群切换配置）切换。但注意 kubectl context 不要搞混。

**Q2：100 个节点够吗？**
KWOK 官方可模拟数千节点。100 个 8 卡 = 800 卡对本实验的「容量耗尽」教学已足够；更大规模用于性能测试而非功能验证。

**Q3：fake 节点上的 Pod 真的在跑吗？**
不在。KWOK controller 只模拟 Pod 状态变化（Pending → Running），没有真正的容器执行。这就是「调度测试」和「功能测试」的本质区别。
