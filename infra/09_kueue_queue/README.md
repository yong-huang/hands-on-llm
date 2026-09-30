# 09 · Kueue 队列调度：配额内的批量任务排队

> 多个 GPU 训练任务同时提交，但配额只够跑一部分——谁来跑、谁等待？Kueue 用 ClusterQueue（配额）+ LocalQueue（命名空间队列）+ Workload（调度单元）三层模型回答这个问题。实测：3 个各要 2 卡的 Job，4 卡配额下跑 2 个、排 1 个。

## Background

实验 08 验证了单 Pod 的调度过滤。但 AI 批任务的真实场景是：多个训练任务同时提交，配额只够跑一部分。生产集群不是「先到先得」——配额、优先级、排队策略都是核心机制。

K8s 原生的 Job 对象没有排队语义：提交就创建 Pod，挤不下就 Pending（Pod 处于「等待调度」状态，一直拿不到资源）一片。Kueue（K8s 官方的 AI 批调度组件）在 Job 之上加了一层准入控制：先查配额，够才放行。

理解这层调度的关键是 Workload 的 admit/suspend 生命周期——它就是 K8s 上跑 AI 的调度语义。

## What

Kueue 三层模型：ClusterQueue 是全局配额池（nominalQuota 声明各类资源配额）；LocalQueue 是命名空间内的队列，指向 ClusterQueue；

Workload 是 Kueue 对 Job 的包装，被 admit（准入）后 Job 才取消 suspend（挂起，即先不创建 Pod）、真正创建 Pod。

可以把 Kueue 想象成健身房的团课预约系统：会员在门店前台（LocalQueue）报名，总部（ClusterQueue）按场地配额决定哪几节课开课（admit），没排上的课保持停课（suspend）。但和预约系统不同的是，配额检查是硬性的——超配额的课永远不会「先开再说」。

| 对象 | 作用 | 实测取值 |
|---|---|---|
| ClusterQueue | 全局配额池 | nvidia.com/gpu nominalQuota: 4 |
| LocalQueue | 命名空间队列 → 指向 CQ | godot-lq → gpu-cq |
| Workload | Kueue 包装的 Job | admit → 取消 suspend |

## When to Use

典型场景：

- GPU 训练任务的配额管理：多个团队/任务共享有限算力，按配额排队；
- 学习 K8s 上的 AI 批调度语义：admit/suspend 生命周期一次看清；
- 验证排队策略：优先级、配额变更对队列的影响可实测。

何时不用它：

- 在线推理服务 → 用 HPA（自动伸缩）而非队列排队，两者在生产中并存；
- 单任务独占集群 → 不存在排队问题，原生 Job 即可。

| 调度层 | 决定什么 | 组件 |
|---|---|---|
| 准入层 | Job 能不能跑 | Kueue |
| 节点层 | Pod 落在哪个节点 | kube-scheduler |

## Quick Start

前置条件：实验 07/08 的 Kind（Kubernetes IN Docker，用容器在本地模拟 K8s 的工具）集群与 4 卡仿真容量就绪；脚本会安装 Kueue（首次约 2~3 分钟，含清单下载与镜像注入）。

```bash
cd infra/09_kueue_queue
./kueue_queue.sh           # 默认 all：安装 Kueue → 定义队列 → 3 Job 排队
./kueue_queue.sh clean     # 清理
```

真实输出：

```
ClusterQueue gpu-cq：Active（ResourceFlavor 补齐后激活）
train-1   Suspended   0/1     ← 排队中
train-2   Running     0/1     ← admit，2 卡
train-3   Running     0/1     ← admit，2 卡
```

诚实预期：3 个 Job 各要 2 卡，配额 4 卡：前 2 个 admit 消耗 4 卡，第 3 个排队。哪个先跑取决于提交顺序，排队形态稳定。

## How It Works

### 准入链路

Job 创建时打 `kueue.x-k8s.io/queue-name` 标签，Kueue 的准入 webhook（API 请求的校验钩子）自动把它包装为 Workload 并做配额检查——admit 后取消 suspend，Pod 才真正被创建。

ClusterQueue 与 ResourceFlavor（资源规格声明）等对象声明在 `tmp/kueue-resources.yaml`。

### 一个重要的坑（实测）

ClusterQueue 创建后如果缺少 ResourceFlavor，会进入 Inactive 状态（"references missing ResourceFlavor(s)"）——必须先创建 default-flavor 的 ResourceFlavor，CQ 才会变 Active。

本实验的输出第一行「ResourceFlavor 补齐后激活」就是这条链路的验证。

## Pitfalls & Q&A

真实踩过的坑：

- Job 的 queue-name 标签**必须在创建时打好**——Kueue 准入 webhook 视为不可变字段，事后 label 被拒（实测）；Job YAML 创建时同时置 `suspend: true`，由 Kueue admit 后自动恢复；
- 资源 requests 必须配 limits（Kueue 校验「非 overcommitable 资源必须设 limit」）；
- ClusterQueue 缺 ResourceFlavor → Inactive，任务永远排队不跑——helm chart 会自动建 `default-flavor`，静态清单不会，需自己声明；
- **registry.k8s.io 的 chart/blob 后端按 GeoDNS 解析**，国内常落到 Google 端点（asia-east1-docker.pkg.dev）直连超时——安装改用 GitHub release 静态清单（curl 加激进重试，直连时好时坏），镜像统一替换为 DaoCloud 全路径代理（k8s.m.daocloud.io）；
- 节点内 containerd 直连镜像源会卡死（host docker 却正常）——先 host `docker pull` 再 `docker save | ctr images import` 注入节点；`kind load docker-image` 在 OrbStack 上报 `content digest not found`，不能用；
- kueue v0.10 的 `Admitted` 条件打在 **Workload** 上（名称 `job-<job名>-<hash>`），Job 对象没有该 condition，报表要从 Workload 侧读取；
- 卸载顺序：先删两个 kueue webhook 配置再删 `kueue-system` 命名空间——否则 ns 卡 Terminating（资源清理调用打到死掉的 webhook），CQ 上的 `resource-in-use` finalizer 也无人清理；
- 本机常驻多个 kind 集群时 kubectl context 会被其他工具切走——脚本开头固定 `kind-ai-infra`，否则实验会打到别人的集群上。

**Q1：Kueue 和 kube-scheduler 的分工？**
kube-scheduler 决定 Pod 落在哪个节点；Kueue 决定 Job 什么时候被允许创建 Pod。两层调度：第一层「能不能跑」（Kueue），第二层「跑在哪」（kube-scheduler）。

**Q2：Gang Scheduling 是什么？**
分布式训练需要一组 Pod 同时启动（gang = 一伙）。Kueue 的 Workload 可以包装多个 Pod 做全有或全无的 admit——避免部分 Pod 占资源、部分排队导致死锁。本实验用单 Pod Job 演示核心概念。

**Q3：Kueue 与推理服务的关系？**
Kueue 主要面向批任务（训练/离线推理）。在线推理服务用 HPA（Horizontal Pod Autoscaler，水平自动伸缩器）自动伸缩而非队列排队。生产集群通常两者并存：批任务走 Kueue，在线服务走 HPA。
