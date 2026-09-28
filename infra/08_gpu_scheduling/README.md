# 08 · GPU Pod 调度：请求装得下就跑起来，超卖则挂起

> 资源可见之后，Pod 能不能跑起来取决于**调度器的过滤逻辑**。本篇构造一对对照 Pod：一个恰好满足（1 卡 ≤ 容量 4），一个超卖（8 卡 > 全部容量）——Running（Pod 被调度并正常运行的状态）与 Pending（Pod 挂起、等待调度的状态）的分野就是调度器的工作原理。

## Background

实验 07 让节点「看得见」GPU 容量。下一个问题是调度器怎么用它：Pod 声明资源请求后，调度器逐节点过滤，全部不满足就挂起（Pending）。

这个过滤逻辑平时不可见，直到生产排障的第一现场：`FailedScheduling`（调度失败时调度器发出的告警事件）里的 "Insufficient nvidia.com/gpu"（GPU 资源不足）是 GPU Pod 最常见的报错。没有亲手触发过它，排障时就要现场补课。

本篇用一对对照 Pod 把两种结局一次造出来：恰好满足的 Running、超卖的 Pending——调度器的工作原理从抽象规则变成亲眼所见。

## What

调度器按 requests（Pod 声明的资源需求，调度的依据）逐节点过滤：请求 ≤ allocatable 的节点是候选，没有候选则 Pod 进入 Pending 并产生 FailedScheduling 事件。

可以把调度器想象成给旅客分房的前台：订单（requests）超过所有门店的空房（allocatable）就只能让客人等待（Pending）。但和前台不同的是，调度器不会讨价还价——过滤是硬门槛，差一点也是全部拒绝。

| 概念 | 含义 | 本篇取值 |
|---|---|---|
| requests | 调度依据 | 1 卡 / 8 卡 |
| fit 过滤 | 请求 ≤ allocatable | 4 卡容量 |
| Pending + 事件 | 无节点可放的结局 | 超卖 Pod |

## When to Use

典型场景：

- 学习/验证调度器的过滤语义：Running 与 Pending 的分野一次看清；
- 排障演练：亲手触发 FailedScheduling，学会从事件读出根因；
- 理解 requests/limits 分离：request 管调度，limit（运行时上限）管执行。

何时不用它：

- 已熟悉 K8s 调度 → 直接进入实验 09 的队列场景；
- 没有 K8s 底座 → 先做实验 07。

替代方式对比：直接在真实集群提交一个超卖 Pod 再 `kubectl describe` 也能看到同样的 FailedScheduling——本篇用 Kind 仿真集群的价值是可反复重建、不占真实 GPU；手头有空闲 GPU 集群时，真实环境排障演练效果等价。

| 结局 | 条件 | 表现 |
|---|---|---|
| Running | requests ≤ allocatable | 分配成功 |
| Pending | requests 超过全部节点 | FailedScheduling 事件 |

## Quick Start

前置条件：实验 07 的 Kind 集群与注入的 4 卡仿真容量就绪（脚本会自动重建缺失的集群）。

```bash
cd infra/08_gpu_scheduling
./gpu_scheduling.sh observe   # 自动重建集群（如需）→ 对比实验
./gpu_scheduling.sh clean     # 删除实验 Pod（用 --now，跳过 30 秒优雅期）
```

真实输出：

```
POD            PHASE      节点
gpu-fit        Running    ai-infra-control-plane
gpu-oversold   Pending    

[归因] 超卖 Pod 的调度失败事件：
  Warning  FailedScheduling  0/1 nodes are available:
  1 Insufficient nvidia.com/gpu. preemption: 0/1 nodes are available
```

诚实预期：容量 4 卡，1 卡请求被满足（Running），8 卡请求超过全部容量 → 调度器过滤掉所有节点 → Pending。生产排障第一件事就是看这个事件。

## How It Works

### CUDA↔K8s 对照

| 真实 GPU 集群 | 本实验仿真 |
|---|---|
| Pod requests nvidia.com/gpu: 1 | 完全一致 |
| 节点 capacity 由 device plugin（节点上负责向 K8s 上报 GPU 数量的插件）上报 | 由 node patch（直接修改节点对象字段）注入 |
| 调度器过滤逻辑（fit predicate：逐节点检查资源是否装得下的判定步骤） | 完全一致 |
| 超卖 → FailedScheduling 事件 | 完全一致 |

### 对照实验的构造

对照 Pod 定义声明在 `configs/gpu-pod.yaml`：两个 Pod 只有 requests 不同（1 卡 vs 8 卡），其余完全一致——控制变量让 Running/Pending 的分野只能归因于资源请求。

事件文本里的 "Insufficient nvidia.com/gpu" 直接指出根因，排障时按图索骥。

## Pitfalls & Q&A

真实踩过的坑：

- kubectl 1.33 拒绝 `--overrides` 的单引号伪 JSON——用 YAML 文件 apply；
- `kubectl get node -o json` 在无 context 时返回空——脚本要先校验集群在线再操作，缺失时自动重建；
- Pod 删除用 `--now`：默认优雅删除等 30 秒。

**Q1：为什么恰好满足的 Pod 也是 Running 而非「刚好卡在边缘」？**
1 ≤ 4，调度器一次过滤即通过。只有当请求逼近总容量时才会出现调度延迟（调度器要做装箱计算）。实验 09 的队列场景会把这种边缘情况放大。

**Q2：生产中 GPU Pod Pending 的排障流程是什么？**
kubectl describe pod → 看 FailedScheduling 事件。

通常三种原因：节点 GPU 不足（本篇）、Pod 的 nodeSelector（指定节点标签的约束）不匹配、或 taint（节点排斥性标记）不兼容。事件信息直接指向根因。

**Q3：preemption 是什么？**
高优先级 Pod 可以驱逐低优先级 Pod 来腾出资源（抢占）。事件里 "No preemption victims found" 说明当前没有可驱逐的低优先级 Pod。
