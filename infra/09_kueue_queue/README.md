# 09 · Kueue 队列调度：配额内的批量任务排队

> 多个 GPU 训练任务同时提交，但配额只够跑一部分——谁来跑、谁等待？
> Kueue 用 ClusterQueue（配额）+ LocalQueue（命名空间队列）+ Workload
> （调度单元）三层模型回答这个问题。实测：3 个各要 2 卡的 Job，4 卡配额
> 下跑 2 个、排 1 个。

## 1. 为什么需要它

- **AI 批任务的调度不是"先到先得"**：配额、优先级、排队策略都是生产
  集群的核心机制；
- **Kueue 是 K8s 官方 AI 批调度方案**：理解 Workload 的 admit/suspend
  生命周期，就是理解 K8s 上跑 AI 的调度语义。

## 2. 真实输出

```
ClusterQueue gpu-cq：Active（ResourceFlavor 补齐后激活）
train-1   Suspended   0/1     ← 排队中
train-2   Running     0/1     ← admit，2 卡
train-3   Running     0/1     ← admit，2 卡
```

3 个 Job 各要 2 卡，配额 4 卡：前 2 个 admit 消耗 4 卡，第 3 个排队。

**一个重要的坑（实测）**：ClusterQueue 创建后如果缺少 ResourceFlavor，
会进入 Inactive 状态（"references missing ResourceFlavor(s)"）——
必须先创建 default-flavor 的 ResourceFlavor，CQ 才会变 Active。

## 3. 快速开始

```bash
cd infra/09_kueue_queue
./kueue_queue.sh           # 默认 all：安装 Kueue → 定义队列 → 3 Job 排队
./kueue_queue.sh clean     # 清理
```

## 4. Kueue 三层模型

| 对象 | 作用 | 实测 |
|---|---|---|
| ClusterQueue | 全局配额池 | nvidia.com/gpu nominalQuota: 4 |
| LocalQueue | 命名空间队列 → 指向 CQ | godot-lq → gpu-cq |
| Workload | Kueue 包装的 Job | admit → 取消 suspend |

Job 创建时打 `kueue.x-k8s.io/queue-name` 标签，Kueue 自动包装为
Workload 并做配额检查——admit 后取消 suspend，Pod 才真正被创建。

## 5. 坑清单

- Job 的 queue-name 标签**必须在创建时打好**——Kueue 准入 webhookeeper
  视为不可变字段，事后 patch 被拒（实测）；
- 资源 requests 必须配 limits（Kueue 校验"非 overcommitable 资源
  必须设 limit"）；
- ClusterQueue 缺 ResourceFlavor → Inactive，任务永远排队不跑。

## 6. 深入要点

**Q1：Kueue 和 kube-scheduler 的分工？**
kube-scheduler 决定 Pod 落在哪个节点；Kueue 决定 Job 什么时候被允许
创建 Pod。两层调度：第一层"能不能跑"（Kueue），第二层"跑在哪"
（kube-scheduler）。

**Q2：Gang Scheduling 是什么？**
分布式训练需要一组 Pod 同时启动（ gang = 一伙）。Kueue 的 Workload
可以包装多个 Pod 做全有或全无的 admit——避免部分 Pod 占资源、部分
排队导致死锁。本实验用单 Pod Job 演示核心概念。

**Q3：Kueue 与推理服务的关系？**
Kueue 主要面向批任务（训练/离线推理）。在线推理服务用 HPA 自动伸缩
而非队列排队。生产集群通常两者并存：批任务走 Kueue，在线服务走 HPA。

## 7. 文件结构

```
infra/09_kueue_queue/
├── README.md
├── kueue_queue.sh           # 主演示脚本（apply|observe|clean|all）
├── tmp/kueue-resources.yaml # CQ + LQ + ResourceFlavor
├── tmp/kueue-jobs.yaml      # 3 个排队 Job
```

## 8. 总结

Kueue 的配额排队语义实测完毕：Admitted / Suspended 的生命周期清晰，
ResourceFlavor 是激活的前置条件。下一实验跳出单集群，用 KWOK 模拟
100 节点的规模压力：实验 10：[KWOK 模拟集群](../10_kwok_scale/README.md)。
