# 08 · GPU Pod 调度：恰好满足则 Running，超卖则 Pending

> 资源可见之后，Pod 能不能跑起来取决于**调度器的过滤逻辑**。本实验构造
> 一对对照 Pod：一个恰好满足（1 卡 ≤ 容量 4），一个超卖（8 卡 > 全部
> 容量）——Running 与 Pending 的分野就是调度器的工作原理。

## 1. 为什么需要它

- **调度失败的归因是排障第一现场**：`FailedScheduling` 事件里的
  "Insufficient nvidia.com/gpu" 就是生产 GPU Pod 排障的最常见原因；
- **requests/limits 语义的实测**：request 是调度的依据，limit 是运行时
  的上限——两者分离是 K8s 资源模型的核心设计。

## 2. 真实输出

```
POD            PHASE      节点
gpu-fit        Running    ai-infra-control-plane
gpu-oversold   Pending    

[归因] 超卖 Pod 的调度失败事件：
  Warning  FailedScheduling  0/1 nodes are available:
  1 Insufficient nvidia.com/gpu. preemption: 0/1 nodes are available
```

**解读**：容量 4 卡，1 卡请求被满足（Running），8 卡请求超过全部容量 →
调度器过滤掉所有节点 → Pending。生产排障第一件事就是看这个事件。

## 3. 快速开始

```bash
cd infra/08_gpu_scheduling
./gpu_scheduling.sh observe   # 自动重建集群（如需）→ 对比实验
./gpu_scheduling.sh clean     # 删除实验 Pod
```

## 4. CUDA↔K8s 对照

| 真实 GPU 集群 | 本实验仿真 |
|---|---|
| Pod requests nvidia.com/gpu: 1 | 完全一致 |
| 节点 capacity 由 device plugin 上报 | 由 node patch 注入 |
| 调度器过滤逻辑（fit predicate） | 完全一致 |
| 超卖 → FailedScheduling 事件 | 完全一致 |

## 5. 坑清单

- kubectl 1.33 拒绝 `--overrides` 的单引号伪 JSON——用 YAML 文件 apply；
- `kubectl get node -o json` 在无 context 时返回空——脚本要先校验
  集群在线再操作，缺失时自动重建；
- Pod 删除用 `--now`：默认优雅删除等 30 秒。

## 6. 文件结构

```
infra/08_gpu_scheduling/
├── README.md
├── gpu_scheduling.sh       # 主演示脚本
├── configs/gpu-pod.yaml    # 对照 Pod 定义（声明式）
```

## 7. 深入要点

**Q1：为什么恰好满足的 Pod 也是 Running 而非"刚好卡在边缘"？**
1 ≤ 4，调度器一次过滤即通过。只有当请求逼近总容量时才会出现调度延迟
（调度器要做装箱计算）。实验 09 的队列场景会把这种边缘情况放大。

**Q2：生产中 GPU Pod Pending 的排障流程是什么？**
kubectl describe pod → 看 FailedScheduling 事件 → 通常三种原因：
节点 GPU 不足（本实验）、Pod 的 nodeSelector 不匹配、或 taint 不兼容。
事件信息直接指向根因。

**Q3：preemption 是什么？**
高优先级 Pod 可以驱逐低优先级 Pod 来腾出资源。事件里
"No preemption victims found" 说明当前没有可驱逐的低优先级 Pod。

## 8. 总结

GPU Pod 调度的核心逻辑实测完毕：资源可见 → 请求匹配 → 调度成功或
Pending 并归因。下一实验引入 Kueue 做批量任务排队。
