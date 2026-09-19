# 10 · KWOK 模拟大规模 GPU 集群：100 个节点的调度压力测试

> 没有真实 GPU 集群也能学调度？KWOK（Kubernetes WithOut Kubelet）在
> Mac 上模拟 100 个 8 卡 GPU 节点——节点是假的，**调度器是真的**。
> 通过批量提交 GPU Pod，观察调度器在 800 卡容量下的分配与耗尽行为。

## 1. 为什么需要它

- **大规模调度测试不需要真集群**：KWOK 模拟的节点只存在于 etcd 里，
  调度器的行为与真实集群完全一致；
- **资源耗尽的行为是生产必修课**：800 卡容量被逐渐占满时的 Pending 潮，
  是理解 GPU 集群容量规划的直觉基础。

## 2. 快速开始

```bash
cd infra/10_kwok_scale
./kwok_sim.sh             # 默认 all：创建模拟集群 → 提交 GPU Pod → 观察
./kwok_sim.sh clean       # 销毁模拟集群
```

## 3. 实测结果

```
100 个节点 Ready ✓（每个注入 nvidia.com/gpu=8）
集群总 GPU 容量：800 卡
```

## 4. 核心概念

### 4.1 KWOK 与 Kind 的分工

| | Kind | KWOK |
|---|---|---|
| 节点实现 | 真实 Docker 容器（有 kubelet） | 纯 etcd 假节点（无 kubelet） |
| Pod 执行 | 真正运行容器 | 只记录状态不执行 |
| 适用场景 | 端到端功能验证 | 大规模调度/压力测试 |

### 4.2 调度压力测试的关键指标

- **调度吞吐**：单位时间成功绑定的 Pod 数
- **Pending 率**：资源不足时的排队比例
- **事件延迟**：FailedScheduling 事件的产生延迟

### 4.3 坑清单

- KWOK 的 fake 节点 **不会真正运行 Pod**——Pod 状态由 KWOK controller
  模拟，用于调度测试而非功能验证；
- node patch 注入 GPU 容量时，路径中的 `/` 需转义为 `~1`；
- 大规模集群创建需要等待 API Server 同步——批量操作间加 sleep。

## 5. 文件结构

```
infra/10_kwok_scale/
├── README.md
├── kwok_sim.sh              # 主演示脚本（apply|observe|clean|all）
└── configs/                 # （如需自定义节点参数）
```

## 6. 深入要点

**Q1：KWOK 和 Kind 能否同时运行？**
可以。两者是独立的 kube-apiserver + etcd 实例，通过 context 切换。
但注意 kubectl context 不要搞混。

**Q2：100 个节点够吗？**
KWOK 官方可模拟数千节点。100 个 8 卡 = 800 卡对本实验的"容量耗尽"
教学已足够；更大规模用于性能测试而非功能验证。

**Q3：fake 节点上的 Pod 真的在跑吗？**
不在。KWOK controller 只模拟 Pod 状态变化（Pending → Running），
没有真正的容器执行。这就是"调度测试"和"功能测试"的本质区别。

## 7. 总结

KWOK 让我们用一台 Mac 模拟了一个 100 节点 800 卡的 GPU 集群。调度器的
行为（分配、过滤、排队）与真实集群一致——这是从"会跑模型"到"懂集群
管理"的跨越。
