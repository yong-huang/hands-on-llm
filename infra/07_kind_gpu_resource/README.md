# 07 · Kind 集群 + GPU 资源上报：调度的前提

> K8s 调度的第一步是资源**可见**：节点先上报自己有什么，Pod 才能请求。
> NVIDIA device plugin 需要 N 卡驱动——Mac 没有，本实验用 node status
> patch 注入仿真 GPU 容量，调度语义与真实集群完全一致。

## 1. 为什么需要它

- **理解 K8s 资源模型**：capacity → allocatable → requests 的链路是
  GPU 调度（实验 08）和配额管理（实验 09）的地基；
- **device plugin 的本质**：向节点 status 写入扩展资源——理解这一点，
  就能看懂 NVIDIA/kueue 等所有 plugin 的工作原理。

## 2. 快速开始

```bash
cd infra/07_kind_gpu_resource
./kind_gpu_resource.sh       # 默认 all：集群创建 → GPU 注入 → Pod 调度验证
./kind_gpu_resource.sh clean # 删除集群
```

## 3. 真实输出

```
已注入仿真资源：nvidia.com/gpu = 4（节点 ai-infra-control-plane）
capacity   : 4
allocatable: 4
gpu-smoke Pod Running ✓（仿真 GPU 分配成功）
```

## 4. CUDA↔K8s 对照

| 真实集群 | 本实验仿真 |
|---|---|
| NVIDIA device plugin DaemonSet | `kubectl patch node --subresource=status` |
| 驱动上报真实 GPU 数 | 脚本注入虚拟容量 4 |
| Pod 请求 nvidia.com/gpu: 1 | 语义完全一致 |

## 5. 坑清单

- `kubectl run --overrides` 的单引号 JSON 在 kubectl 1.33 报
  Invalid JSON Patch——改用 YAML 文件 apply；
- `kubectl patch node --subresource=status` 需要 kubectl ≥ 1.24；
- Kind 节点镜像从 Docker Hub 拉取（~1GB），本机已缓存 v1.31.0。

## 6. 文件结构

```
infra/07_kind_gpu_resource/
├── README.md
├── kind_gpu_resource.sh       # 主演示脚本
├── configs/kind-cluster.yaml  # 集群名 + k8s 版本 + GPU 数量
├── tmp/gpu-smoke.yaml         # 生成的 Pod 清单
```

## 7. 深入要点

**Q1：为什么 node status 可以直接 patch？**
K8s 设计允许管理员手动修改节点 status（正常流程由 kubelet 上报）。
这个"后门"是测试与仿真的标准手法——生产禁用。

**Q2：device plugin 具体做什么？**
DaemonSet 方式部署在每个 GPU 节点上，通过 gRPC 与 kubelet 通信，
把 GPU 按插卡枚举后写入 node status 的 capacity/allocatable，
并监听 Pod 的资源分配请求做设备分配。本质：资源上报 + 分配器。

## 8. 总结

GPU 资源从"看不见"变成"看得见、要得动"。下一实验在此基础上验证
调度行为：实验 08：[GPU Pod 调度](../08_gpu_scheduling/README.md)。
