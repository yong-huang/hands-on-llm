# 07 · Kind 集群 + GPU 资源上报：调度的前提

> K8s 调度的第一步是资源**可见**：节点先上报自己有什么，Pod 才能请求。NVIDIA device plugin（设备插件：GPU 厂商提供的上报程序，把 GPU 数量写进节点信息）需要 NVIDIA 显卡驱动——Mac 没有，本篇用 node status patch 注入仿真 GPU 容量，调度语义与真实集群完全一致。

## Background

Kubernetes（K8s，容器编排系统）按资源调度：Pod（最小调度单元）声明它需要多少 CPU/内存/扩展资源，调度器找满足条件的节点放上去。

这一切的前提是节点如实上报自己有什么——「capacity → allocatable → requests」的链路是 GPU 调度（实验 08）和配额管理（实验 09）的地基。

真实集群里 GPU 上报由 NVIDIA device plugin（以 DaemonSet——每个节点各跑一份的常驻组件——方式部署）完成，它要求 NVIDIA 显卡驱动。Mac 上没有这条路，学习通常就断在这里。

K8s 留了一个标准后门：管理员可以手动 patch 节点的 status（正常由 kubelet——每个节点上负责管理容器的代理进程——上报）。本篇用它注入仿真 GPU 容量，配合 Kind（Kubernetes in Docker，用容器模拟节点的本地集群），在没有 N 卡的 Mac 上完整走通 GPU 资源模型。

## What

本篇搭起两样东西：一个 Kind 集群（本地、免安装的单节点 K8s），和注入到节点 status 的仿真 GPU 资源（nvidia.com/gpu = 4）。

可以把资源上报想象成酒店前台挂牌「本店有空房 4 间」：调度器是拿着订单找房间的礼宾。但和挂牌不同的是，allocatable（可分配量）由系统从 capacity（总容量）扣除预留计算得出——数字之间有账本关系，不是随手写。

| 概念 | 含义 | 本篇取值 |
|---|---|---|
| capacity | 节点总容量 | nvidia.com/gpu = 4 |
| allocatable | 可分配量 | 4 |
| requests | Pod 申请量 | gpu-smoke 申请 1 |

## When to Use

典型场景：

- 学习 K8s GPU 调度语义：没有 GPU 机器也能完整走「上报 → 请求 → 分配」链路；
- 理解 device plugin 的本质（向节点 status 写入扩展资源），进而看懂 NVIDIA/kueue 等插件；
- 为实验 08/09 的调度与配额实验搭好集群底座。

何时不用它：

- 有真实 GPU 集群 → 直接用 device plugin，不需要仿真注入；
- 不涉及资源调度的学习 → 普通单容器即可。

| 方式 | GPU 来源 | 语义 |
|---|---|---|
| NVIDIA device plugin | 驱动枚举真实 GPU | 生产标准 |
| node status patch（本篇） | 脚本注入虚拟容量 | 仿真，调度语义一致 |

## Quick Start

前置条件：Docker Desktop 运行中（Kind 节点是 Docker 容器）；Kind 节点镜像约 1GB，首次会拉取。

```bash
cd infra/07_kind_gpu_resource
./kind_gpu_resource.sh       # 默认 all：集群创建 → GPU 注入 → Pod 调度验证
./kind_gpu_resource.sh clean # 删除集群
```

真实输出：

```
已注入仿真资源：nvidia.com/gpu = 4（节点 ai-infra-control-plane）
capacity   : 4
allocatable: 4
gpu-smoke Pod Running ✓（仿真 GPU 分配成功）
```

诚实预期：集群创建与镜像拉取首次约几分钟；Pod 进入 Running 即验收通过——容器本身没有真 GPU 可用，验收的是调度语义（资源被成功分配）。

## How It Works

### CUDA↔K8s 对照

| 真实集群 | 本实验仿真 |
|---|---|
| NVIDIA device plugin DaemonSet | `kubectl patch node --subresource=status` |
| 驱动上报真实 GPU 数 | 脚本注入虚拟容量 4 |
| Pod 请求 nvidia.com/gpu: 1 | 语义完全一致 |

### 注入与验证的链路

脚本用 `kubectl patch node --subresource=status` 把 nvidia.com/gpu 写进节点的 capacity 与 allocatable；

随后 apply 一个请求 1 个 GPU 的 Pod 清单，调度器按注入的容量完成分配——Pod Running 就是「看得见、要得动」的证据。集群名、k8s 版本与 GPU 数量声明在 `configs/kind-cluster.yaml`。

## Pitfalls & Q&A

真实踩过的坑：

- `kubectl run --overrides` 的单引号 JSON 在 kubectl 1.33 报 Invalid JSON Patch——改用 YAML 文件 apply；
- `kubectl patch node --subresource=status` 需要 kubectl ≥ 1.24；
- **新建集群后立即建 Pod 会报 Forbidden: serviceaccount "default" not found**——`kind create cluster` 返回时节点已 Ready，但 default ServiceAccount 由 controller-manager 异步创建（晚数秒），脚本已改为等 SA 出现再返回（复用已有集群则无此问题）；
- Kind 节点镜像从 Docker Hub 拉取（~1GB），首次拉取耗时视网络而定；本实验使用 v1.31.0，已缓存则秒级完成。

**Q1：为什么 node status 可以直接 patch？**
K8s 设计允许管理员手动修改节点 status（正常流程由 kubelet——节点上的代理进程——上报）。这个「后门」是测试与仿真的标准手法——生产禁用。

**Q2：device plugin 具体做什么？**
DaemonSet（每个节点跑一份的常驻组件）方式部署在每个 GPU 节点上，通过 gRPC 与 kubelet（节点代理进程）通信。

它把 GPU 按插卡枚举后写入 node status 的 capacity/allocatable，通过 gRPC（一种高性能远程调用协议）与 kubelet（节点代理进程）通信，并监听 Pod 的资源分配请求做设备分配——本质是资源上报 + 分配器。
