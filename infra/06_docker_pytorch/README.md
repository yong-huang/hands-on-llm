# 06 · Docker 容器化训练：构建镜像、容器内完成一轮训练

> Mac 的 Docker VM 没有 GPU 直传（结构性限制），本实验用 CPU 镜像完成同一套
> 流程——容器化、训练、验收环节全部保持，GPU 直传差异见 README 对照标注。

## 1. 为什么需要它

容器化是 AI Infra 的分发标准。训练脚本 + 依赖 = 一个可复现镜像，任何机器
`docker run` 即得相同结果。

## 2. 总览

![容器化训练流水线](images/container-train.svg)

> 🌐 交互版：[在线](https://hyhit.github.io/hands-on-llm/infra/06_docker_pytorch/images/container-train.html) ｜ [本地](images/container-train.html)

**心智模型一句话**：依赖固化在镜像里，任何机器结果一致。

## 3. 快速开始

```bash
cd infra/06_docker_pytorch
./docker_pytorch.sh         # 默认 all：构建镜像 → 容器内训练 3 epochs
./docker_pytorch.sh clean   # 删除镜像
```

## 4. 真实输出

```
[env] device=cpu | torch=2.x
[train] epoch 1/3  loss=2.34
[train] epoch 2/3  loss=2.28
[train] epoch 3/3  loss=2.22
[verify] train acc=14.26%（随机基线 10%）——训练生效 ✓
```

**验收**：acc 14.26% > 随机 10%（合成 10 分类任务的 3 epoch 基线）。

## 5. CUDA↔Mac 容器对照

| 原清单 | Mac 实际 | 原因 |
|---|---|---|
| `nvidia/cuda` 基础镜像 | `python:3.12-slim` | Docker VM 无 GPU 直传 |
| `--gpus all` | 不可用（结构性限制） | Mac Docker VM 无 NVIDIA 驱动 |
| MNIST 下载 | 合成 28×28 数据 | 避免网络依赖 |

## 6. 坑清单

- pip 双源冲突：`-i tuna` + `--index-url pytorch.org` 同时给会取后者
  （在本网络下 pytorch.org 直连超时）——统一用单一源；
- 容器内训练是 CPU 模式——Mac 上这是结构性限制，不是配置问题。

## 7. 文件结构

```
infra/06_docker_pytorch/
├── README.md
├── docker_pytorch.sh
├── Dockerfile
├── train_mnist.py
```

## 8. 深入要点

**Q1：Mac 上有没有办法容器内用 GPU？**
没有。Docker Desktop 的 Linux VM 不透传 Metal GPU。需要 GPU 容器得用
Linux 物理机或支持 GPU 直传的云主机——硬件层面限制，非软件配置。

**Q2：CPU 容器训练的意义是什么？**
验证容器化流程的完整闭环：Dockerfile 可构建、训练可运行、结果可验收。
生产中把 CPU 验证脚本替换成 GPU 训练脚本即可，流程不变。

## 9. 总结

镜像构建、容器训练、验收全通。下一实验搭本地 K8s 集群并注入 GPU 资源。
