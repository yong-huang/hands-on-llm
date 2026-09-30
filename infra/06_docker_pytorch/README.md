# 06 · Docker 容器化训练：构建镜像、容器内完成一轮训练

> Mac 的 Docker VM 没有 GPU 直传（把宿主机 GPU 暴露给容器使用；结构性限制），本篇用 CPU 镜像完成同一套流程——容器化、训练、验收环节全部保持，GPU 直传差异对照标注。

## Background

训练环境的手工搭建是重复劳动：Python 版本、pip 依赖、系统库，每台机器来一遍，还常常互不一致。容器化是 AI Infra 的分发标准：训练脚本 + 依赖固化成一个镜像（image，可分发的只读环境模板），任何机器 `docker run` 即得相同结果。

在 Mac 上做这件事有一个结构性限制：Docker Desktop 的 Linux 虚拟机不透传 Metal GPU，`--gpus all` 无从谈起。容器内训练只能是 CPU 模式——这不是配置问题，是硬件层面限制。

本篇因此用 CPU 镜像走完容器化训练的完整闭环：Dockerfile（描述如何构建镜像的文本文件）可构建、容器内训练可运行、结果可验收——生产中把训练脚本换成 GPU 版本，流程不变。

## What

容器化训练 = 把 Python 环境、训练脚本、验收脚本写进 Dockerfile，构建成镜像后在容器内跑完整训练并输出验收结论。

可以把镜像想象成一份冷冻半成品菜：配料和工序全部固化，任何厨房（机器）加热即得同一道菜。但和冷冻菜不同的是，镜像构建后内容不可变，改配方必须重新构建——这正是「可复现」的来源。

| 部件 | 内容 | 作用 |
|---|---|---|
| Dockerfile | 基础镜像 + 依赖 + 脚本 | 环境定义 |
| 镜像构建 | `docker build` | 固化环境 |
| 容器训练 | `docker run` 内跑训练 | 可复现执行 |

## When to Use

典型场景：

- 训练环境标准化：团队多人、多机器需要完全一致的依赖与结果；
- 交付可复现实验：镜像 + 数据 = 任何人可重跑的实验包；
- 向 GPU 集群过渡的前置练习：流程在 CPU 容器上打通，换 GPU 基础镜像即可。

何时不用它：

- 本机 MLX（Apple 官方机器学习框架，可直接用 Mac 的 Metal GPU）直训 → Mac 上原生路线更顺（推理/微调系列的路线）；
- 只跑一次性小实验 → venv（Python 自带的轻量虚拟环境工具）足够，容器是额外负担。

| 路线 | GPU | 适用 |
|---|---|---|
| 本机 MLX 原生 | Metal | Mac 日常实验 |
| CPU 容器（本篇） | 无 | 流程验证、可复现交付 |
| GPU 容器（Linux） | CUDA | 生产训练 |

## Quick Start

前置条件：Docker Desktop 已安装并运行；训练为 CPU 模式的合成任务（合成 10 分类，约几分钟）。

```bash
cd infra/06_docker_pytorch
./docker_pytorch.sh         # 默认 all：构建镜像 → 容器内训练 3 epochs
./docker_pytorch.sh clean   # 删除镜像
```

容器内训练的真实输出：

```
[env] device=cpu | torch=2.x
[train] epoch 1/3  loss=2.34
[train] epoch 2/3  loss=2.28
[train] epoch 3/3  loss=2.22
[verify] train acc=14.26%（随机基线 10%）——训练生效 ✓
```

诚实预期：acc 14.26% 只要求超过随机基线 10%（合成 10 分类任务的 3 epoch 结果）——验收的是「容器内训练生效」，不是模型质量。

## How It Works

### CUDA↔Mac 容器对照

CUDA 是 NVIDIA 的 GPU 计算平台，GPU 训练镜像通常以 `nvidia/cuda` 系列镜像为基础。

| 原清单 | Mac 实际 | 原因 |
|---|---|---|
| `nvidia/cuda` 基础镜像 | `python:3.12-slim` | Docker VM 无 GPU 直传 |
| `--gpus all` | 不可用（结构性限制） | Mac Docker VM 无 NVIDIA 驱动 |
| MNIST（经典手写数字图像数据集，0-9 十分类）下载 | 合成 28×28 数据 | 避免网络依赖 |

### CPU 容器训练的意义

验证容器化流程的完整闭环：Dockerfile 可构建、训练可运行、结果可验收。生产中把 CPU 验证脚本替换成 GPU 训练脚本即可，流程不变——GPU 容器需要 Linux 物理机或支持 GPU 直传的云主机，Mac 上没有这条路（见 Q1）。

## Pitfalls & Q&A

真实踩过的坑：

- pip 双源冲突：`-i tuna` + `--index-url pytorch.org` 同时给会取后者（在本网络下 pytorch.org 直连超时）——统一用单一源；
- 清华源下载 torch 大 wheel（数百 MB）会中途断流（`Read timed out`）导致构建失败——Dockerfile 已加长读超时（`--timeout 120`）并升级 pip 启用断点续传（`--resume-retries`），清华源整条失败时回落官方源重试；
- 构建命令用 `-q` 会把 pip 的报错吞掉，只留下无从排查的 exit code——脚本已改为失败时重跑完整日志再退出；
- 容器内训练是 CPU 模式——Mac 上这是结构性限制，不是配置问题。

**Q1：Mac 上有没有办法容器内用 GPU？**
没有。Docker Desktop 的 Linux VM 不透传 Metal GPU。需要 GPU 容器得用 Linux 物理机或支持 GPU 直传的云主机——硬件层面限制，非软件配置。

**Q2：CPU 容器训练的意义是什么？**
验证容器化流程的完整闭环：Dockerfile 可构建、训练可运行、结果可验收。生产中把 CPU 验证脚本替换成 GPU 训练脚本即可，流程不变。
