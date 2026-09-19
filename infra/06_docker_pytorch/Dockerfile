# =============================================================================
# Dockerfile — PyTorch 训练容器（实验 06）
#
# 原清单按 NVIDIA 基础镜像 + --gpus all 编写；Mac 的 Docker VM 没有 GPU
# 直传（结构性限制，--gpus all 会报错），因此本实验用 CPU 镜像跑同一套
# 训练脚本——容器化与训练流程的验收不变，GPU 直传的差异在 README 对照。
# =============================================================================
FROM python:3.12-slim

WORKDIR /workspace

# 清华源加速；torch CPU 版（容器内无需 CUDA 运行时）
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple torch

COPY train_mnist.py /workspace/train_mnist.py

CMD ["python", "/workspace/train_mnist.py"]
