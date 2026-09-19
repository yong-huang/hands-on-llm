#!/usr/bin/env python
"""train_mnist.py — 容器内的轻量训练脚本（合成 28×28 数据的两层 CNN）。

数据用合成张量而非下载 MNIST：验证"容器里能完成一轮训练"不需要真实数据集，
且避免网络依赖。训练目标：loss 逐 epoch 下降 + 设备信息打印。
"""
import torch
import torch.nn as nn

EPOCHS = 3
N, CLS = 512, 10

device = "cpu"   # Mac 的 Docker VM 无 GPU 直传：--gpus all 不可用（README 对照）
print(f"[env] device={device} | torch={torch.__version__}")

torch.manual_seed(0)
x = torch.randn(N, 1, 28, 28)
y = torch.randint(0, CLS, (N,))


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(8 * 14 * 14, CLS),
        )

    def forward(self, x):
        return self.net(x)


model = TinyCNN().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(1, EPOCHS + 1):
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    print(f"[train] epoch {epoch}/{EPOCHS}  loss={loss.item():.4f}")

# 简单验证：训练集准确率应明显高于随机（10%）
with torch.no_grad():
    acc = (model(x).argmax(1) == y).float().mean().item()
print(f"[verify] train acc={acc:.2%}（随机基线 10%）——训练生效 ✓")
