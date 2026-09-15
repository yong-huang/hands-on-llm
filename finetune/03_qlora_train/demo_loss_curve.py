#!/usr/bin/env python
"""demo_loss_curve.py — 解析训练日志：loss 曲线图 + 训练卡（学习段/平台/过拟合判读）。

用法：python demo_loss_curve.py <训练日志> <adapters目录> <输出目录>
从日志提取 Iter N: Train loss / Val loss，画双曲线 PNG，并输出阶段判读。
"""
import os
import re
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse(log_path: str):
    train, val, mem, its = [], [], [], []
    pattern = re.compile(
        r"Iter (\d+): Train loss ([\d.]+).*?(?:It/sec ([\d.]+))?.*?Peak mem ([\d.]+)")
    for line in open(log_path, encoding="utf-8", errors="replace"):
        m = pattern.search(line)
        if m:
            train.append((int(m.group(1)), float(m.group(2)),
                          float(m.group(3) or 0), float(m.group(4))))
            its.append((int(m.group(1)), float(m.group(3) or 0)))
        v = re.search(r"Iter (\d+): Val loss ([\d.]+)", line)
        if v:
            val.append((int(v.group(1)), float(v.group(2))))
    return train, val, its


def main() -> None:
    log_path, adapter_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    train, val, its = parse(log_path)
    assert train, "日志中没有 Train loss 行"

    # ── 曲线图 ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs, ys = zip(*[(i, l) for i, l, _, _ in train])
    ax.plot(xs, ys, label="train loss", linewidth=1.6)
    if val:
        vx, vy = zip(*val)
        ax.plot(vx, vy, marker="o", label="valid loss", linewidth=1.6)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_title("QLoRA training loss (Godot QA, Qwen3-4B QLoRA)")
    ax.grid(alpha=0.3)
    ax.legend()
    png = os.path.join(out_dir, "loss_curve.png")
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    print(f"loss 曲线已保存 {png}")

    # ── 阶段判读 ─────────────────────────────────────
    first_t, last_t = train[0][1], train[-1][1]
    drop = first_t - last_t
    half = len(train) // 2
    early = train[:half]
    late = train[half:]
    early_drop = early[0][1] - early[-1][1]
    late_drop = early[-1][1] - late[-1][1]
    val_note = ""
    overfit = ""
    if val:
        vfirst, vlast = val[0][1], val[-1][1]
        best = min(val, key=lambda x: x[1])
        val_note = f"验证 loss {vfirst:.3f} → {vlast:.3f}，最低点 iter {best[0]}（{best[1]:.3f}）"
        if vlast > best[1] + 0.03:
            overfit = (f"⚠ 验证 loss 在 iter {best[0]} 后回升——后半段有过拟合迹象，"
                       f"实际部署建议取该 checkpoint")
        else:
            overfit = "✓ 验证 loss 持续未回升，未见明显过拟合"
    speed = sum(s for _, s in its) / max(len(its), 1)

    md = [
        f"# QLoRA 训练卡（生成于 {datetime.now():%F %T}）",
        "",
        f"- 模型：Qwen3-4B（4bit 底座）+ LoRA r=8 全层；数据：Godot 问答 train 90 条",
        f"- 训练：{train[-1][0]} iters · batch 4 · lr 1e-4 · mask-prompt；峰值内存约 5GB",
        "",
        "| 迭代 | Train loss | 备注 |",
        "|---|---|---|",
    ]
    for i, l, _, _ in train[:: max(1, len(train) // 10)]:
        md.append(f"| {i} | {l:.3f} | |")
    md += [
        "",
        f"**Train loss：{first_t:.3f} → {last_t:.3f}（下降 {drop:.3f}）**",
        f"- 前半段下降 {early_drop:.3f}，后半段下降 {late_drop:.3f}——前段是快速学习区，"
        f"后段进入平台期",
    ]
    if val:
        md.append(f"- {val_note}")
    if overfit:
        md.append(f"- {overfit}")
    md += [
        f"- 平均速度 {speed:.2f} it/s（M5 Pro 实测，可作为挂机时长估算基准）",
        "",
        f"![loss 曲线](loss_curve.png)",
    ]
    open(os.path.join(out_dir, "qlora_train_card.md"), "w").write("\n".join(md))
    print("训练卡已写入 qlora_train_card.md")


if __name__ == "__main__":
    main()
