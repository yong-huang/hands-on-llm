#!/usr/bin/env python
"""demo_sampling.py — 打开黑盒看采样：temperature / top-k / top-p 到底动了什么。

用法：python demo_sampling.py <mlx_4bit模型目录> <configs/sampling.yaml> <网格组数>
流程：拿续写 prompt 的最后一步 logits → 手工做 temperature 缩放 / top-k 截断 /
top-p 核过滤，打印概率阶梯的变化 → 再跑采样网格看生成文本的差异。
"""
import sys

import mlx.core as mx
import yaml
from mlx_lm import load
from mlx_lm.generate import generate
from mlx_lm.sample_utils import make_sampler

K = 8  # 阶梯展示宽度


def fmt(tok, tid) -> str:
    # decode 显示真实字符（convert_ids_to_tokens 是 byte-level BPE 的字节转义）
    return tok.decode([int(tid)]).replace(" ", "␣") or "∅"


def ladder(last_logits, tok, temp: float, note: str) -> None:
    probs = mx.softmax(last_logits / max(temp, 1e-6), axis=-1)
    order = mx.argsort(probs).tolist()[::-1][:K]   # 升序 argsort 再倒转，mlx 不支持 [::-1] 切片
    vals = [float(probs[i]) for i in order]
    print(f"    T={temp:<4} {note}")
    for r, (i, p) in enumerate(zip(order, vals), 1):
        bar = "█" * max(1, round(p * 40))
        print(f"      {r}. {fmt(tok, i):<14} p={p:7.4f} {bar}")
    total = min(sum(vals), 1.0)
    print(f"      （前{K}名合计 {total:.3f}，其余 {len(probs)-K:,} 个词分享 {1-total:.3f}）")


def nucleus(last_logits, tok, p: float) -> None:
    probs = mx.softmax(last_logits, axis=-1)
    order = mx.argsort(probs).tolist()[::-1]
    cum, keep = 0.0, 0
    for i in order:
        cum += float(probs[i])
        keep += 1
        if cum >= p:
            break
    print(f"    top-p={p}: {len(probs):,} 个候选只剩 {keep} 个进核"
          f"（覆盖 {cum:.3f} 概率质量，砍掉 {len(probs)-keep:,} 个长尾）")


def main() -> None:
    model_dir, cfg_path = sys.argv[1], sys.argv[2]
    cfg = yaml.safe_load(open(cfg_path))
    prompt = cfg["prompts"]["continuation"]
    seed = cfg.get("seed", 42)

    print(f"[0] 加载模型（4bit）+ 续写 prompt：{prompt!r}\n")
    model, tok = load(model_dir)
    ids = tok.encode(prompt)
    logits = model(mx.array([ids]))          # (1, seq, vocab) —— 只跑一次前向
    last = logits[0, -1]                     # 最后一步的 next-token logits

    print("[1] 采样阶梯：temperature 如何重排概率（同一份 logits）\n")
    greedy_id = int(mx.argmax(last))
    print(f"    T=0（greedy）恒选第 1 名：{fmt(tok, greedy_id)!r}\n")
    ladder(last, tok, 0.3, "低温：赢者通吃，长尾几乎归零")
    ladder(last, tok, 0.7, "常用温度：前列平缓，长尾仍有机会")
    ladder(last, tok, 1.2, "高温：长尾被放大，开始「创造性发散」")

    print("\n[2] top-k / top-p：截断的是尾巴，不是头部")
    probs = mx.softmax(last, axis=-1)
    order = mx.argsort(probs).tolist()[::-1][:5]
    top5 = sum(float(probs[i]) for i in order)
    print(f"    top-k=5: 只留前 5 个候选（合计 {top5:.3f}），其余全部禁止")
    nucleus(last, tok, 0.5)
    nucleus(last, tok, 0.9)

    print("\n[3] 采样网格：同一 prompt，参数如何改变输出（每行独立采样）\n")
    for g in cfg["grid"][: int(sys.argv[3])]:
        mx.random.seed(seed)
        sampler = make_sampler(temp=float(g["temp"]), top_p=float(g["top_p"]))
        out = generate(model, tok, prompt=prompt, max_tokens=int(cfg["max_tokens"]),
                       sampler=sampler)
        text = str(getattr(out, "text", out)).replace("\n", " ")
        print(f"    T={g['temp']:<4} top_p={g['top_p']:<4} {g['note']}")
        print(f"      → {text}\n")


if __name__ == "__main__":
    main()
