#!/usr/bin/env python
"""demo_archive.py — 汇编《推理实验档案》：01-12 的关键数据一条故事线。

用法：python demo_archive.py <仓库根> <输出md>
收集 results/ 下各卡的核心表格，加上导语与结论，形成最终档案。
"""
import glob
import os
import re
import sys
from datetime import datetime


def table_of(path, max_rows=10):
    if not os.path.exists(path):
        return f"> 缺失：{path}"
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    table, in_table = [], False
    for line in lines:
        if line.startswith("|"):
            in_table = True
            table.append(line)
        elif in_table:
            break
    return "\n".join(table[:max_rows + 2])


def main() -> None:
    root, out_md = sys.argv[1], sys.argv[2]
    R = lambda name: os.path.join(root, "results", name)

    sections = [
        ("01 · 机器档位", R("baseline_card.md"),
         "统一内存定档决定一切：本机 64GB（64GB+ 档），后续全部实验的对照组底座。"),
        ("04 · 性能基线卡", R("baseline_card.md"),
         "两段式心智模型的数字版：TTFT 归 prefill，tok/s 归 decode，峰值内存归 KV。"),
        ("05 · GGUF 量化三角", R("gguf_quant_card.md"),
         "Q4_K_M 甜点实证：体积 -43% vs Q8_0，decode +57%，PPL 不可分辨。"),
        ("06 · MLX vs GGUF", R("mlx_gguf_card.md"),
         "自转 4bit ≈ 社区 4bit（确定性）；MLX 4bit 是本机 decode 最快组合。"),
        ("07/08 · 服务化对比", R("dual_serving_card.md"),
         "cache 两家都有、并发模型本质不同：公平排队 vs slot 交错。"),
        ("09 · KV Cache 账本", R("kv_cache_card.md"),
         "144 KiB/token 的公式账本零误差验证；TTFT 随上下文线性增长。"),
        ("10 · 并发压测", R("concurrency_card.md"),
         "并发甜点 = slot 数；超过后 +9% 吞吐换 P99 首字 2.7 秒，排队税极贵。"),
        ("11 · 投机解码", R("speculative_card.md"),
         "接受率 50~66% 时加速仅 0.8~1.1 倍；k=24 负优化到 0.23 倍。"),
    ]

    lines = [
        f"# 推理实验档案（生成于 {datetime.now():%F %T}）",
        "",
        "## 故事线",
        "",
        "1. **定档**（01）：统一内存是 Mac 推理唯一硬约束，64GB 档全程无压力；",
        "2. **跑起来**（02-03）：模型 = 结构 + 权重 + 分词器；token 是计费单位，采样器决定输出；",
        "3. **基线**（04）：TTFT ≈ prefill、tok/s 归 decode、峰值内存归 KV——全系列对照组；",
        "4. **压缩**（05-06）：Q4_K_M 与 MLX 4bit 都验证了「体积换速度、质量可忽略」；",
        "5. **服务化**（07-08）：OpenAI 兼容是通用方言；cache 与并发模型是服务端分水岭；",
        "6. **账本**（09-11）：KV 144KiB/token 精确成立；并发甜点 = slot 数；投机解码在",
        "   本机「小草稿 + 快目标」组合下收益有限甚至负优化——用数据否定了盲目跟风。",
        "",
        "## 关键数据表",
        "",
    ]
    for title, path, note in sections:
        lines += [f"### {title}", "", note, "", table_of(path), ""]

    lines += [
        "## 选型结论（本机口径）",
        "",
        "- **日常自用 / 实验原型**：MLX 4bit + mlx_lm（本机最快 decode、Python 无缝）",
        "- **团队助手 / agent 后端**：llama-server + Q4_K_M（cache、slots、生态全都要）",
        "- **架构原则**：TTFT 靠前缀缓存、吞吐靠 batching、内存靠量化与 GQA、",
        "  最后才是投机解码这类锦上添花（本机实测收益有限）",
        "",
        "## 上真 GPU 的对照笔记（详见 inference/13 README）",
        "",
        "Mac 上学到的两段式模型、KV 公式、量化三角、cache/并发语义全部平移；",
        "要重学的是：显存边界、batching 维度、张量并行与占卡成本。逐条见 README。",
    ]
    open(out_md, "w").write("\n".join(lines))
    print(f"推理实验档案已写入 {out_md}")


if __name__ == "__main__":
    main()
