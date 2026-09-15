#!/usr/bin/env python
"""demo_summary.py — 拼装《MLX vs GGUF 双格式对比卡》。

用法：python demo_summary.py <tmp目录> <configs/quant_matrix.yaml> <输出md>
tmp 里应已有：sizes.txt / mlx_bench.txt（dir|tok/s|peakGB）/ gguf_bench.txt。
"""
import os
import re
import sys
from datetime import datetime

import yaml


def parse_gguf_rows(path: str) -> dict:
    """llama-bench 输出：pp128/tg128 各占一行，只取 tg128 行的速度。"""
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        if "tg128" not in line or "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|") if c.strip()]
        if len(cells) < 6:
            continue
        if "Q4_K" in cells[0]:
            model = "Q4_K_M"
        elif "Q8_0" in cells[0]:
            model = "Q8_0"
        else:
            continue
        value = re.match(r"([\d.]+)", cells[-1])
        if value:
            out[model] = value.group(1)   # 同名取最后一次
    return out


def main() -> None:
    tmp, cfg_path, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = yaml.safe_load(open(cfg_path))
    friendly = {
        os.path.expanduser(cfg["community_4bit"]): "MLX-4bit(社区)",
        os.path.expanduser(cfg["conversions"][0]["out_dir"]): "MLX-4bit(自转)",
        os.path.expanduser(cfg["conversions"][1]["out_dir"]): "MLX-8bit(自转)",
    }
    size_key_of = {"MLX-4bit(社区)": "MLX-4bit社区",
                   "MLX-4bit(自转)": "MLX-4bit自转",
                   "MLX-8bit(自转)": "MLX-8bit自转"}

    sizes = {}
    for line in open(os.path.join(tmp, "sizes.txt"), encoding="utf-8"):
        parts = line.split()
        if len(parts) >= 2:
            sizes[parts[0]] = parts[1]

    mlx_rows = {}
    for line in open(os.path.join(tmp, "mlx_bench.txt"), encoding="utf-8"):
        parts = line.strip().split("|")
        if len(parts) == 3:
            mlx_rows[parts[0]] = (parts[1], parts[2])   # 同目录多次运行取最后一次

    gguf = parse_gguf_rows(os.path.join(tmp, "gguf_bench.txt"))

    lines = [
        f"# MLX vs GGUF 双格式对比卡（生成于 {datetime.now():%F %T}）",
        "",
        "- MLX 行：demo_mini_bench（与实验 04 同口径 tok/s + mlx 峰值内存）",
        "- GGUF 行：llama-bench tg128（Metal 后端）；两者运行时不同，",
        "  **绝对值不可直接互比，看各自相对趋势**（4bit→8bit、体积→速度）",
        "",
        "| 格式/档位 | 体积 | 生成速度 | 峰值内存 | 说明 |",
        "|---|---|---|---|---|",
    ]
    for d, (tps, peak) in mlx_rows.items():
        name = friendly.get(d, d)
        lines.append(f"| {name} | {sizes.get(size_key_of.get(name, name), '—')} "
                     f"| {tps} tok/s | {peak} GB | 4bit/8bit affine, group 64 |")
    for model in ("Q4_K_M", "Q8_0"):
        if model in gguf:
            fname = f"Qwen3-4B-Instruct-2507-{model}.gguf"
            lines.append(f"| GGUF-{model} | {sizes.get("GGUF-" + fname, "—")} | {gguf[model]} t/s | — "
                         f"| k-quant，跨平台生态 |")

    lines += [
        "",
        "## 选型结论（本机实测口径）",
        "- **Mac 日常自用**：MLX 4bit。同档位下峰值内存更低、Python 生态顺手，"
        "mlx_lm 一行加载，跟实验 03/09/11 的实验代码无缝衔接",
        "- **给 Agent / 多客户端**：llama-server（实验 07）。OpenAI 兼容 + prompt cache "
        "+ 并发 slots 都是现成的；GGUF 单文件分发也最省心",
        "- **跨平台设备**：GGUF 生态；MLX 绑定 Apple Silicon",
        "- 质量上 4bit 两个生态都能用：自转版与社区版首个 token 一致（见 observe 第〇关），",
        "  说明 affine group-64 量化是确定性算法，不含玄学",
    ]
    open(out_md, "w").write("\n".join(lines))
    print(f"对比卡已写入 {out_md}")


if __name__ == "__main__":
    main()
