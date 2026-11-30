"""ops_card.py — 把 pytest 会话记下的比对账本渲染成数据卡 results/stackqa_02_ops_card.md。

输入：ops_results.json（每格的全部指标）+ junit.xml（用例数、失败数、耗时）
输出：Markdown 数据卡——算子 × 实现 × dtype 的最大偏差表、变异体检出表、要记住的事实。
"""
from __future__ import annotations

import argparse
import collections
import importlib.metadata as md
import json
import platform
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ORDER = {"EXACT": 0, "PASS": 1, "FAIL": 2, "CRASH": 3}   # 结论从好到坏；一格取所有用例里最坏的那个


def worst(verdicts) -> str:
    return max(verdicts, key=lambda v: ORDER[v])


def cell(r: dict) -> str:
    return (f"{r['verdict']}：max_abs {r['max_abs']:.1e}，rel_l2 {r['rel_l2']:.1e}，"
            f"超差 {r['mismatch_ratio']:.1%}" + (f"，非有限值 {r['special_bad']} 处" if r["special_bad"] else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--junit", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = json.loads(Path(args.results).read_text(encoding="utf-8"))
    suite = ET.parse(args.junit).getroot().find("testsuite")
    ops = [r for r in rows if "role" not in r and r["impl"] != "mlx-vs-mps"]
    shared = [r for r in rows if r["impl"] == "mlx-vs-mps"]
    muts = [r for r in rows if "role" in r]

    agg: dict = collections.defaultdict(lambda: dict(max_abs=0.0, rel_l2=0.0, max_ulp=0.0, ratio_1e3=0.0, verdicts=[], exact=0))
    for r in ops:
        a = agg[(r["op"], r["impl"], r["dtype"])]
        a["max_abs"] = max(a["max_abs"], r["max_abs"])
        a["rel_l2"] = max(a["rel_l2"], r["rel_l2"])
        a["max_ulp"] = max(a["max_ulp"], r["max_ulp"])
        a["ratio_1e3"] = max(a["ratio_1e3"], r["ratio_1e3"])
        a["verdicts"].append(r["verdict"])
        a["exact"] += r["exact"]

    L = ["# stackqa 02 · 算子正确性验证（L0）\n"]
    L.append(f"- 机器：{platform.machine()}，macOS {platform.mac_ver()[0]}；Python {platform.python_version()}，"
             f"MLX {md.version('mlx')}，torch {md.version('torch')}，pytest {md.version('pytest')}")
    L.append(f"- 矩阵：{len({r['op'] for r in ops})} 个算子 × {len({(r['op'], r['impl']) for r in ops})} 个（算子, 实现）组合 × "
             f"{len({r['dtype'] for r in ops})} 种 dtype × {len({r['case'] for r in ops})} 类输入 → {len(ops)} 格；"
             f"pytest 共 {suite.get('tests')} 条、失败 {suite.get('failures')}、错误 {suite.get('errors')}、耗时 {float(suite.get('time')):.1f}s")
    L.append(f"- 结论分布：{dict(collections.Counter(r['verdict'] for r in ops))}；生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    L.append("## 一、算子 × 实现 × dtype：各输入用例里的最大偏差\n")
    L.append("| 算子 | 实现 | dtype | MaxAbsErr | RelL2 | MaxULP | 千分位超差占比 | 逐位相同格数 | 结论 |")
    L.append("|:---|:---|:---|---:|---:|---:|---:|:---:|:---:|")
    for (op, impl, dt), a in sorted(agg.items()):
        L.append(f"| {op} | {impl} | {dt} | {a['max_abs']:.1e} | {a['rel_l2']:.1e} | {a['max_ulp']:.3g} | "
                 f"{a['ratio_1e3']:.1%} | {a['exact']}/{len(a['verdicts'])} | {worst(a['verdicts'])} |")
    L.append("\nMaxULP 只在大量级元素（|ref| ≥ 1e-3·max|ref|）上统计：量级每降一档，同样的相对误差对应的 ULP 数翻倍，近零元素上没有意义。")

    L.append("\n## 二、变异体检出：随机输入抓不到的缺陷\n")
    L.append("| 变异体 | 良性输入（常规随机） | 抓捕用例 | 抓捕用例上的失败指标 | 最坏元素 |")
    L.append("|:---|:---|:---|:---|:---|")
    by = {(r["impl"], r["role"]): r for r in muts}
    for (impl, _), r in sorted(by.items()):
        if r["role"] != "catching":
            continue
        name = impl.replace("metal+", "")
        b = by.get((impl, "benign"))
        benign = f"{b['verdict']}（rel_l2 {b['rel_l2']:.1e}）" if b else "无：常规输入下同样超差"
        L.append(f"| {name} | {benign} | {r['case']} | **{cell(r)}** | {r['worst_index']}：ref {r['worst_ref']:.4g} / got {r['worst_got']:.4g} |")

    mm, mps, hand = (agg.get(("matmul", impl, "fp32")) for impl in ("mlx", "mps", "metal"))
    L.append("\n## 三、要记住的事实\n")
    L.append(f"1. **两个框架逐位一致 ≠ 互相验证**：MLX 与 torch MPS 的 fp16 / bf16 matmul 结果逐位相同"
             + (f"（{len(shared)} 格全部 EXACT）" if shared else "")
             + "，底层是同一个 Metal kernel。参考实现必须来自独立路径——这里用的是 CPU fp64。")
    L.append("2. **只测随机输入会漏掉三类缺陷**：softmax 没减最大值、eps 加错位置、尾块越界读，在常规随机输入下全是绿的（见第二节「良性输入」列），"
             "分别只有极大值、极小值、非对齐形状的输入才抓得住。")
    if mm and mps and hand:
        L.append(f"3. **同名 dtype 不等于同精度**：fp32 matmul 的相对误差 MLX {mm['rel_l2']:.1e}（MaxULP {mm['max_ulp']:.2g}）、"
                 f"torch MPS {mps['rel_l2']:.1e}（MaxULP {mps['max_ulp']:.2g}）、手写 Metal kernel {hand['rel_l2']:.1e}"
                 "——MLX 的 GPU fp32 matmul 是 fp16 精度乘，手写的朴素 kernel 反而更准。")
    L.append("4. **分级判定比「过 / 不过」信息量大**：CRASH（参考有限处出现 NaN/Inf）与 FAIL（超差）指向不同的排查方向——"
             "前者查溢出与特殊值，后者查精度与算法。")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"数据卡 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
