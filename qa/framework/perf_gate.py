"""perf_gate.py — 性能回归判定：双条件门禁 + 置换检验（只用标准库）。

样本：一次「运行」= 一组基准请求；运行级指标 = 这组请求的 TPOT 中位数（比均值抗离群点）。
基线 = 若干次运行的指标序列，当前 = 另一组。判定规则（两个条件同时成立才算回归）：
  条件 1（幅度）：当前中位数相对基线中位数的变化 > max(floor, k × CV_base)
                  —— floor 是绝对下限（默认 10%），CV_base 是基线自身的变异系数（噪声大就自动放宽）
  条件 2（显著性）：置换检验 p < alpha —— 把两组样本打乱重分，看「中位数差 ≥ 实测差」的比例
只满足其一 → PASS 但给出提示（幅度够但不稳定 / 稳定但幅度小）。
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
from pathlib import Path


def run_metric(tpots: list[float]) -> float:
    """运行级指标：一组请求的 TPOT 中位数（秒）。"""
    return statistics.median(tpots)


def cv(values: list[float]) -> float:
    """变异系数 = 标准差 / 均值；均值接近 0 时返回 inf。"""
    if len(values) < 2:
        return float("nan")
    m = statistics.mean(values)
    return statistics.stdev(values) / m if m else float("inf")


def _median_diff(a: list[float], b: list[float]) -> float:
    return statistics.median(b) - statistics.median(a)


def permutation_p(baseline: list[float], current: list[float], n_perm: int = 10_000, seed: int = 0) -> float:
    """单边置换检验：当前中位数 > 基线中位数的 p 值。组合数不超过 n_perm 时穷举，否则随机抽样。"""
    observed = _median_diff(baseline, current)
    pooled, na, total = baseline + current, len(baseline), len(baseline) + len(current)
    idx = list(range(total))
    count, trials = 0, 0
    if total <= 12 or _cnk(total, na) <= n_perm:
        for comb in itertools.combinations(idx, na):
            sa = [pooled[i] for i in comb]
            sb = [pooled[i] for i in idx if i not in set(comb)]
            count += _median_diff(sa, sb) >= observed - 1e-15
            trials += 1
    else:
        rng = random.Random(seed)
        for _ in range(n_perm):
            rng.shuffle(idx)
            sa, sb = [pooled[i] for i in idx[:na]], [pooled[i] for i in idx[na:]]
            count += _median_diff(sa, sb) >= observed - 1e-15
            trials += 1
    return count / trials


def _cnk(n: int, k: int) -> int:
    from math import comb
    return comb(n, k)


def decide(baseline: list[float], current: list[float], floor: float = 0.10, k: float = 3.0, alpha: float = 0.05,
           n_perm: int = 10_000) -> dict:
    """返回判定结果：verdict（PASS / FAIL）、变化幅度、阈值、CV、p 值与原因。"""
    base_med, cur_med = statistics.median(baseline), statistics.median(current)
    if base_med == 0:
        raise ValueError("基线中位数为 0，无法计算相对变化")
    delta = (cur_med - base_med) / abs(base_med)                 # 时延类指标：正数 = 变慢
    base_cv = cv(baseline)
    threshold = max(floor, k * base_cv)
    p = permutation_p(baseline, current, n_perm)
    big, significant = delta > threshold, p < alpha
    if big and significant:
        verdict, reason = "FAIL", f"回归：TPOT 中位数变化 {delta:+.1%} 超过阈值 {threshold:.1%}（floor {floor:.0%}，基线 CV {base_cv:.1%} × {k:g}），置换检验 p = {p:.4f}"
    elif big:
        verdict, reason = "PASS", f"幅度够 ({delta:+.1%}) 但不显著 (p = {p:.3f})：多半是噪声，建议加采样再判"
    elif significant:
        verdict, reason = "PASS", f"统计显著 (p = {p:.3f}) 但幅度小 ({delta:+.1%} ≤ {threshold:.1%})：在噪声带内"
    else:
        verdict, reason = "PASS", f"无回归：变化 {delta:+.1%}，阈值 {threshold:.1%}，p = {p:.3f}"
    return {"verdict": verdict, "delta": delta, "threshold": threshold, "cv_baseline": base_cv, "p_value": p,
            "baseline_median": base_med, "current_median": cur_med, "n_baseline": len(baseline), "n_current": len(current), "reason": reason}


def load_series(path: str | Path, key: str) -> list[float]:
    """从性能运行记录（JSON：{key: [[每请求 TPOT], ...]}）读出运行级指标序列。"""
    runs = json.loads(Path(path).read_text(encoding="utf-8"))[key]
    return [run_metric(run) for run in runs]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="基线 JSON")
    ap.add_argument("--current", required=True, help="当前 JSON")
    ap.add_argument("--key", default="tpot_runs", help="JSON 里存放「每次运行的每请求 TPOT」的键名")
    ap.add_argument("--floor", type=float, default=0.10)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    res = decide(load_series(args.baseline, args.key), load_series(args.current, args.key), args.floor, args.k, args.alpha)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 1 if res["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
