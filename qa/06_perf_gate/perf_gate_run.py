"""perf_gate_run.py — 实验 06 驱动：mock 实验测检出率与误报率 → 真服务实验量化三类噪声 → 数据卡。

判定器在 framework/perf_gate.py：幅度（变化 > max(floor, k × 基线 CV)）与显著性（置换检验 p < alpha）双条件。
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import torch
import yaml
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from framework.perf_exp import Counter, mock_run, real_run              # noqa: E402
from framework.perf_gate import cv, decide, run_metric                   # noqa: E402
from framework.serving import mlx_server, mock_server                    # noqa: E402


def mock_experiment(cfg: dict) -> dict:
    m, g, d = cfg["mock"], cfg["gate"], cfg["detection"]
    out: dict = {}
    with mock_server(m["port"], m["ttft_ms"], m["itl_ms"]) as srv:
        base = srv.base
        c = Counter()
        mock_run(base, m["requests"], m["tokens"], m["concurrency"], counter=c)          # 预热，丢掉
        baseline = [run_metric(mock_run(base, m["requests"], m["tokens"], m["concurrency"], counter=c))
                    for _ in range(g["baseline_runs"])]
        out["baseline"], out["baseline_cv"] = baseline, cv(baseline)
        print(f"  基线 {len(baseline)} 次运行：TPOT 中位数 {statistics.median(baseline) * 1e3:.2f}ms，CV {cv(baseline):.2%}")
        out["levels"] = {}
        for level in d["regressions"]:
            rows = []
            for _ in range(d["decisions"]):
                cur = [run_metric(mock_run(base, m["requests"], m["tokens"], m["concurrency"],
                                           extra_delay_ms=m["itl_ms"] * level, counter=c)) for _ in range(g["current_runs"])]
                rows.append(decide(baseline, cur, g["floor"], g["k"], g["alpha"]))
            detected = sum(r["verdict"] == "FAIL" for r in rows)
            out["levels"][f"{level:.2f}"] = {"detected": detected, "decisions": len(rows),
                                             "delta_min": min(r["delta"] for r in rows), "delta_max": max(r["delta"] for r in rows),
                                             "p_max": max(r["p_value"] for r in rows)}
            print(f"  注入 {level:.0%} 退化：检出 {detected}/{len(rows)}，测得变化 {out['levels'][f'{level:.2f}']['delta_min']:+.1%} ~ "
                  f"{out['levels'][f'{level:.2f}']['delta_max']:+.1%}，p 最大 {out['levels'][f'{level:.2f}']['p_max']:.4f}")
        clean = [decide(baseline, [run_metric(mock_run(base, m["requests"], m["tokens"], m["concurrency"], counter=c))
                                   for _ in range(g["current_runs"])], g["floor"], g["k"], g["alpha"])
                 for _ in range(d["clean_decisions"])]
        out["clean"] = {"false_alarms": sum(r["verdict"] == "FAIL" for r in clean), "decisions": len(clean),
                        "delta_min": min(r["delta"] for r in clean), "delta_max": max(r["delta"] for r in clean),
                        "p_min": min(r["p_value"] for r in clean)}
        print(f"  无退化：误报 {out['clean']['false_alarms']}/{len(clean)}，测得变化 {out['clean']['delta_min']:+.1%} ~ {out['clean']['delta_max']:+.1%}，"
              f"p 最小 {out['clean']['p_min']:.4f}")
    return out


def _sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def noise_experiment(cfg: dict, tok, log_path: str) -> dict:
    r, n = cfg["real"], cfg["noise"]
    rows, snaps = [], {}
    with mlx_server(r["model"], r["port"], log_path=log_path) as srv:
        base, model = srv.base, srv.model
        c = Counter()
        run = lambda: real_run(base, model, tok, c, r["isl"], r["osl"], r["requests"], r["concurrency"], cfg["filler"])   # noqa: E731
        snaps["before"] = {"batt": _sh(["pmset", "-g", "batt"]), "therm": _sh(["pmset", "-g", "therm"])}
        cold = [run() for _ in range(n["cold_runs"])]                 # 服务起来后不预热，直接测：前几次运行含模型预热
        steady = [run() for _ in range(n["steady_runs"])]
        print(f"  稳态：{len(steady)} 次运行，TPOT 中位数 {statistics.median(run_metric(s[0]) for s in steady) * 1e3:.2f}ms")
        hogs = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(n["cpu_hogs"])]
        try:
            loaded = [run() for _ in range(n["steady_runs"])]          # 后台 CPU 负载：8 个忙等进程
        finally:
            for h in hogs:
                h.kill()
        print(f"  后台 {n['cpu_hogs']} 个忙等进程：TPOT 中位数 {statistics.median(run_metric(s[0]) for s in loaded) * 1e3:.2f}ms")
        t_end = time.time() + n["thermal_sustain_s"]
        sustained = 0
        while time.time() < t_end:                                     # 热状态：持续打负载再复测
            run()
            sustained += 1
        hot = [run() for _ in range(n["steady_runs"])]
        snaps["after"] = {"batt": _sh(["pmset", "-g", "batt"]), "therm": _sh(["pmset", "-g", "therm"])}
        print(f"  持续负载 {sustained} 次运行后复测：TPOT 中位数 {statistics.median(run_metric(s[0]) for s in hot) * 1e3:.2f}ms")
    med = lambda runs: statistics.median(run_metric(x[0]) for x in runs)   # noqa: E731
    steady_med = med(steady)
    ttft = lambda runs: statistics.median(x[1]["ttft"]["p50"] for x in runs) * 1e3   # noqa: E731
    def row(name, runs, note):
        ms = [run_metric(x[0]) * 1e3 for x in runs]
        return {"name": name, "runs": len(runs), "tpot_ms": statistics.median(ms), "cv": cv(ms),
                "delta": statistics.median(ms) / (steady_med * 1e3) - 1, "ttft_p50_ms": ttft(runs), "note": note}
    rows.append(row("冷启动（服务起来后的前几次运行）", cold, f"首个请求 TTFT {cold[0][1]['ttft']['p50'] * 1e3:.0f}ms"))
    rows.append(row("稳态（无干扰）", steady, "基线"))
    rows.append(row(f"后台 CPU 负载（{n['cpu_hogs']} 个忙等进程）", loaded, "与基准同时运行"))
    rows.append(row(f"持续负载 {n['thermal_sustain_s']}s 后", hot, f"期间连打 {sustained} 次运行"))
    return {"rows": rows, "snapshots": snaps, "sustained_runs": sustained}


def write_card(path: Path, cfg: dict, mock: dict, noise: dict, secs: float) -> None:
    g = cfg["gate"]
    L = [f"# stackqa 06 · 性能回归判定（floor {g['floor']:.0%}，k = {g['k']:g}，alpha {g['alpha']}）\n",
         f"- 机器：{platform.machine()}，macOS {platform.mac_ver()[0]}；MLX {mx.__version__}，torch {torch.__version__}；耗时 {secs / 60:.1f} 分钟；"
         f"生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"- 判定规则：当前 {g['current_runs']} 次运行的中位数相对基线（{g['baseline_runs']} 次运行）变化 > max(floor, k × 基线 CV) 且置换检验 p < alpha，两条同时成立才算回归\n",
         "## 一、检出率与误报率（mock 服务，节拍固定）\n",
         f"基线：{g['baseline_runs']} 次运行，TPOT 中位数的变异系数 {mock['baseline_cv']:.2%}；每次判定用 {g['current_runs']} 次当前运行。\n",
         "| 条件 | 判定次数 | 测得变化范围 | p 值 | FAIL 次数 | 要求 |", "|:---|---:|:---|:---|---:|:---|"]
    for lvl, v in mock["levels"].items():
        L.append(f"| 注入 {float(lvl):.0%} 退化 | {v['decisions']} | {v['delta_min']:+.1%} ~ {v['delta_max']:+.1%} | 最大 {v['p_max']:.4f} | {v['detected']} | 检出 ≥ 9/10 {'✅' if v['detected'] >= 9 else '❌'} |")
    c = mock["clean"]
    L.append(f"| 无退化 | {c['decisions']} | {c['delta_min']:+.1%} ~ {c['delta_max']:+.1%} | 最小 {c['p_min']:.4f} | {c['false_alarms']} | 误报 ≤ 1/20 {'✅' if c['false_alarms'] <= 1 else '❌'} |")
    L += ["\n## 二、噪声实验（真服务 mlx_lm.server + Qwen3-0.6B-4bit）\n",
          f"每次运行 = {cfg['real']['requests']} 个请求（ISL {cfg['real']['isl']}，OSL {cfg['real']['osl']}）并发 {cfg['real']['concurrency']}；"
          "TPOT 取请求中位数再对运行取中位数；CV 是各次运行 TPOT 中位数的变异系数。\n",
          "| 条件 | 运行次数 | TPOT 中位数 (ms) | CV | 相对稳态 | TTFT p50 (ms) | 备注 |", "|:---|---:|---:|---:|---:|---:|:---|"]
    for x in noise["rows"]:
        L.append(f"| {x['name']} | {x['runs']} | {x['tpot_ms']:.2f} | {x['cv']:.1%} | {x['delta']:+.1%} | {x['ttft_p50_ms']:.0f} | {x['note']} |")
    batt = [ln for ln in noise["snapshots"]["after"]["batt"].splitlines() if "%' - " in ln or "AC Power" in ln or "Battery Power" in ln]
    therm = [ln for ln in noise["snapshots"]["after"]["therm"].splitlines() if ln.strip()]
    L += ["", f"电源 / 热状态快照（复测后）：{'；'.join(batt) or '未知'}；{'；'.join(therm) or '无热限制记录'}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--tmp", default="tmp")
    ap.add_argument("--only", choices=("mock", "all"), default="all")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base_dir, tmp = Path(args.config).resolve().parent.parent, Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    t0, ok = time.perf_counter(), True
    reuse = tmp / "perf_gate_mock.json"
    if reuse.exists():                    # 慢用例刚跑过并把统计写进了这个文件：直接复用，不把 mock 实验重跑一遍
        print("=====> [mock] 检出率与误报率：复用 test_perf_gate.py（-m slow）的统计", flush=True)
        mock = json.loads(reuse.read_text(encoding="utf-8"))
        for lvl, v in mock["levels"].items():
            print(f"  注入 {float(lvl):.0%} 退化：检出 {v['detected']}/{v['decisions']}")
        print(f"  无退化：误报 {mock['clean']['false_alarms']}/{mock['clean']['decisions']}")
    else:
        print("=====> [mock] 检出率与误报率", flush=True)
        mock = mock_experiment(cfg)
    ok &= all(v["detected"] >= 9 for v in mock["levels"].values()) and mock["clean"]["false_alarms"] <= 1
    noise = None
    if args.only == "all":
        print("=====> [real] 噪声实验：冷启动 / 后台 CPU 负载 / 热状态", flush=True)
        tok = AutoTokenizer.from_pretrained(str(Path(cfg["real"]["tokenizer"]).expanduser()))
        noise = noise_experiment(cfg, tok, str(tmp / "mlx_server.log"))
    card = (base_dir / cfg["outputs"]["card"]).resolve()
    if noise:
        write_card(card, cfg, mock, noise, time.perf_counter() - t0)
    (tmp / "perf_gate.json").write_text(json.dumps({"mock": mock, "noise": noise}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{'通过' if ok else '未通过'}：检出 {[v['detected'] for v in mock['levels'].values()]}，误报 {mock['clean']['false_alarms']}，耗时 {(time.perf_counter() - t0) / 60:.1f} 分钟"
          + (f" → {card}" if noise else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
