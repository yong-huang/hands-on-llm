"""release_gate.py — 发布质量门禁：汇总测试结果，逐条评估六类准则，给出 GO / NO-GO 与原因，渲染《版本测试报告》。

输入（都是别的实验产出的文件）：
  junit.xml      pytest 的 JUnit 报告（算子矩阵、变异体、容差规格、定位演练等用例）
  bench.json     基准矩阵（项目 05）——与基线比较 TTFT / TPOT
  soak.json      长稳报告（项目 08）
  defects.yaml   缺陷清单（id / severity / status）
准则写在 exit_criteria.yaml 里，阈值来源指向对应的实验：精度的阈值来自容差标定，性能的回归下限来自
基准噪声实验，稳定的阈值来自长稳判据。门禁只做判定，不替人做决定——NO-GO 必须列出每一条不满足的准则。
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

CATEGORIES = ("function", "precision", "performance", "stability", "defects", "compat")


def load_junit(path: str | Path) -> dict:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    out = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "failed_ids": [], "by_file": {}}
    for s in suites:
        for k in ("tests", "failures", "errors", "skipped"):
            out[k] += int(s.get(k, 0))
        for tc in s.iter("testcase"):
            file = (tc.get("classname") or "").removeprefix("tests.")   # pytest 的 classname 形如 tests.test_mutants
            out["by_file"][file] = out["by_file"].get(file, 0) + 1
            if tc.find("failure") is not None or tc.find("error") is not None:
                out["failed_ids"].append(f"{tc.get('classname')}::{tc.get('name')}")
    return out


def bench_medians(bench: dict) -> dict:
    """基准矩阵里各组 TTFT / TPOT 中位数再取中位数：一个数代表这版的服务水平。"""
    groups = [g for g in bench["matrix"] if g.get("completed", 0) > 0 and g["ttft"]["p50"] == g["ttft"]["p50"]]
    return {"ttft": statistics.median(g["ttft"]["p50"] for g in groups), "tpot": statistics.median(g["tpot"]["p50"] for g in groups)}


def load_defects(path: str | Path) -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []


def _check(cat: str, name: str, observed, required: str, passed: bool | None, detail: str = "") -> dict:
    return {"category": cat, "name": name, "observed": observed, "required": required, "passed": passed, "detail": detail}


def evaluate(results: dict, crit: dict) -> dict:
    checks: list[dict] = []
    # 功能：所有用例通过
    j = results.get("junit")
    if j:
        failed = j["failures"] + j["errors"]
        checks.append(_check("function", "用例全部通过", f"{j['tests'] - failed}/{j['tests']}", "100%",
                             failed == 0, "；".join(j["failed_ids"][:5])))
        mut = [n for n in j["by_file"] if "mutant" in n]
        checks.append(_check("precision", "变异体用例在跑", f"{len(mut)} 个文件", "≥ 1", bool(mut)))
    else:
        checks.append(_check("function", "用例结果", "未提供 JUnit 报告", "提供", False))
    # 精度：定位演练、兼容矩阵
    loc = results.get("locate")
    if loc is not None:
        checks.append(_check("precision", "精度异常定位演练命中", f"{loc['hit']}/{loc['total']}", "100%",
                             loc["hit"] == loc["total"], f"未命中：{loc.get('missed', [])}"))
    comp = results.get("compat")
    if comp is not None:
        rate = comp["pass"] / comp["total"] if comp["total"] else 0.0
        checks.append(_check("compat", "兼容性矩阵通过率", f"{comp['pass']}/{comp['total']}（{rate:.0%}）",
                             f"≥ {crit['compat']['pass_rate_min']:.0%}", rate >= crit["compat"]["pass_rate_min"],
                             f"FAIL：{comp.get('failed', [])}"))
    # 性能：对基线的回归
    cur, base = results.get("bench_current"), results.get("bench_baseline")
    if cur and base:
        c, b = bench_medians(cur), bench_medians(base)
        for k, label in (("ttft", "TTFT"), ("tpot", "TPOT")):
            reg = c[k] / b[k] - 1
            checks.append(_check("performance", f"{label} 相对基线的回归", f"{reg:+.1%}", f"≤ {crit['performance'][k + '_regression_max']:.0%}",
                                 reg <= crit["performance"][k + "_regression_max"], f"{b[k] * 1e3:.1f}ms → {c[k] * 1e3:.1f}ms"))
    else:
        checks.append(_check("performance", "基准对比", "缺少当前或基线基准数据", "提供两份 bench.json", False))
    # 稳定：长稳
    soak = results.get("soak")
    if soak:
        s = soak["summary"]
        checks.append(_check("stability", "长稳错误率", f"{s['error_rate']:.4%}（{s['errors']}/{s['requests']}）",
                             f"< {crit['stability']['soak_error_rate_max']:.1%}", s["error_rate"] < crit["stability"]["soak_error_rate_max"]))
        checks.append(_check("stability", "长稳 RSS 斜率", f"{s['leak']['slope_mb_per_h']:+.1f} MB/h（R² {s['leak']['r2']:.3f}）",
                             f"< {crit['stability']['soak_rss_slope_max']} MB/h", not s["leak"]["leak"]))
        q = s.get("quality_min")
        checks.append(_check("stability", "长稳输出质量一致率", f"{q:.0%}" if q == q else "无", f"≥ {crit['stability']['soak_quality_min']:.0%}",
                             (q >= crit["stability"]["soak_quality_min"]) if q == q else None))
        drift = s.get("ttft_drift")
        checks.append(_check("stability", "长稳 TTFT 首尾漂移", f"{drift:+.1%}", f"< {crit['stability']['soak_ttft_drift_max']:.0%}",
                             abs(drift) < crit["stability"]["soak_ttft_drift_max"]))
    else:
        checks.append(_check("stability", "长稳报告", "未提供", "提供 soak.json", False))
    # 缺陷：未关闭的 P0 / P1 / P2
    defects = results.get("defects") or []
    for sev in ("P0", "P1", "P2"):
        opened = [d["id"] for d in defects if d["severity"] == sev and d["status"] in ("open", "reopened", "assigned", "in_progress")]
        checks.append(_check("defects", f"未关闭的 {sev} 缺陷", f"{len(opened)} 个", f"≤ {crit['defects'][sev.lower() + '_open_max']}",
                             len(opened) <= crit["defects"][sev.lower() + "_open_max"], "，".join(opened[:5])))
    failed = [c for c in checks if c["passed"] is False]
    return {"verdict": "NO-GO" if failed else "GO", "checks": checks,
            "reasons": [f"[{c['category']}] {c['name']}：实测 {c['observed']}，要求 {c['required']}" for c in failed]}


def render_report(path: Path, result: dict, results: dict, meta: dict) -> None:
    L = [f"# 版本测试报告（{meta.get('version', '未命名版本')}）\n",
         f"- 结论：**{result['verdict']}**" + ("" if result["verdict"] == "GO" else "，原因 " + "；".join(result["reasons"])),
         f"- 环境：{meta.get('machine', '-')}；代码版本：{meta.get('commit', '-')}；生成时间：{meta.get('time', '-')}\n",
         "## 门禁\n", "| 类别 | 准则 | 实测 | 要求 | 结论 |", "|:---|:---|:---|:---|:---:|"]
    for c in result["checks"]:
        mark = "—" if c["passed"] is None else ("✅" if c["passed"] else "❌")
        L.append(f"| {c['category']} | {c['name']} | {c['observed']} | {c['required']} | {mark} |")
    defects = results.get("defects") or []
    L += ["", "## 缺陷\n", "| 缺陷 | 严重级 | 状态 | 标题 |", "|:---|:---:|:---|:---|"]
    L += [f"| {d['id']} | {d['severity']} | {d['status']} | {d.get('title', '')} |" for d in defects] or ["|（无）| | | |"]
    j = results.get("junit")
    if j:
        L += ["", "## 覆盖\n", f"共 {j['tests']} 条用例，失败 {j['failures'] + j['errors']}，跳过 {j['skipped']}；按文件：" +
              "，".join(f"{k} {v}" for k, v in sorted(j["by_file"].items()))]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--criteria", required=True)
    ap.add_argument("--junit")
    ap.add_argument("--bench-current")
    ap.add_argument("--bench-baseline")
    ap.add_argument("--soak")
    ap.add_argument("--defects")
    ap.add_argument("--locate")
    ap.add_argument("--compat")
    ap.add_argument("--out", help="渲染《版本测试报告》到这个路径")
    ap.add_argument("--version", default="未命名版本")
    args = ap.parse_args()
    crit = yaml.safe_load(Path(args.criteria).read_text(encoding="utf-8"))
    load = lambda p, f: f(p) if p else None   # noqa: E731
    results = {"junit": load(args.junit, load_junit), "bench_current": load(args.bench_current, lambda p: json.loads(Path(p).read_text())),
               "bench_baseline": load(args.bench_baseline, lambda p: json.loads(Path(p).read_text())),
               "soak": load(args.soak, lambda p: json.loads(Path(p).read_text())), "defects": load(args.defects, load_defects),
               "locate": load(args.locate, lambda p: json.loads(Path(p).read_text())),
               "compat": load(args.compat, lambda p: json.loads(Path(p).read_text()))}
    if results["compat"]:
        recs = results["compat"]
        if isinstance(recs, list):      # 项目 09 的 compat.json 是逐格记录的列表
            results["compat"] = {"total": len(recs), "pass": sum(r["verdict"] == "PASS" for r in recs),
                                 "failed": [r["id"] for r in recs if r["verdict"] != "PASS"]}
    if results["locate"] and isinstance(results["locate"], list):     # 项目 04 的 locate.json 是逐缺陷记录的列表
        recs = results["locate"]
        results["locate"] = {"total": len(recs), "hit": sum(bool(r["hit"]) for r in recs),
                             "missed": [r["located"] for r in recs if not r["hit"]]}
    if results["soak"] and "soak" in results["soak"]:                 # 项目 08 的 soak.json 外面还包着 leak / faults
        results["soak"] = results["soak"]["soak"]
    result = evaluate(results, crit)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    if args.out:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        render_report(Path(args.out), result, results, {"version": args.version, "commit": commit or "-",
                                                        "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    return 1 if result["verdict"] == "NO-GO" else 0


if __name__ == "__main__":
    raise SystemExit(main())
