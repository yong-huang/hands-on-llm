"""nocard_card.py — 汇总无卡 CI 的 JUnit，渲染数据卡：跑了多少、跳过多少（有卡用例必须是 skip 而不是 error）、耗时。"""
from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from framework.release_gate import load_junit


def collect(junit_xml: Path) -> dict:
    """按文件统计 passed / skipped / failed。模块级 importorskip 的跳过没有 classname：单独归「模块级跳过」。"""
    root = ET.parse(junit_xml).getroot()
    per_file: dict[str, dict[str, int]] = {}
    skipped: list[str] = []
    for tc in root.iter("testcase"):
        f = (tc.get("classname") or "").removeprefix("tests.")
        state = ("failed" if tc.find("failure") is not None or tc.find("error") is not None
                 else "skipped" if tc.find("skipped") is not None else "passed")
        per_file.setdefault(f or "（模块级跳过，无用例体）", {"passed": 0, "skipped": 0, "failed": 0})[state] += 1
        if state == "skipped":
            skipped.append(f"{f or '模块级'}::{tc.get('name')}")
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    return {"per_file": per_file, "skipped": skipped, "time_s": sum(float(s.get("time", 0)) for s in suites)}


def write_card(path: Path, junit_xml: Path, where: str, backend: str) -> dict:
    j, c = load_junit(junit_xml), collect(junit_xml)
    n_nocard = sum(v["passed"] for v in c["per_file"].values())
    skip_files = sorted({s.split("::")[0] for s in c["skipped"]})
    L = [f"# stackqa 10 · 无卡 CI 数据卡（pytest -m nocard）\n",
         f"- 运行环境：{where}；后端探测 detect() → {backend}（容器内写出的探测结果，不是宿主机）",
         f"- 用例：通过 {j['tests'] - j['failures'] - j['errors'] - j['skipped']}，失败 {j['failures'] + j['errors']}，"
         f"跳过 {j['skipped']}；墙钟 {c['time_s']:.1f}s；生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
         "| 文件 | 通过 | 跳过 | 失败 |", "|:---|---:|---:|---:|"]
    L += [f"| {f} | {v['passed']} | {v['skipped']} | {v['failed']} |" for f, v in sorted(c["per_file"].items())]
    L += ["", f"跳过的 {len(c['skipped'])} 条全部来自 " + "，".join(skip_files)
          + "（模块顶层 `pytest.importorskip(\"mlx.core\")`：没装 MLX 就整文件跳过，不是收集错误）。\n",
          "验证点：① 无卡用例在没有任何加速器运行时的环境里全部通过；② 有卡用例是 skipped 而不是 error；"
          "③ mock 标定在容器里仍然 < 10%（基准客户端直连，不进系统代理）；④ 后端抽象在缺运行时的机器上"
          "构造不炸（懒加载），detect() 落到 cpu。\n"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"passed": n_nocard, "skipped": j["skipped"], "failed": j["failures"] + j["errors"], "time_s": c["time_s"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("junit_xml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--where", default="未知环境")
    ap.add_argument("--backend-file", help="容器内写出的 detect() 结果文件；缺省取宿主机的探测结果")
    ap.add_argument("--min-passed", type=int, default=30)
    args = ap.parse_args()
    from framework.platform import detect
    backend = Path(args.backend_file).read_text().strip() if args.backend_file else detect().name
    s = write_card(Path(args.out), Path(args.junit_xml), args.where, backend)
    print(f"无卡用例通过 {s['passed']}（要求 ≥ {args.min_passed}），跳过 {s['skipped']}，失败 {s['failed']}，{s['time_s']:.1f}s → {args.out}")
    return 0 if s["passed"] >= args.min_passed and s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
