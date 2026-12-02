"""发布门禁的用例：全绿夹具判 GO；坏夹具（定位未全命中 + TPOT 回归 20% + 一个未关闭 P1）判 NO-GO 且恰好列出 3 条原因。"""
from __future__ import annotations

import pytest

import copy

from framework.release_gate import evaluate, load_defects, load_junit

pytestmark = pytest.mark.nocard

CRIT = {"function": {"pass_rate": 1.0}, "precision": {"locate_hit_rate": 1.0},
        "performance": {"ttft_regression_max": 0.10, "tpot_regression_max": 0.10},
        "stability": {"soak_error_rate_max": 0.001, "soak_rss_slope_max": 20, "soak_quality_min": 0.95, "soak_ttft_drift_max": 0.20},
        "defects": {"p0_open_max": 0, "p1_open_max": 0, "p2_open_max": 5}, "compat": {"pass_rate_min": 0.80}}


def _group(ttft, tpot):
    return {"completed": 20, "ttft": {"p50": ttft}, "tpot": {"p50": tpot}}


def green(tmp_path) -> dict:
    xml = tmp_path / "junit.xml"
    xml.write_text('<testsuites><testsuite name="pytest" tests="30" failures="0" errors="0" skipped="1">'
                   + "".join(f'<testcase classname="test_{f}" name="t{i}"/>' for f in ("ops", "mutants", "tolerance") for i in range(10))
                   + "</testsuite></testsuites>")
    defects = tmp_path / "defects.yaml"
    defects.write_text("- {id: BUG-001, severity: P2, status: open, title: x}\n")
    return {"junit": load_junit(xml), "bench_current": {"matrix": [_group(0.10, 0.003), _group(0.50, 0.010)]},
            "bench_baseline": {"matrix": [_group(0.10, 0.003), _group(0.50, 0.010)]},
            "soak": {"summary": {"error_rate": 0.0, "errors": 0, "requests": 1000, "leak": {"leak": False, "slope_mb_per_h": 2.0, "r2": 0.3},
                                 "quality_min": 1.0, "ttft_drift": 0.02}},
            "defects": load_defects(defects), "locate": {"hit": 5, "total": 5}, "compat": {"total": 21, "pass": 20, "failed": ["x"]}}


def test_green_fixture_gives_go(tmp_path):
    res = evaluate(green(tmp_path), CRIT)
    assert res["verdict"] == "GO" and res["reasons"] == []
    cats = {c["category"] for c in res["checks"]}
    assert cats == {"function", "precision", "performance", "stability", "defects", "compat"}   # 六类门禁都有判定


def test_bad_fixture_gives_no_go_with_three_reasons(tmp_path):
    bad = copy.deepcopy(green(tmp_path))
    bad["locate"] = {"hit": 4, "total": 5, "missed": ["layer_lowprec"]}                 # 精度：一个缺陷没定位到
    bad["bench_current"]["matrix"][1]["tpot"]["p50"] = 0.012                            # 性能：TPOT 回归 20%
    bad["defects"].append({"id": "BUG-901", "severity": "P1", "status": "assigned", "title": "x"})   # 缺陷：未关闭的 P1
    res = evaluate(bad, CRIT)
    assert res["verdict"] == "NO-GO" and len(res["reasons"]) == 3
    assert any("定位演练" in r for r in res["reasons"]) and any("TPOT" in r for r in res["reasons"]) and any("P1" in r for r in res["reasons"])
    assert not any("TTFT" in r for r in res["reasons"])                                 # TTFT 没回归，不该被点名


def test_missing_stability_report_blocks_release(tmp_path):
    bad = green(tmp_path)
    bad["soak"] = None                                                                # 没跑长稳就不能发版
    res = evaluate(bad, CRIT)
    assert res["verdict"] == "NO-GO" and any("长稳报告" in r for r in res["reasons"])
