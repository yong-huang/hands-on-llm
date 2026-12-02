"""trace_tools 的单元测试：用手工构造的 Chrome Trace 断言热点表、最外层判定、空闲间隙与同步计数的精确值。"""
from __future__ import annotations

import pytest

import json

from framework.trace_tools import analyze, count_ops, hotspots, idle_gaps, load_events, top_level

pytestmark = pytest.mark.nocard


def _trace(tmp_path):
    """tid 1 上：A[0,10)  B[10,40){ C[12,15) D[20,30) }  (空 10us)  E[50,60) I[60,61) item  I[61,62) item；tid 2 上一个无关事件。"""
    evs = [("A", 0, 10), ("B", 10, 30), ("C", 12, 3), ("D", 20, 10), ("E", 50, 10), ("aten::item", 60, 1), ("aten::item", 61, 1)]
    events = [{"ph": "X", "name": n, "cat": "cpu_op", "tid": 1, "ts": ts, "dur": dur} for n, ts, dur in evs]
    events.append({"ph": "X", "name": "Z", "cat": "cpu_op", "tid": 2, "ts": 100, "dur": 5})
    events.append({"ph": "i", "name": "ProfilerStep#1", "cat": "user_annotation", "tid": 1, "ts": 0})   # 非完整事件，应被忽略
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"traceEvents": events}))
    return p


def test_top_level_excludes_nested_events(tmp_path):
    evs = load_events(_trace(tmp_path))
    assert [e.name for e in top_level(evs) if e.tid == 1] == ["A", "B", "E", "aten::item", "aten::item"]


def test_hotspots_exact_values(tmp_path):
    evs = load_events(_trace(tmp_path))
    rows = {r["name"]: r for r in hotspots(evs)}
    assert rows["B"]["total_us"] == 30 and rows["A"]["total_us"] == 10 and rows["E"]["total_us"] == 10
    assert "C" not in rows and "D" not in rows                               # 嵌套事件不重复计时
    assert rows["B"]["pct"] == 30 / 52                                       # 主线程最外层总耗时 10+30+10+1+1 = 52us（tid 2 的 Z 不计）
    nested = {r["name"]: r for r in hotspots(evs, nested=True)}
    assert nested["C"]["total_us"] == 3 and nested["B"]["count"] == 1


def test_idle_gaps_and_sync_counts(tmp_path):
    evs = load_events(_trace(tmp_path))
    gaps = idle_gaps(evs)
    assert gaps["tid"] == 1 and gaps["count"] == 1 and gaps["total_us"] == 10 and gaps["max_us"] == 10
    assert count_ops(evs) == {"aten::item": 2}
    report = analyze(_trace(tmp_path))
    assert report["events"] == 8 and report["top_level"] == 6
    assert report["hotspots"][0]["name"] == "B"
