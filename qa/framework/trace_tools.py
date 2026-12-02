"""trace_tools.py — Chrome Trace Event 格式的轻量分析器：热点表、空闲间隙、同步与搬运次数（纯标准库）。

torch.profiler 导出的 JSON 就是 Chrome Trace Event 格式：{"traceEvents": [{"ph": "X", "name": ..., "cat": "cpu_op",
"tid": ..., "ts": 微秒, "dur": 微秒}, ...]}。算子事件是嵌套的（aten::linear 里面还有 aten::matmul、aten::add_mm），
所以按名字汇总时提供两种口径：
  nested=False  只统计最外层事件——各算子耗时的占比之和是 100%，用于「时间花在哪」
  nested=True   所有事件都算——与 Perfetto trace_processor 的 select name, sum(dur) from slice 同口径，用于交叉验证
空闲间隙：同一线程上相邻两个最外层事件之间的空白——CPU 在等 GPU（同步点）或在 Python 里做没被 profiler 记录的事。
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

SYNC_PATTERNS = ("synchronize", "item", "_to_copy", "to_copy", "copy_", "cpu", "nonzero")   # 同步 / 搬运类算子名的片段


@dataclass(frozen=True)
class Event:
    name: str
    cat: str
    tid: int
    ts: float
    dur: float


def _tid(e: dict) -> int:
    try:
        return int(e.get("tid", 0))
    except (TypeError, ValueError):
        return 0                                # 元数据行可能塞的是字符串（如 "PyTorch Profiler"）


def load_events(path: str | Path) -> list[Event]:
    """读 Chrome Trace JSON，只留完整的「X」事件（有起止时长的），按 (线程, 起点, 时长降序) 排好。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    evs = [Event(e.get("name", ""), e.get("cat", ""), _tid(e), float(e["ts"]), float(e.get("dur", 0.0)))
           for e in (data["traceEvents"] if isinstance(data, dict) else data) if e.get("ph") == "X"]
    return sorted(evs, key=lambda e: (e.tid, e.ts, -e.dur))


def top_level(events: list[Event]) -> list[Event]:
    """每个线程上取最外层事件：一个事件在前一个最外层事件结束之后才开始，才算最外层。"""
    out: list[Event] = []
    last_end: dict[int, float] = defaultdict(lambda: float("-inf"))
    for e in events:
        if e.ts >= last_end[e.tid]:
            out.append(e)
            last_end[e.tid] = e.ts + e.dur
    return out


def main_thread(events: list[Event]) -> int:
    """主线程 = 最外层事件最多的线程（torch.profiler 的算子都在主线程上）。"""
    counts: dict[int, int] = defaultdict(int)
    for e in top_level(events):
        counts[e.tid] += 1
    return max(counts, key=counts.get) if counts else 0


def hotspots(events: list[Event], nested: bool = False, top: int = 10) -> list[dict]:
    """主线程上按名字汇总：次数、总耗时（微秒）、占比。占比的分母是该线程最外层事件的总耗时。"""
    tid = main_thread(events)
    base = [e for e in events if e.tid == tid] if nested else [e for e in top_level(events) if e.tid == tid]
    total = sum(e.dur for e in top_level(events) if e.tid == tid)
    agg: dict[str, list] = defaultdict(lambda: [0, 0.0])
    for e in base:
        agg[e.name][0] += 1
        agg[e.name][1] += e.dur
    rows = [{"name": n, "count": c, "total_us": d, "pct": d / total if total else 0.0} for n, (c, d) in agg.items()]
    return sorted(rows, key=lambda r: -r["total_us"])[:top]


def idle_gaps(events: list[Event], tid: int | None = None) -> dict:
    """主线程（事件最多的线程，或指定线程）上相邻最外层事件之间的空白：总时长、最大值、个数。"""
    tid = main_thread(events) if tid is None else tid
    evs = [e for e in top_level(events) if e.tid == tid]
    gaps = [b.ts - (a.ts + a.dur) for a, b in zip(evs, evs[1:]) if b.ts > a.ts + a.dur]
    return {"tid": tid, "total_us": sum(gaps), "max_us": max(gaps) if gaps else 0.0, "count": len(gaps),
            "busy_us": sum(e.dur for e in evs)}


def count_ops(events: list[Event], patterns: tuple = SYNC_PATTERNS) -> dict:
    """名字里含同步 / 搬运片段的事件次数（嵌套口径：每次调用都算一次）。"""
    out: dict[str, int] = defaultdict(int)
    for e in events:
        low = e.name.lower()
        for p in patterns:
            if p in low:
                out[e.name] += 1
                break
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def analyze(path: str | Path, top: int = 8) -> dict:
    evs = load_events(path)
    if not evs:
        raise ValueError(f"trace 里没有完整的算子事件：{path}")
    return {"events": len(evs), "top_level": len(top_level(evs)), "hotspots": hotspots(evs, top=top),
            "hotspots_nested": hotspots(evs, nested=True, top=top), "idle": idle_gaps(evs), "sync_ops": count_ops(evs)}


def fmt_ms(us: float) -> str:
    return f"{us / 1000:.2f}ms"
