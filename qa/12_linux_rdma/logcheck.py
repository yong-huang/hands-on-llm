"""logcheck.py — 服务日志分析器：从 access log 里算吞吐 / 延迟分位 / 错误率，并抓出可疑时段。

真实用途：压测跑完，服务端日志是最不会骗人的证据。这个分析器回答三个问题——
  ① 这段时间服务了多少请求、吞吐多少；② TTFT / 时长的分位数（p50/p90/p99）；
  ③ 错误集中在哪些秒（一眼看出「哪一刻开始坏的」），以及比 p50 慢 5 倍以上的离群请求。
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

LINE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2} \S+) - 127\.0\.0\.1.*\"POST (?P<path>\S+) HTTP/1\.1\" (?P<status>\d+).*?"
                  r"ttft=(?P<ttft>\d+)ms dur=(?P<dur>[\d.]+)s")


def parse(path: Path) -> list[dict]:
    reqs = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = LINE.match(ln)
        if m:
            reqs.append({"ts": m["ts"], "path": m["path"], "status": int(m["status"]),
                         "ttft_ms": int(m["ttft"]), "dur_s": float(m["dur"])})
    return reqs


def pctl(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(q / 100 * len(s)))]


def analyze(reqs: list[dict]) -> dict:
    ok = [r for r in reqs if r["status"] == 200]
    bad = [r for r in reqs if r["status"] >= 500]
    dur = [r["dur_s"] for r in ok]
    ttft = [r["ttft_ms"] for r in ok]
    span = (max((r["ts"] for r in reqs), default="")[:19], min((r["ts"] for r in reqs), default="")[:19])
    # 错误集中时段：按秒聚合 5xx，任何一秒 ≥ 2 个 5xx 就报
    err_by_sec: dict[str, int] = defaultdict(int)
    for r in bad:
        err_by_sec[r["ts"][:19]] += 1
    hot = {sec: n for sec, n in err_by_sec.items() if n >= 2}
    p50 = pctl(dur, 50)
    outliers = [r for r in ok if r["dur_s"] > 5 * max(p50, 1e-9)]
    return {"total": len(reqs), "ok": len(ok), "err5xx": len(bad),
            "err_rate": len(bad) / len(reqs) if reqs else 0.0,
            "window": f"{span[1]} → {span[0]}",
            "dur_p50_s": p50, "dur_p90_s": pctl(dur, 90), "dur_p99_s": pctl(dur, 99),
            "ttft_p50_ms": pctl(ttft, 50), "ttft_p99_ms": pctl(ttft, 99),
            "qps": len(reqs) / max((pctl([r["dur_s"] for r in reqs], 100) * len(reqs) / max(len(reqs), 1), 1e-9)),  # 近似：总时长未知时用最慢请求兜底
            "hot_seconds": hot, "outliers": outliers[:10]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--max-err-rate", type=float, default=0.02)
    args = ap.parse_args()
    reqs = parse(Path(args.log))
    if not reqs:
        print("没解析到任何请求行：日志格式对不上？")
        return 2
    a = analyze(reqs)
    print(f"窗口 {a['window']}  请求 {a['total']}（5xx {a['err5xx']}，错误率 {a['err_rate']:.2%}）")
    print(f"时长 p50 {a['dur_p50_s']:.2f}s  p90 {a['dur_p90_s']:.2f}s  p99 {a['dur_p99_s']:.2f}s | "
          f"TTFT p50 {a['ttft_p50_ms']:.0f}ms  p99 {a['ttft_p99_ms']:.0f}ms")
    if a["hot_seconds"]:
        print(f"错误集中时段（一秒内 ≥2 个 5xx）：{len(a['hot_seconds'])} 秒 → 先查这些时刻的系统事件")
    else:
        print("错误分散：无单秒 ≥2 个 5xx 的集中时段")
    print(f"慢 5 倍以上的离群请求 {len(a['outliers'])} 条（前 10）："
          + "，".join(f"{r['ts']} {r['dur_s']:.1f}s" for r in a["outliers"]))
    ok = a["err_rate"] <= args.max_err_rate
    print(f"结论：错误率 {a['err_rate']:.2%}（上限 {args.max_err_rate:.1%}）——{'通过' if ok else '超限'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
