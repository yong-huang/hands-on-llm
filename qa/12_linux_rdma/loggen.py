"""loggen.py — 造一份"像模像样"的服务日志：请求行、预处理进度、偶发 5xx 与慢请求（供 logcheck 演练）。

格式对齐 mlx_lm.server（uvicorn/werkzeug 风格的 access log + 内部进度行），时间戳递增，
并发段用多线程交错写入模拟真实乱序。
"""
from __future__ import annotations

import argparse
import random
import threading
import time
from pathlib import Path


def fmt(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f",%03d" % int((t % 1) * 1000)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--out", default="tmp/serving.log")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--error-rate", type=float, default=0.01, help="5xx 占比（制造一点问题让分析器去抓）")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    t0 = time.time() - 3600
    lock = threading.Lock()
    lines: list[str] = []

    def log(t: float, text: str) -> None:
        with lock:
            lines.append(f"{fmt(t)} - {text}")

    def serve_one(i: int) -> None:
        t = t0 + rng.expovariate(args.requests / 3600) * (i + 1) / args.requests * 3600 / args.requests  # 泊松到达
        t = t0 + 3600.0 * i / args.requests + rng.uniform(0, 2)              # 简化：均匀铺开 + 抖动
        slow = rng.random() < 0.03                                            # 3% 慢请求
        ttft = rng.uniform(0.6, 1.0) + (rng.uniform(3, 6) if slow else 0)
        dur = ttft + rng.uniform(1.0, 4.0) * (3 if slow else 1)
        bad = rng.random() < args.error_rate
        log(t, f"POST /v1/completions req={i} isl={rng.choice([128, 1024, 4096])} osl=128")
        log(t + 0.05, f"    Prompt processing progress: {rng.randint(64, 4096)}/4096")
        status = rng.choice([500, 502, 503]) if bad else 200
        log(t + dur, f'127.0.0.1 - - [{time.strftime("%d/%b/%Y %H:%M:%S", time.localtime(t + dur))}] '
                     f'"POST /v1/completions HTTP/1.1" {status} - ttft={ttft * 1e3:.0f}ms dur={dur:.2f}s')

    threads = [threading.Thread(target=serve_one, args=(i,)) for i in range(args.requests)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    lines.sort()                                                             # 落盘前按时间排序（线程交错会被排序还原）
    out = args.out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"写了 {args.requests} 个请求（{args.error_rate:.1%} 错误率、3% 慢请求）→ {out}")


if __name__ == "__main__":
    main()
