"""perf_exp.py — 性能回归实验的公共部分：对 mock / 真服务各做「一次运行」并取回每请求 TPOT（项目 06 与其用例共用）。"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from framework.bench import Request, RequestResult, build_prompt, run_group   # noqa: E402


def tpots(results: list[RequestResult]) -> list[float]:
    """每请求 TPOT（秒）：输出 token 数 ≤ 1 的请求不计。"""
    return [(r.latency - r.ttft) / (r.output_tokens - 1) for r in results
            if r.error is None and r.status == 200 and r.ttft is not None and r.output_tokens > 1]


class Counter:
    def __init__(self, start: int = 100_000) -> None:
        self.n = start

    def next(self) -> int:
        self.n += 1
        return self.n


def mock_run(base: str, requests: int, tokens: int, concurrency: int, extra_delay_ms: float = 0.0,
             counter: Counter | None = None) -> list[float]:
    """对 mock 服务跑一次运行，返回每请求 TPOT。extra_delay_ms 在每个 token 间隔上叠加（注入退化）。"""
    counter = counter or Counter()
    reqs = [Request(f"编号 {counter.next()}-{i}", 0, tokens, {"mock_extra_delay_ms": extra_delay_ms}) for i in range(requests)]
    _, res = asyncio.run(run_group(base, "mock-echo", reqs, concurrency))
    return tpots(res)


def real_run(base: str, model: str, tok, counter: Counter, isl: int, osl: int, requests: int, concurrency: int,
             filler: str) -> tuple[list[float], dict]:
    """对真服务跑一次运行，返回 (每请求 TPOT, 汇总)。"""
    reqs = []
    for _ in range(requests):
        prompt, ptok = build_prompt(tok, isl, counter.next(), filler)     # nonce 用计数器：前缀缓存不能命中
        reqs.append(Request(prompt, ptok, osl))
    s, res = asyncio.run(run_group(base, model, reqs, concurrency, tok))
    return tpots(res), s
