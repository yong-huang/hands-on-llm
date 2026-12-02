"""soak.py — 长稳（soak）测试框架：按时间片持续加压 + 周期采样 + 泄漏检测 + 输出质量漂移检测（纯函数库）。

一次长稳 = 若干个时间片（slice）。每个时间片按当时的并发上限跑闭环负载，结束时采一个样本：
  rss_mb          服务进程常驻内存（ps -o rss）
  fds             服务进程打开的文件描述符数（lsof -p；超时记 -1）
  therm           热状态（pmset -g therm 的说明行）
  ttft_p50/tpot_p50   本时间片内请求的 TTFT / TPOT 中位数
泄漏检测：对 RSS 序列做最小二乘直线拟合，斜率（MB/h）与 R² 双条件——斜率大且确实沿直线增长才算泄漏；
内存台阶式上涨（缓存扩张后平台化）R² 低，不算。
质量漂移：每隔一段时间用固定的 20 条 prompt 做贪心续写，与首轮输出逐 token 比对（这里比的是文本）。
"""
from __future__ import annotations

import statistics
import subprocess
import time
from dataclasses import dataclass

from framework.bench import Request, RequestResult, build_prompt, run_group
from framework.serving import Server


def rss_mb(pid: int) -> float:
    """ps 取不到（精简容器没有 procps）时记 NaN：取不到 ≠ 0 占用。"""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout.strip()
    except (subprocess.TimeoutExpired, OSError):
        return float("nan")
    return int(out) / 1024 if out else float("nan")


def fd_count(pid: int, timeout_s: float = 5.0) -> int:
    """lsof -p 只枚举一个进程；超时或失败记 -1（本机 lsof 对全系统端口扫描极慢，绝不用那种用法）。"""
    try:
        r = subprocess.run(["lsof", "-p", str(pid), "-Fn"], capture_output=True, text=True, timeout=timeout_s)
    except (subprocess.TimeoutExpired, OSError):        # 超时，或这台机器根本没装 lsof（精简容器）
        return -1
    if r.returncode != 0:                               # 进程不存在 / lsof 自己出错：记"不知道"，不能记 0
        return -1
    return sum(1 for line in r.stdout.splitlines() if line.startswith("f"))


def therm() -> str:
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
    except (subprocess.TimeoutExpired, OSError):
        return "无 pmset（非 macOS）"
    notes = [ln.split("Note: ", 1)[1] for ln in out.splitlines() if "Note: " in ln]
    return "；".join(notes) if notes else out.strip().replace("\n", " ")


def linreg(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """最小二乘：返回 (斜率, R²)。样本不足或 x 无变化时返回 (nan, nan)。"""
    n = len(xs)
    if n < 3 or max(xs) == min(xs):
        return float("nan"), float("nan")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys)) / ss_tot if ss_tot > 0 else 1.0
    return slope, max(0.0, min(1.0, r2))


def leak_verdict(samples: list[dict], slope_limit_mb_h: float = 20.0, r2_min: float = 0.8) -> dict:
    """RSS 随时间的线性拟合：斜率超过 slope_limit_mb_h 且 R² ≥ r2_min 才算泄漏。"""
    if len(samples) < 3:
        return {"slope_mb_per_h": float("nan"), "r2": float("nan"), "leak": False, "reason": "样本不足 3 个"}
    slope_per_s, r2 = linreg([s["t"] for s in samples], [s["rss_mb"] for s in samples])
    slope_h = slope_per_s * 3600
    leak = slope_h > slope_limit_mb_h and r2 >= r2_min
    reason = (f"RSS 斜率 {slope_h:+.1f} MB/h（上限 {slope_limit_mb_h:.0f}），R² {r2:.3f}" + ("——沿直线持续增长，判泄漏" if leak else "，不满足泄漏的双条件"))
    return {"slope_mb_per_h": slope_h, "r2": r2, "leak": leak, "reason": reason}


@dataclass
class SliceReport:
    t: float                         # 时间片结束时刻（相对长稳开始，秒）
    concurrency: int
    requests: int
    errors: dict
    ttft_p50: float
    tpot_p50: float
    rss_mb: float
    fds: int
    therm: str


class Soak:
    def __init__(self, tok, filler: str, isl: int = 1024, osl: int = 128, nonce_start: int = 300_000) -> None:
        self.tok, self.filler, self.isl, self.osl = tok, filler, isl, osl
        self.nonce = nonce_start
        self.golden: dict[int, str] = {}        # 质量漂移检测的基准输出（首轮）

    def _requests(self, n: int, isl: int | None = None, osl: int | None = None) -> list[Request]:
        out = []
        for _ in range(n):
            self.nonce += 1
            prompt, ptok = build_prompt(self.tok, isl or self.isl, self.nonce, self.filler)
            out.append(Request(prompt, ptok, osl or self.osl))
        return out

    async def _load_for(self, server: Server, seconds: float, concurrency: int, batch: int = 16) -> list[RequestResult]:
        """闭环负载跑满 seconds：一批一批地发（每批 batch 个请求、并发上限 concurrency），到时间为止。"""
        end = time.perf_counter() + seconds
        results: list[RequestResult] = []
        while time.perf_counter() < end:
            s, res = await run_group(server.base, server.model, self._requests(batch), concurrency, self.tok)
            results += res
        return results

    async def slice(self, server: Server, seconds: float, concurrency: int, t_end: float) -> SliceReport:
        res = await self._load_for(server, seconds, concurrency)
        done = [r for r in res if r.error is None and r.status == 200]
        errs: dict[str, int] = {}
        for r in res:
            if r.error or r.status != 200:
                if r.status == -1:                   # 网络层异常（连接被拒 / 超时）
                    k = f"异常 {r.error}"
                else:
                    k = f"HTTP {r.status}: {r.error}" if r.error else f"HTTP {r.status}"
                errs[k] = errs.get(k, 0) + 1
        ttft = [r.ttft for r in done if r.ttft is not None]
        tpot = [(r.latency - r.ttft) / (r.output_tokens - 1) for r in done if r.ttft is not None and r.output_tokens > 1]
        return SliceReport(t=t_end, concurrency=concurrency, requests=len(res), errors=errs,
                           ttft_p50=statistics.median(ttft) if ttft else float("nan"),
                           tpot_p50=statistics.median(tpot) if tpot else float("nan"),
                           rss_mb=rss_mb(server.pid), fds=fd_count(server.pid), therm=therm())

    async def quality(self, server: Server, n: int = 20, max_tokens: int = 32) -> dict:
        """固定的 n 条 prompt（编号固定）做贪心续写，与基准输出逐字符比对。返回一致率与基准是否刚建立。"""
        reqs = []
        for i in range(n):
            prompt, ptok = build_prompt(self.tok, 64, 900_000 + i, self.filler)
            reqs.append(Request(prompt, ptok, max_tokens))
        _, res = await run_group(server.base, server.model, reqs, 4, self.tok)
        texts = {}
        for i, r in enumerate(res):
            if r.error is None and r.status == 200:
                texts[i] = r.text
        if not self.golden:
            self.golden = texts
            return {"match": 1.0, "n": len(texts), "baseline": True}
        same = sum(1 for i, t in texts.items() if self.golden.get(i) == t)
        return {"match": same / len(texts) if texts else 0.0, "n": len(texts), "baseline": False}
