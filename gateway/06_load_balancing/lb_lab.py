#!/usr/bin/env python
"""gateway 06 验收：四种负载均衡策略的分布断言 + 结果卡。

装置：三个 mock 实例（:18090/91/92，固定应答）作 qwen-4b 的部署组，
策略经 x-lb-strategy 请求头热切换（免重启）。

断言：
  ① round_robin：30 请求 → 三部署 10/10/10（±1）
  ② weighted 6/3/1：300 请求 → 180/90/30（平滑 WRR 整周期零偏差）
  ③ ewma_latency：mock-2 加 500ms 延迟 → ≥80% 流量落快后端（mock-1/3）
  ④ least_inflight：8 并发 × 全部署 400ms 延迟 → 三实例 mock 上报的
     峰值在途 max-min ≤ 1

用法::

    lb_lab.py --out ../../results/gateway_06_lb_card.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
REGISTRY = __file__.rsplit("/", 1)[0] + "/configs/models.yaml"
GW_PORT = 8000
MOCK_PORTS = [18090, 18091, 18092]
GATEWAY = f"http://127.0.0.1:{GW_PORT}"


def config_mock(port: int, cfg: dict) -> None:
    httpx.post(f"http://127.0.0.1:{port}/config", json=cfg, timeout=10).raise_for_status()


def stats_mock(port: int) -> dict:
    return httpx.get(f"http://127.0.0.1:{port}/stats", timeout=10).json()


async def fire(client: httpx.AsyncClient, n: int, strategy: str | None = None,
               concurrency: int = 1) -> list[httpx.Response]:
    headers = {"x-lb-strategy": strategy} if strategy else {}
    sem = asyncio.Semaphore(concurrency)

    async def one() -> httpx.Response:
        async with sem:
            return await client.post(f"{GATEWAY}/v1/chat/completions", headers=headers,
                                     json={"model": "qwen-4b", "max_tokens": 8,
                                           "messages": [{"role": "user", "content": "hi"}]})

    return list(await asyncio.gather(*(one() for _ in range(n))))


async def distribution(client: httpx.AsyncClient, n: int, strategy: str,
                       concurrency: int = 1) -> dict[str, int]:
    """从网关日志取不到，改为从响应无法区分——改用 mock /stats 的 seen 增量对账。"""
    before = {p: stats_mock(p)["seen"] for p in MOCK_PORTS}
    rs = await fire(client, n, strategy, concurrency)
    assert all(r.status_code == 200 for r in rs), \
        f"non-200: {[r.status_code for r in rs if r.status_code != 200][:5]}"
    after = {p: stats_mock(p)["seen"] for p in MOCK_PORTS}
    return {f"mock-{i+1}": after[p] - before[p] for i, p in enumerate(MOCK_PORTS)}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    mocks = [subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(p)],
        stdout=open(f"/tmp/minigw_06_mock{p}.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"}) for p in MOCK_PORTS]
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", str(GW_PORT),
         "--registry", REGISTRY],
        stdout=open("/tmp/minigw_06.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    ok_all = True
    try:
        async with httpx.AsyncClient(timeout=60.0, trust_env=False) as c:

            async def all_healthy() -> bool:
                try:
                    if (await c.get(f"{GATEWAY}/health")).status_code != 200:
                        return False
                    for p in MOCK_PORTS:
                        if (await c.get(f"http://127.0.0.1:{p}/health")).status_code != 200:
                            return False
                    return True
                except httpx.HTTPError:
                    return False

            deadline = time.time() + 30
            while time.time() < deadline:
                if await all_healthy():
                    break
                await asyncio.sleep(1)
            else:
                print("网关或 mock 未就绪")
                return 1

            for p in MOCK_PORTS:
                config_mock(p, {})

            # ---- ① round_robin：10/10/10 ±1 --------------------------------
            print("[验收 ①] round_robin：30 请求 → 10/10/10（±1）")
            dist = await distribution(c, 30, "round_robin")
            ok = all(abs(v - 10) <= 1 for v in dist.values())
            ok_all &= check(ok, f"30 请求分布 {dist}")

            # ---- ② weighted 6/3/1：180/90/30 --------------------------------
            print("[验收 ②] weighted 6/3/1：300 请求 → 180/90/30（平滑 WRR）")
            dist = await distribution(c, 300, "weighted")
            ok = (dist["mock-1"] == 180 and dist["mock-2"] == 90
                  and dist["mock-3"] == 30)
            ok_all &= check(ok, f"300 请求分布 {dist}（期望 180/90/30）")

            # ---- ③ ewma_latency：慢后端被淘汰 -------------------------------
            print("[验收 ③] ewma_latency：mock-2 加 500ms → ≥80% 落快后端")
            config_mock(18090, {})
            config_mock(18091, {"latency_ms": 500})
            config_mock(18092, {})
            dist = await distribution(c, 100, "ewma_latency")
            fast = dist["mock-1"] + dist["mock-3"]
            ok = fast >= 80 and dist["mock-2"] <= 20
            ok_all &= check(ok, f"快后端（mock-1+3）分得 {fast}%（分布 {dist}）")
            config_mock(18091, {})

            # ---- ④ least_inflight：并发下在途均衡 ----------------------------
            print("[验收 ④] least_inflight：8 并发 × 400ms 延迟 → 峰值在途 max-min ≤ 1")
            for p in MOCK_PORTS:
                config_mock(p, {"latency_ms": 400})
            peaks = {p: 0 for p in MOCK_PORTS}

            async def poll_peaks():
                while not done_flag:
                    for p in MOCK_PORTS:
                        peaks[p] = max(peaks[p], stats_mock(p)["inflight_now"])
                    await asyncio.sleep(0.02)

            done_flag = False
            poller = asyncio.create_task(poll_peaks())
            await asyncio.sleep(0.1)
            rs = await fire(c, 8, "least_inflight", concurrency=8)
            await asyncio.sleep(0.6)  # 等最后一波处理完，让 poller 抓到峰值
            done_flag = True
            await poller
            ok = all(r.status_code == 200 for r in rs)
            spread = max(peaks.values()) - min(peaks.values())
            ok = ok and spread <= 1
            ok_all &= check(ok, f"8 并发 200 全过，峰值在途 {peaks}（max-min={spread}）")
            for p in MOCK_PORTS:
                config_mock(p, {})
    finally:
        gw.terminate()
        for m in mocks:
            m.terminate()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 06 · 负载均衡策略验收卡（RR / 加权 / EWMA / 最少在途）

- 装置：三个 mock 实例作 qwen-4b 部署组（weight 6/3/1），x-lb-strategy 请求头热切换
- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}

{rows}

## 结论

{verdict}
"""
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(card)
        print(f"结果卡: {args.out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
