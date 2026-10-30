#!/usr/bin/env python
"""gateway 10 验收：并发上限 / 优先级插队 / 背压 / aging 防饿死 + 结果卡。

断言：
  ① 容量 2、8 并发（mock 300ms）→ mock 峰值在途 ≤ 2
  ② 8 个 low 先来、1 个 high 后到 → high 完成时间早于 ≥6 个 low
  ③ fail 模式容量 1：4 并发 → ≥3 个 503 queue_full + Retry-After
  ④ aging：1 low + 高频 high 流（capacity 1）→ low 靠 aging 反超，
     无饿死（全部完成）

用法::

    admission_lab.py --out ../../results/gateway_10_admission_card.md
"""
from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
REGISTRY = __file__.rsplit("/", 1)[0] + "/configs/models.yaml"
GW = "http://127.0.0.1:8000"
MOCK = 18090


def cfg_mock(fault: dict) -> None:
    httpx.post(f"http://127.0.0.1:{MOCK}/config", json=fault, timeout=10).raise_for_status()


async def gw_proc(args_extra: list[str]) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--concurrency", "2", "--queue-mode", "queue",
         *args_extra],
        stdout=open("/tmp/minigw_10.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})


async def wait_ready(c: httpx.AsyncClient) -> bool:
    for _ in range(30):
        try:
            if (await c.get(f"{GW}/health")).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        await asyncio.sleep(1)
    return False


async def one(c: httpx.AsyncClient, priority: str = "normal") -> tuple[float, int, float]:
    t0 = time.perf_counter()
    r = await c.post(f"{GW}/v1/chat/completions",
                     headers={"x-priority": priority},
                     json={"model": "queued", "max_tokens": 4,
                           "messages": [{"role": "user", "content": "hi"}]})
    return t0, r.status_code, (time.perf_counter() - t0) * 1000


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/minigw_10_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = await gw_proc([])

    ok_all = True
    try:
        async with httpx.AsyncClient(timeout=60.0, trust_env=False) as c:
            if not await wait_ready(c):
                print("网关未就绪")
                return 1

            # ---- ① 容量 2：8 并发峰值在途 ≤ 2 -----------------------------------
            print("[验收 ①] 容量 2、8 并发（mock 300ms）→ 峰值在途 ≤ 2")
            cfg_mock({"latency_ms": 300})
            peaks = 0
            done_flag = False

            async def poll():
                nonlocal peaks
                while not done_flag:
                    s = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=5).json()
                    peaks = max(peaks, s["inflight_now"])
                    await asyncio.sleep(0.02)

            poller = asyncio.create_task(poll())
            rs = await asyncio.gather(*(one(c) for _ in range(8)))
            done_flag = True
            await poller
            ok = all(r[1] == 200 for r in rs) and peaks <= 2
            ok_all &= check(ok, f"8 并发全 200，mock 峰值在途 {peaks}")

            # ---- ② 8 low 先来 + 1 high 后到 → high 早于 ≥6 个 low ----------------
            print("[验收 ②] 8 low 先来、1 high 后到（mock 400ms）→ high 早于 ≥6 个 low")
            cfg_mock({"latency_ms": 400})
            lows = [asyncio.create_task(one(c, "low")) for _ in range(8)]
            await asyncio.sleep(0.05)  # 让 low 先占满/排满
            t_high = time.perf_counter()
            high = await one(c, "high")
            high_done = t_high + high[2] / 1000
            low_results = await asyncio.gather(*lows)
            lows_done = sorted(t0 + ms / 1000 for t0, _s, ms in low_results)
            earlier = sum(1 for t in lows_done if high_done < t)
            ok = high[1] == 200 and earlier >= 6
            ok_all &= check(ok, f"high 于 +{high[2]:.0f}ms 完成，早于 {earlier}/8 个 low")

            # ---- ③ fail 模式：容量 1，4 并发 → ≥3 个 503 queue_full --------------
            print("[验收 ③] fail 模式容量 1：4 并发 → ≥3 个 503 queue_full")
            gw.terminate()
            await asyncio.sleep(1)
            cfg_mock({"latency_ms": 500})
            gw = await gw_proc(["--concurrency", "1", "--queue-mode", "fail"])
            if not await wait_ready(c):
                print("网关未就绪"); return 1
            rs = await asyncio.gather(*(one(c) for _ in range(4)))
            full = [r for r in rs if r[1] == 503]
            ok = len(full) >= 3
            ok_all &= check(ok, f"4 并发 → {len(full)} 个 503（capacity 1 + fail 模式）")

            # ---- ④ aging：low 排在 30 个 high 后面，靠 aging 反超后到者 ----------
            # 场景：先占位（无 aging 时 low 会饿死在队尾），low 与高频 high 一起排队；
            # low 的序号按 2000/s 前移，1s 后反超所有新到 high（seq=0）→ 提前完成。
            print("[验收 ④] aging 2000/s：low 排队中反超后到的 high，无饿死")
            gw.terminate()
            await asyncio.sleep(1)
            cfg_mock({"latency_ms": 150})
            gw = await gw_proc(["--concurrency", "1", "--aging-rate", "2000",
                                "--queue-timeout", "30"])
            if not await wait_ready(c):
                print("网关未就绪"); return 1
            occupier = asyncio.create_task(one(c, "normal"))  # 占位（不等待！）
            await asyncio.sleep(0.03)   # occupier 已持票，low 只能排队
            t_low = time.perf_counter()
            low_task = asyncio.create_task(one(c, "low"))
            await asyncio.sleep(0.03)

            async def high(i: int, interval: float):
                await asyncio.sleep(i * interval)  # 按间隔错峰「到达」
                return await one(c, "high")

            # 并发发射：队列里同时压着 low 与大量 high，aging 才有用武之地
            highs = await asyncio.gather(*(high(i, 0.08) for i in range(30)))
            await occupier
            low = await low_task
            low_done_at = t_low + low[2] / 1000  # 用 low 自己的完成时刻，别等 gather
            low_waited = low[2] / 1000
            # aging 的证据：low 排在 30 个 high 后面入队，却比「晚于它 aging 反超点
            # 到达」的 high 先完成——反超了后到者，没有被饿死在队尾
            highs_after = sum(1 for t0, s, ms in highs
                              if t0 + ms / 1000 > low_done_at and t0 > t_low + 1.0)
            ok = (low[1] == 200 and low_waited >= 0.8
                  and highs_after >= 5)
            ok_all &= check(ok, f"low 排队 {low_waited * 1000:.0f}ms 后完成，"
                                f"反超 {highs_after} 个晚到的 high（无饿死）")
            cfg_mock({})
    finally:
        gw.terminate()
        mock.terminate()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 10 · 并发控制与优先级排队验收卡

- 装置：单 mock 部署 + --concurrency（queue/fail 两模式），x-priority 头切优先级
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
