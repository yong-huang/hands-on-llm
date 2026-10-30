#!/usr/bin/env python
"""gateway 07 验收：重试 / Retry-After / 流式幂等边界 / 回退链 + 结果卡。

断言：
  ① mock-a「前 2 次 503」+ max_attempts=3 → 客户端 200，mock-a 恰好收到 3 次
  ② 429 + Retry-After=2 → 两次请求间隔 ≥2s（mock 时间戳取证）
  ③ 流式：首块已提交后上游断流 → 不重试（seen=1），客户端收到 error 收尾事件
     + [DONE]（而非静默截断）
  ④ failover：mock-a 全故障 → 3 次重试耗尽后回退 mock-b，x-fallback-from: flaky-a

用法::

    retry_lab.py --out ../../results/gateway_07_retry_card.md
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
REGISTRY = __file__.rsplit("/", 1)[0] + "/configs/models.yaml"
GW = "http://127.0.0.1:8000"
A, B = 18093, 18094


def cfg(port: int, fault: dict) -> None:
    httpx.post(f"http://127.0.0.1:{port}/config", json=fault, timeout=10).raise_for_status()


def seen(port: int) -> int:
    return httpx.get(f"http://127.0.0.1:{port}/stats", timeout=10).json()["seen"]


def req_times(port: int) -> list[float]:
    return httpx.get(f"http://127.0.0.1:{port}/stats", timeout=10).json()["req_times"]


def chat(c: httpx.Client, model: str, headers: dict | None = None) -> httpx.Response:
    return c.post(f"{GW}/v1/chat/completions", headers=headers or {}, json={
        "model": model, "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]})


def stream(c: httpx.Client, model: str):
    """返回 (content_events, error_tail, done)。"""
    events, error_tail, done = 0, None, False
    with c.stream("POST", f"{GW}/v1/chat/completions", json={
            "model": model, "stream": True, "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]}) as r:
        if r.status_code != 200:
            return events, f"<http {r.status_code}>", done
        dec = __import__("minigw.sse", fromlist=["SSEDecoder"]).SSEDecoder()
        for chunk in r.iter_bytes():
            for ev in dec.feed(chunk):
                if ev["data"] == "[DONE]":
                    done = True
                    break
                data = json.loads(ev["data"])
                if "error" in data:
                    error_tail = data["error"]["code"]
                elif data["choices"][0].get("delta", {}).get("content"):
                    events += 1
    return events, error_tail, done


def main() -> int:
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
        stdout=open(f"/tmp/minigw_07_mock{p}.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"}) for p in (A, B)]
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--max-attempts", "3", "--retry-base-ms", "100"],
        stdout=open("/tmp/minigw_07.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    ok_all = True
    try:
        with httpx.Client(timeout=120.0, trust_env=False) as c:
            deadline = time.time() + 30
            while time.time() < deadline:
                try:
                    if c.get(f"{GW}/health").status_code == 200 and \
                            all(c.get(f"http://127.0.0.1:{p}/health").status_code == 200
                                for p in (A, B)):
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1)
            else:
                print("网关或 mock 未就绪")
                return 1

            # ---- ① 503 两连 + 重试：恰好 3 次请求 --------------------------------
            print("[验收 ①] 前 2 次 503 + max_attempts=3 → 200 且上游恰好 3 次")
            cfg(A, {"fail_first_n": 2, "fail_status": 503})
            before_a, before_b = seen(A), seen(B)
            r = chat(c, "retry503")
            da, db = seen(A) - before_a, seen(B) - before_b
            ok = r.status_code == 200 and da == 3 and db == 0
            ok_all &= check(ok, f"200，mock-a 收到 {da} 次、mock-b {db} 次"
                                f"（x-fallback-from: {r.headers.get('x-fallback-from', '无')}）")

            # ---- ② 429 + Retry-After=2：间隔 ≥2s ---------------------------------
            print("[验收 ②] 429 + Retry-After=2 → 重试间隔 ≥2s")
            cfg(A, {"fail_first_n": 1, "fail_status": 429, "fail_retry_after": 2})
            before_a = seen(A)
            t0 = time.perf_counter()
            r = chat(c, "retry429")
            elapsed = time.perf_counter() - t0
            times = req_times(A)
            gap = times[-1] - times[-2] if len(times) >= 2 else 0
            ok = r.status_code == 200 and gap >= 2.0
            ok_all &= check(ok, f"200，两次上游请求间隔 {gap:.2f}s ≥ 2.0"
                                f"（客户端总耗时 {elapsed:.2f}s）")

            # ---- ③ 流式提交后断流：不重试，error 收尾 ----------------------------
            print("[验收 ③] 首块提交后断流 → 不重试，error 收尾事件 + [DONE]")
            cfg(A, {"trunc_stream": True})
            before_a, before_b = seen(A), seen(B)
            events, error_tail, done = stream(c, "flaky-stream")
            da, db = seen(A) - before_a, seen(B) - before_b
            ok = events == 2 and error_tail == "upstream_truncated" and done \
                and da == 1 and db == 0
            ok_all &= check(ok, f"2 内容块 + error 收尾（{error_tail}）+ [DONE]，"
                                f"重试 0 次（mock-a {da} 次 / mock-b {db} 次）")
            cfg(A, {})

            # ---- ④ 回退链：a 全故障 → b 接管 --------------------------------------
            print("[验收 ④] mock-a 全故障 → 回退 mock-b，x-fallback-from 标注")
            cfg(A, {"fail_first_n": 99, "fail_status": 503})
            before_a, before_b = seen(A), seen(B)
            r = chat(c, "failover", headers={"x-lb-strategy": "least_inflight"})
            da, db = seen(A) - before_a, seen(B) - before_b
            fb = r.headers.get("x-fallback-from")
            ok = r.status_code == 200 and da == 3 and db == 1 and fb == "flaky-a"
            ok_all &= check(ok, f"200，mock-a {da} 次（3 次重试耗尽）→ mock-b {db} 次，"
                                f"x-fallback-from={fb}")
            cfg(A, {})
    finally:
        gw.terminate()
        for m in mocks:
            m.terminate()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 07 · 超时/重试/回退验收卡

- 装置：mock-a（故障靶子 :18093）+ mock-b（恒健康 :18094），max_attempts=3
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
    sys.exit(main())
