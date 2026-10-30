#!/usr/bin/env python
"""gateway 05 验收：七故障矩阵 / 注册表收编 / 基线卡（附加延迟 + TTFT）。

断言：
  ① 七种故障模式逐一开启，对 mock 直连断言可观测行为
  ② mock 注册进与三真实供应商同一 registry，key→注册表→mock 全链路 200
  ③ 基线卡：k6 30VU×100×3 轮（取中位）直连 vs 经网关的 p50/p99/吞吐
     + 流式首字节（TTFT）各 30 次对比——mock 近零耗时，差值即干净的网关开销

用法::

    baseline_lab.py --out ../../results/gateway_05_baseline_card.md
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, GW_ROOT)
from minigw.auth import KeyStore  # noqa: E402
from minigw.sse import SSEDecoder  # noqa: E402

MOCK = "http://127.0.0.1:18090"
GW = "http://127.0.0.1:8000"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "configs", "models.yaml")


def wait_health(client: httpx.Client, url: str, tries: int = 30) -> bool:
    for _ in range(tries):
        try:
            if client.get(f"{url}/health").status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1)
    return False


def fault(client: httpx.Client, **cfg) -> None:
    r = client.post(f"{MOCK}/config", json=cfg)
    assert r.status_code == 200, r.text


def stream_probe(client: httpx.Client, url: str, model: str, key: str | None):
    """流式首字节 + 事件数 + 完整性；返回 (ttft_ms, content_events, done)。"""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    t0 = time.perf_counter()
    ttft = None
    events, done = 0, False
    with client.stream("POST", f"{url}/v1/chat/completions", headers=headers,
                       json={"model": model, "stream": True, "max_tokens": 8,
                             "messages": [{"role": "user", "content": "hi"}]}) as r:
        if r.status_code != 200:
            return None, 0, False
        dec = SSEDecoder()
        for chunk in r.iter_bytes():
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            for ev in dec.feed(chunk):
                if ev["data"] == "[DONE]":
                    done = True
                    break
                data = json.loads(ev["data"])
                if data["choices"][0].get("delta", {}).get("content"):
                    events += 1
    return ttft, events, done


def k6_median(path: str, target: str, model: str, key: str) -> dict:
    runs = []
    for i in range(3):
        r = subprocess.run(
            ["k6", "run", "-e", f"TARGET={target}", "-e", f"MODEL={model}",
             "-e", f"API_KEY={key}", "--quiet", "baseline_k6.js"],
            capture_output=True, text=True, timeout=300)
        m = __import__("re").search(
            r"K6SUM p50_ms=([\d.]+) p90_ms=([\d.]+) p99_ms=([\d.]+) "
            r"rate_rps=([\d.]+) fail_rate=([\d.]+)", r.stdout + r.stderr)
        assert m, f"k6 round {i} parse failed: {(r.stdout + r.stderr)[-300:]}"
        runs.append(dict(p50=float(m.group(1)), p90=float(m.group(2)),
                         p99=float(m.group(3)), rate=float(m.group(4)),
                         fail=float(m.group(5))))
    return {k: statistics.median(run[k] for run in runs) for k in runs[0]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", "18090"],
        stdout=open("/tmp/minigw_05_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    if os.path.exists(KEYS_DB):
        os.remove(KEYS_DB)
    store = KeyStore(KEYS_DB)
    key_admin = store.create("admin", ["*"])

    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB],
        stdout=open("/tmp/minigw_05.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    ok_all = True
    try:
        c = httpx.Client(timeout=60.0, trust_env=False)
        if not wait_health(c, MOCK) or not wait_health(c, GW):
            print("mock 或网关未就绪")
            return 1

        # ---- ① 七种故障矩阵（直连 mock 断言）---------------------------------
        print("[验收 ①] 七种故障模式逐一断言（直连 mock）")
        fault(c)  # 全关
        t0 = time.perf_counter()
        r = c.post(f"{MOCK}/v1/chat/completions",
                   json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]})
        ok = r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "mock ok"
        ok_all &= check(ok, f"基线（全关）→ 200 mock ok（{int((time.perf_counter()-t0)*1000)}ms）")

        fault(c, latency_ms=400)
        t0 = time.perf_counter()
        c.post(f"{MOCK}/v1/chat/completions",
               json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]})
        elapsed = time.perf_counter() - t0
        ok_all &= check(elapsed >= 0.4, f"latency_ms=400 → 实测 {int(elapsed*1000)}ms ≥ 400")

        fault(c, error_rate=1.0)
        r = c.post(f"{MOCK}/v1/chat/completions",
                   json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]})
        ok_all &= check(r.status_code == 500, f"error_rate=1.0 → {r.status_code}")

        fault(c, status_code=418)
        r = c.post(f"{MOCK}/v1/chat/completions",
                   json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]})
        ok_all &= check(r.status_code == 418, f"status_code=418 → {r.status_code}")

        fault(c, rate_limit_after=2)
        codes = [c.post(f"{MOCK}/v1/chat/completions",
                        json={"model": "mock-model",
                              "messages": [{"role": "user", "content": "hi"}]}).status_code
                 for _ in range(4)]
        r = c.post(f"{MOCK}/v1/chat/completions",
                   json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]})
        ok = codes[0] == 200 and codes[1] == 200 \
            and all(code == 429 for code in codes[2:]) and r.status_code == 429 \
            and "retry-after" in {k.lower() for k in r.headers}
        ok_all &= check(ok, f"rate_limit_after=2 → 前两个 200、其后 429 + Retry-After（{codes}）")

        fault(c, trunc_stream=True)
        ttft, events, done = stream_probe(c, MOCK, "mock-model", None)
        ok = done is False and events == 2
        ok_all &= check(ok, f"trunc_stream → 第 3 块起断流：{events}/5 块且无 [DONE]")

        fault(c, slow_stream_interval_ms=300)
        t0 = time.perf_counter()
        ttft, events, done = stream_probe(c, MOCK, "mock-model", None)
        elapsed = time.perf_counter() - t0
        ok = done and events == 5 and elapsed >= 1.2
        ok_all &= check(ok, f"slow_stream=300ms → 5 块完整 [DONE]，总时长 {int(elapsed*1000)}ms ≥ 1200")

        fault(c, malformed_sse=True)
        ttft, events, done = stream_probe(c, MOCK, "mock-model", None)
        ok = done and events == 0
        ok_all &= check(ok, f"malformed_sse → 传输有字节但解析出 0 个 content 事件（[DONE] 仍到）")
        fault(c)  # 收尾全关

        # ---- ② 注册表收编：key → 注册表 → mock -------------------------------
        print("[验收 ②] mock 与三真实供应商同一 registry，全链路 200")
        r = c.get(f"{GW}/v1/models", headers={"Authorization": f"Bearer {key_admin}"})
        ids = [m["id"] for m in r.json().get("data", [])]
        ok = r.status_code == 200 and "mock-model" in ids and "qwen-4b" in ids
        ok_all &= check(ok, f"/v1/models 同表可见 mock-model + qwen-4b（{len(ids)} 个名字）")
        r = c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {key_admin}"},
                   json={"model": "mock-model", "max_tokens": 8,
                         "messages": [{"role": "user", "content": "hi"}]})
        ok = r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "mock ok"
        ok_all &= check(ok, "key→注册表→mock 全链路 200 mock ok")

        # ---- ③ 基线：k6 ×3 轮中位 + TTFT -------------------------------------
        print("[验收 ③] 基线卡：k6 30VU×100×3 轮（中位）+ 流式 TTFT")
        fault(c)
        direct = k6_median("k6", MOCK, "mock-model", "")
        via = k6_median("k6", GW, "mock-model", key_admin)
        ttft_direct = statistics.median(
            t for t in (stream_probe(c, MOCK, "mock-model", None)[0] for _ in range(30))
            if t is not None)
        ttft_via = statistics.median(
            t for t in (stream_probe(c, GW, "mock-model", key_admin)[0] for _ in range(30))
            if t is not None)
        delta_p50 = round(via["p50"] - direct["p50"], 2)
        delta_ttft = round(ttft_via - ttft_direct, 2)
        ok_all &= check(direct["fail"] == 0 and via["fail"] == 0,
                        f"两侧失败率 0（direct {direct['fail']} / via {via['fail']}）")
        # 基线是「活的」：随叠加模块数量变化（薄代理 ~4ms，全模块 38-55ms）。
        # 断言只验证「开销存在且有界」——精确值看结果卡，不做硬阈值。
        ok_all &= check(0 < delta_p50 < 100,
                        f"附加延迟 p50 = {delta_p50}ms（直连 {direct['p50']} → 经网关 {via['p50']}）")
        ok_all &= check(0 < delta_ttft < 30,
                        f"流式 TTFT 差 = {delta_ttft}ms（直连 {ttft_direct:.1f} → 经网关 {ttft_via:.1f}）")

        if args.out:
            card = f"""# gateway 05 · ⛓️ 网关基线卡（故障注入 mock · 全系列对照组）

- 网关：{GW}（--registry + --keys-db）· mock：{MOCK}（七种故障开关）
- 方法：k6 30VU × 100 请求 × 3 轮取中位（mock 近零耗时，p50 差即干净的网关开销）；
  流式 TTFT 各 30 次取中位
- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}

## 验收 ①：七种故障矩阵

{chr(10).join('- ' + c for c in checks[:9])}

## 验收 ②：注册表收编（同表 + 全链路）

{chr(10).join('- ' + c for c in checks[9:11])}

## 基线（验收 ③）

| 指标 | 直连 mock | 经网关 | 差值（网关开销） |
|:---|---:|---:|---:|
| p50 (ms) | {direct['p50']} | {via['p50']} | **{delta_p50}** |
| p99 (ms) | {direct['p99']} | {via['p99']} | {round(via['p99'] - direct['p99'], 2)} |
| 吞吐 (req/s) | {direct['rate']} | {via['rate']} | {round(via['rate'] - direct['rate'], 1)} |
| 流式 TTFT p50 (ms) | {ttft_direct:.1f} | {ttft_via:.1f} | **{delta_ttft}** |

- 本卡是实验 07（重试）/08（熔断）/11（混沌）/27（性能工程）的对照组：故障注入
  场景以本卡的七种模式为 vocabulary，性能优化以 p50 {delta_p50}ms / TTFT {delta_ttft}ms 为基线。

## 结论

{'✅ 断言 ①②③ 全部通过' if ok_all else '❌ 存在失败断言'}
"""
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(card)
            print(f"结果卡: {args.out}")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()
        try:
            gw.wait(timeout=10)
            mock.wait(timeout=10)
        except subprocess.TimeoutExpired:
            gw.kill()
            mock.kill()

    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
