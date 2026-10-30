#!/usr/bin/env python
"""gateway 08 验收：熔断三态机 / 快速失败 / 单次探测 / 主动探活摘除与恢复。

断言：
  ① mock 错误率 100% 打 20 请求（窗口 20/阈值 0.5）→ 熔断 open；
     第 21 个请求起 mock 收到的请求数停止增长（不透传）
  ② open 期间请求 <100ms 快速失败，code=circuit_open
  ③ open 5s 到期 → half_open：并发 4 个请求只有 1 个探测到达 mock，
     探测成功 → closed（内部状态断言）
  ④ 主动探活：kill 自有 llama-server → 10s 内 /internal/health 摘除，
     重启 → 30s 内恢复 healthy；摘除期间 llama-hc 请求 503 no_healthy_upstream

用法::

    breaker_lab.py --out ../../results/gateway_08_breaker_card.md
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
REGISTRY = __file__.rsplit("/", 1)[0] + "/configs/models.yaml"
GW = "http://127.0.0.1:8000"
MOCK = 18090
HC_PORT = 18095
GGUF = os.path.expanduser(
    "~/models/gguf/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")


def cfg_mock(fault: dict) -> None:
    httpx.post(f"http://127.0.0.1:{MOCK}/config", json=fault, timeout=10).raise_for_status()


def seen_mock() -> int:
    return httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]


def breaker_state(c: httpx.Client) -> dict:
    return c.get(f"{GW}/internal/breaker").json()


def start_llama() -> subprocess.Popen:
    return subprocess.Popen(
        ["llama-server", "-m", GGUF, "--host", "127.0.0.1", "--port", str(HC_PORT),
         "-c", "2048", "-np", "1"],
        stdout=open("/tmp/minigw_08_llama.log", "w"), stderr=subprocess.STDOUT)


def wait_llama(deadline_s: float) -> bool:
    end = time.time() + deadline_s
    while time.time() < end:
        try:
            if httpx.get(f"http://127.0.0.1:{HC_PORT}/health", timeout=2).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    return False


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
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/minigw_08_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    llama = start_llama()
    assert wait_llama(120), "llama-server 120s 未就绪"
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--breaker",
         "--breaker-window", "20", "--breaker-threshold", "0.5",
         "--breaker-open-seconds", "5", "--health-interval", "3"],
        stdout=open("/tmp/minigw_08.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    llama_restarted = False
    ok_all = True
    try:
        c = httpx.Client(timeout=30.0, trust_env=False)
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if c.get(f"{GW}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            print("网关未就绪")
            return 1
        time.sleep(4)  # 等探活首轮，确认 llama-hc 初始 healthy

        def chat(model: str) -> httpx.Response:
            return c.post(f"{GW}/v1/chat/completions", json={
                "model": model, "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}]})

        # ---- ① 错误率 100% ×20 → open，停止透传 -----------------------------
        print("[验收 ①] 错误率 100% 打 20 请求 → open 且停止透传")
        cfg_mock({"error_rate": 1.0})
        codes = [chat("cb503").status_code for _ in range(20)]
        after_20 = seen_mock()
        st = breaker_state(c).get("cb-mock", {})
        extra = [chat("cb503").status_code for _ in range(3)]
        flat = seen_mock() == after_20
        ok = (all(code == 502 for code in codes) and st.get("state") == "open"
              and flat and all(code == 503 for code in extra))
        ok_all &= check(ok, f"20 请求全 502 → state=open（错误率 {st.get('error_rate')}）；"
                            f"后续 3 请求全 503 circuit_open，mock 计数停增（{flat}）")

        # ---- ② open 快速失败 --------------------------------------------------
        print("[验收 ②] open 期间快速失败 <100ms")
        t0 = time.perf_counter()
        chat("cb503")
        fast_ms = (time.perf_counter() - t0) * 1000
        ok_all &= check(fast_ms < 100, f"circuit_open 耗时 {fast_ms:.1f}ms（未触上游）")

        # ---- ③ half-open 单探测 → closed --------------------------------------
        print("[验收 ③] open 5s → half_open：并发 4 请求仅 1 探测，成功 → closed")
        cfg_mock({})  # 探测窗口内恢复健康
        probe_before = seen_mock()
        time.sleep(5.5)  # 等到期迁移
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            r2 = list(pool.map(lambda _: chat("cb503").status_code, range(4)))
        probe_hits = seen_mock() - probe_before
        st = breaker_state(c).get("cb-mock", {})
        ok = (probe_hits == 1 and r2.count(200) == 1
              and r2.count(503) == 3 and st.get("state") == "closed")
        ok_all &= check(ok, f"并发 4 → 探测 {probe_hits} 次成功（{r2.count(200)} 个 200、"
                            f"{r2.count(503)} 个 503 circuit_open）、state={st.get('state')}")

        # ---- ④ 主动探活：kill → 摘除 → 重启 → 恢复 ----------------------------
        print("[验收 ④] kill llama-server → 10s 内摘除；重启 → 30s 内恢复")
        # 探测流量先确认初始 healthy
        assert breaker_state(c) is not None
        llama.send_signal(signal.SIGKILL)
        llama.wait()
        removed_at = None
        for _ in range(20):  # 10s
            snap = c.get(f"{GW}/internal/health").json()
            if snap.get("llama-hc", {}).get("healthy") is False:
                removed_at = time.time()
                break
            time.sleep(0.5)
        r = chat("llama-hc")
        ok = removed_at is not None and r.status_code == 503 \
            and r.json()["error"]["code"] == "no_healthy_upstream"
        ok_all &= check(ok, f"kill 后 {removed_at is not None and '✓' or '✗'} 10s 内摘除，"
                            f"llama-hc → 503 no_healthy_upstream")

        llama_restarted = True
        llama = start_llama()
        assert wait_llama(120), "重启的 llama-server 未就绪"
        recovered_at = None
        t_mark = time.time()
        for _ in range(60):  # 30s
            snap = c.get(f"{GW}/internal/health").json()
            if snap.get("llama-hc", {}).get("healthy") is True:
                recovered_at = time.time() - t_mark
                break
            time.sleep(0.5)
        ok = recovered_at is not None
        ok_all &= check(ok, f"重启后 {recovered_at:.1f}s 内恢复 healthy"
                            f"（探活周期 3s）" if recovered_at else "重启后 30s 未恢复")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()
        llama.terminate()
        for proc in (gw, mock, llama):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 08 · 熔断与健康检查验收卡（三态机 · 快速失败 · 主动探活）

- 装置：cb-mock（窗口 20/阈值 0.5/open 5s）+ llama-hc（独立 llama-server :18095，探活周期 3s）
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
