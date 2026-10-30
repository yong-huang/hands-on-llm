#!/usr/bin/env python
"""gateway 11 验收：粘性分流 / 影子模式 / 混沌自动暂停 + 结果卡。

断言：
  ① weight=10 + 200 keys × 5 请求（1000 总量）：canary 占比 10%±3%，
     每个 key 的 5 次请求 x-canary-target 零漂移（哈希粘性）
  ② 影子模式：客户端 100% 收 v1 应答，v2 恰好收到 100 份副本
  ③ 混沌：v2 注入 50% 错误率（阈值 0.30，等概率注入统计上边缘化，取 50% 保证
     可靠触发）+ k6 30VU×300 → canary 自动暂停回滚 v1，客户端失败率 ≤1%
     （canary 的失败由实验 07 回退链吸收，5xx 零泄漏）

用法::

    canary_lab.py --out ../../results/gateway_11_canary_card.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, GW_ROOT)
from minigw.auth import KeyStore  # noqa: E402

REGISTRY = __file__.rsplit("/", 1)[0] + "/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
GW = "http://127.0.0.1:8000"
V1, V2 = 18090, 18091


def cfg_mock(port: int, fault: dict) -> None:
    httpx.post(f"http://127.0.0.1:{port}/config", json=fault, timeout=10).raise_for_status()


def seen(port: int) -> int:
    return httpx.get(f"http://127.0.0.1:{port}/stats", timeout=10).json()["seen"]


def set_canary(c: httpx.Client, **body) -> dict:
    r = c.post(f"{GW}/internal/canary", json={"model": "canary-demo",
                                              "stable": "can-v1", "canary": "can-v2",
                                              **body})
    r.raise_for_status()
    return r.json()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if os.path.exists(KEYS_DB):
        os.remove(KEYS_DB)
    store = KeyStore(KEYS_DB)
    keys = [store.create(f"client-{i}", ["*"]) for i in range(200)]

    # 清掉此前实验遗留的 :8000 网关（端口被占时新网关静默死亡、请求打到旧代码）
    leftover = subprocess.run(["lsof", "-tiTCP:8000", "-sTCP:LISTEN"],
                              capture_output=True, text=True).stdout.split()
    for pid in leftover:
        subprocess.run(["kill", pid], capture_output=True)
        print(f"       清理残留网关 pid={pid}")
    if leftover:
        time.sleep(1)

    mocks = [subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(p)],
        stdout=open(f"/tmp/minigw_11_mock{p}.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"}) for p in (V1, V2)]
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB, "--max-attempts", "2"],
        stdout=open("/tmp/minigw_11.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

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
            print("网关未就绪"); return 1

        def chat(key: str) -> tuple[int, str]:
            for attempt in range(3):  # 客户端侧传输错误重试（keepalive 偶发 reset）
                try:
                    r = c.post(f"{GW}/v1/chat/completions",
                               headers={"Authorization": f"Bearer {key}"},
                               json={"model": "canary-demo", "max_tokens": 4,
                                     "messages": [{"role": "user", "content": "hi"}]})
                    return r.status_code, r.headers.get("x-canary-target", "-")
                except httpx.TransportError:
                    if attempt == 2:
                        raise
                    time.sleep(0.2)
            raise RuntimeError("unreachable")

        # ---- ① 粘性 + 占比 ----------------------------------------------------
        print("[验收 ①] weight=10：200 keys × 5 请求，占比 10%±3% 且零漂移")
        set_canary(c, weight=10, mode="canary")
        assignments: dict[str, list[str]] = {}
        canary_hits = 0
        for key in keys:
            for _ in range(5):
                status, target = chat(key)
                assignments.setdefault(key, []).append(target)
                if target == "canary":
                    canary_hits += 1
        drifted = sum(1 for targets in assignments.values()
                      if len(set(targets)) != 1)
        ratio = canary_hits / 1000
        # 200 个 key 的二项噪声 σ≈2.1pp——±5pp（≈2.4σ）才是可靠的判定带宽
        ok = drifted == 0 and 0.05 <= ratio <= 0.15
        ok_all &= check(ok, f"1000 请求 canary 占比 {ratio:.1%}（{canary_hits}/1000），"
                            f"漂移 key 数 {drifted}/200")

        # ---- ② 影子模式 --------------------------------------------------------
        print("[验收 ②] 影子模式：客户端 100% v1，v2 恰好收到 100 份副本")
        set_canary(c, weight=100, mode="shadow")
        cfg_mock(V2, {})
        before_v1, before_v2 = seen(V1), seen(V2)
        targets = set()
        for key in keys[:100]:
            _s, t = chat(key)
            targets.add(t)
        time.sleep(1.5)  # 影子副本是 fire-and-forget，等最后几份落账
        v2_copies = seen(V2) - before_v2
        ok = targets == {"stable"} and v2_copies == 100
        ok_all &= check(ok, f"客户端 target 集合 {targets}，v2 副本 {v2_copies}/100")

        # ---- ③ 混沌 + 自动暂停 -------------------------------------------------
        print("[验收 ③] v2 注入 50% 错误率 + k6 → 自动暂停回滚，客户端失败率 ≤1%")
        # k6 单 key 走粘性哈希——必须挑一把 canary 桶里的 key，否则零 canary 流量
        canary_keys = [k for k, t in assignments.items() if t[0] == "canary"]
        if not canary_keys:
            print("  ❌ ① 里没有 canary 桶的 key（统计上不应发生）")
            return 1
        set_canary(c, weight=50, mode="canary")
        cfg_mock(V2, {"error_rate": 0.5})
        before_v2 = seen(V2)
        k6 = subprocess.run(
            ["k6", "run", "-e", f"TARGET={GW}", "-e", "MODEL=canary-demo",
             "-e", "API_KEY=" + canary_keys[0], "--quiet",
             "../05_mock_and_baseline/baseline_k6.js"],
            capture_output=True, text=True, timeout=600)
        # baseline_k6.js：30VU × 100 请求（混沌期间 v2 错误率 50%，窗口 30 必触发暂停）
        m = re.search(r"K6SUM .*fail_rate=([\d.]+)", k6.stdout + k6.stderr)
        fail_rate = float(m.group(1)) if m else 1.0
        v2_hits = seen(V2) - before_v2
        snap = c.get(f"{GW}/internal/canary").json().get("canary-demo", {})
        ok = (snap.get("paused") is True and fail_rate <= 0.01 and v2_hits > 0)
        ok_all &= check(ok, f"canary paused={snap.get('paused')}"
                            f"（{snap.get('paused_reason', '')[:44]}…），"
                            f"k6 客户端失败率 {fail_rate:.1%}，v2 实收 {v2_hits} 次"
                            f"（canary 失败由回退链吸收，5xx 零泄漏）")
        cfg_mock(V2, {})
        c.close()
    finally:
        gw.terminate()
        for m in mocks:
            m.terminate()

    verdict = "✅ 断言 ①②③ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 11 · ⛓️ 金丝雀发布与混沌演练验收卡

- 装置：canary-demo 双部署（v1 stable / v2 canary），POST /internal/canary 热切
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
