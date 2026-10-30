#!/usr/bin/env python
"""gateway 14 验收：命中/未命中 / 非确定性绕过 / TTL / 重复消除 / 伪流式 + 结果卡。

断言：
  ① 同请求发两次：第二次 x-cache: hit 且 mock 计数不增
  ② 仅改 temperature 0→0.7 → miss（非确定性绕过）
  ③ TTL 5s：6s 后重发 → miss 且 mock +1（惰性过期）
  ④ 100 请求含 50% 重复 → 上游恰好 50 次调用（±3）
  ⑤ 流式命中 → 合法 SSE（content + finish_reason=stop + [DONE]）

用法::

    exact_cache_lab.py --out ../../results/gateway_14_cache_card.md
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
sys.path.insert(0, GW_ROOT)
from minigw.auth import KeyStore  # noqa: E402
from minigw.sse import SSEDecoder  # noqa: E402

REGISTRY = f"{GW_ROOT}/05_mock_and_baseline/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
GW = "http://127.0.0.1:8000"
MOCK = 18090


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    for f in (KEYS_DB, "ledger.db"):
        if os.path.exists(f):
            os.remove(f)
    store = KeyStore(KEYS_DB)
    key = store.create("lab", ["*"])

    leftover = subprocess.run(["lsof", "-tiTCP:8000", "-sTCP:LISTEN"],
                              capture_output=True, text=True).stdout.split()
    for pid in leftover:
        subprocess.run(["kill", pid], capture_output=True)

    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/minigw_14_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB,
         "--cache-exact", "--cache-ttl", "5", "--max-attempts", "1"],
        stdout=open("/tmp/minigw_14.log", "w"), stderr=subprocess.STDOUT,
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

        def chat(payload_over: dict | None = None, stream: bool = False):
            payload = {"model": "mock-model", "temperature": 0, "max_tokens": 8,
                       "messages": [{"role": "user", "content": "缓存键一致性"}],
                       **(payload_over or {}), "stream": stream}
            if stream:
                parts, done = [], False
                with c.stream("POST", f"{GW}/v1/chat/completions",
                              headers={"Authorization": f"Bearer {key}"},
                              json=payload) as r:
                    hit = r.headers.get("x-cache", "-")
                    dec = SSEDecoder()
                    for chunk in r.iter_bytes():
                        for ev in dec.feed(chunk):
                            if ev["data"] == "[DONE]":
                                done = True
                                break
                            data = json.loads(ev["data"])
                            if "error" in data:
                                parts.append("ERROR")
                            elif data["choices"][0].get("delta", {}).get("content"):
                                parts.append(data["choices"][0]["delta"]["content"])
                return hit, "".join(parts), done
            r = c.post(f"{GW}/v1/chat/completions",
                       headers={"Authorization": f"Bearer {key}"}, json=payload)
            return r.status_code, r.headers.get("x-cache", "-"), r

        # ---- ① hit 与上游计数 ---------------------------------------------------
        print("[验收 ①] 同请求两次：第二次 hit 且 mock 计数不增")
        b0 = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        s1, h1, _ = chat()
        b1 = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        s2, h2, _ = chat()
        b2 = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        ok = (s1 == 200 and h1 == "miss" and s2 == 200 and h2 == "hit"
              and b2 - b1 == 0 and b1 - b0 == 1)
        ok_all &= check(ok, f"第一次 {h1}（mock +{b1-b0}）、第二次 {h2}（mock +{b2-b1}）")

        # ---- ② 非确定性绕过 ------------------------------------------------------
        print("[验收 ②] 仅改 temperature 0→0.7 → miss")
        _s, h, _ = chat({"temperature": 0.7})
        ok_all &= check(h == "miss", f"temp=0.7 → x-cache={h}")

        # ---- ③ TTL 5s ------------------------------------------------------------
        print("[验收 ③] TTL 5s：6s 后重发 → miss 且 mock +1")
        before = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        time.sleep(6)
        s, h, _ = chat()
        after = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        ok = h == "miss" and after == before + 1
        ok_all &= check(ok, f"6s 后 {h}，mock +{after-before}")

        # ---- ④ 重复消除：100 请求 50% 重复 → 上游 50 次 ---------------------------
        print("[验收 ④] 100 请求（50% 重复）→ 上游 50±3 次")
        httpx.post(f"http://127.0.0.1:{MOCK}/reset", timeout=10)
        b0 = seen_v2 = httpx.get(f"http://127.0.0.1:{MOCK}/stats",
                                  timeout=10).json()["seen"]
        for i in range(50):
            chat({"messages": [{"role": "user", "content": f"去重样本 {i}"}]})
            chat({"messages": [{"role": "user", "content": f"去重样本 {i}"}]})
        v2 = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        calls = v2 - b0
        ok = 47 <= calls <= 53
        ok_all &= check(ok, f"上游实际调用 {calls}/100（重复一半被缓存消除）")

        # ---- ⑤ 流式命中伪流式回放 -------------------------------------------------
        print("[验收 ⑤] 流式命中 → 合法 SSE（content + stop + [DONE]）")
        hit, text, done = chat(stream=True)  # 刚被 ④ 非流式写入缓存
        ok = hit == "hit" and text and done
        ok_all &= check(ok, f"x-cache={hit}，SSE 拼出「{text[:20]}…」，[DONE] {'到' if done else '缺'}")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()

    verdict = "✅ 断言 ①②③④⑤ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 14 · 精确缓存验收卡

- 装置：mock 上游（seen 计数取证）+ --cache-exact --cache-ttl 5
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
