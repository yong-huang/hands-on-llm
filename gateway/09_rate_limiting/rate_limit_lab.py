#!/usr/bin/env python
"""gateway 09 验收：RPM / TPM / key 隔离 / 配额边界 + 结果卡。

装置：注册表网关 + --rate-limit，keys 由 KeyStore 直接造（admin 不限流）。
断言：
  ① key(10 RPM)：前 10 个 200、第 11 个 429 + Retry-After>0，等 7s 回填后 200
  ② key(TPM 1000)：单个预估 ~1333 token 的 prompt 直接 429，mock 计数停增
  ③ 不同 key 配额互不影响（A 打满，B 照常 200）
  ④ 边界：恰好 10 个请求全部 200，换 10 把新 key 各跑一遍行为不漂移

用法::

    rate_limit_lab.py --out ../../results/gateway_09_ratelimit_card.md
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, GW_ROOT)
from minigw.auth import KeyStore  # noqa: E402

REGISTRY = f"{GW_ROOT}/05_mock_and_baseline/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
GW = "http://127.0.0.1:8000"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if os.path.exists(KEYS_DB):
        os.remove(KEYS_DB)
    store = KeyStore(KEYS_DB)
    key_admin = store.create("admin", ["*"])
    key_rpm = store.create("rpm10", ["mock-model"], rpm=10)
    key_tpm = store.create("tpm1000", ["mock-model"], tpm=1000)
    key_bound = [store.create(f"bound-{i}", ["mock-model"], rpm=10) for i in range(10)]
    key_b = store.create("key-b", ["mock-model"], rpm=10)

    mocks = [subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(p)],
        stdout=open(f"/tmp/minigw_09_mock{p}.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"}) for p in (18090,)]
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB, "--rate-limit",
         "--max-attempts", "1"],
        stdout=open("/tmp/minigw_09.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    def seen() -> int:
        return httpx.get("http://127.0.0.1:18090/stats", timeout=10).json()["seen"]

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

        def chat(key: str, content: str = "hi") -> httpx.Response:
            return c.post(f"{GW}/v1/chat/completions",
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": "mock-model", "max_tokens": 4,
                                "messages": [{"role": "user", "content": content}]})

        def err_code(r: httpx.Response) -> str:
            try:
                return r.json()["error"]["code"]
            except Exception:  # noqa: BLE001
                return f"<{r.status_code} non-json>"

        # ---- ① RPM 10：第 11 个 429 + Retry-After，回填后恢复 -----------------
        print("[验收 ①] 10 RPM：前 10 个 200、第 11 个 429，回填后恢复")
        codes = [chat(key_rpm).status_code for _ in range(10)]
        r11 = chat(key_rpm)
        retry_after = r11.headers.get("retry-after", "")
        ok = (all(code == 200 for code in codes) and r11.status_code == 429
              and err_code(r11) == "rate_limit_exceeded"
              and retry_after.replace(".", "").isdigit() and float(retry_after) > 0)
        ok_all &= check(ok, f"前 10 个 {'全 200' if all(c == 200 for c in codes) else codes}；"
                            f"第 11 个 → {r11.status_code} {err_code(r11)} "
                            f"Retry-After={retry_after}s")
        time.sleep(7)  # 10 RPM 桶回填速率 1/6s，7s ≥ 1 枚
        ok_all &= check(chat(key_rpm).status_code == 200, "等 7s 回填 → 200（桶恢复）")

        # ---- ② TPM 1000：预估超限直接拒，上游零调用 ---------------------------
        print("[验收 ②] TPM 1000：~1333 token 预估的 prompt 直接 429")
        big = "限" * 4000  # 预估 len/3 ≈ 1333 token
        before = seen()
        r = chat(key_tpm, big)
        ok = r.status_code == 429 and seen() == before
        ok_all &= check(ok, f"429 {err_code(r)}，mock 计数停增（上游零调用）")

        # ---- ③ key 隔离 --------------------------------------------------------
        print("[验收 ③] 不同 key 配额互不影响")
        for _ in range(10):
            chat(key_b)
        ok = chat(key_b).status_code == 429 and chat(key_admin).status_code == 200
        ok_all &= check(ok, "key-b 打满 → 429；admin（不限流）同刻 200")

        # ---- ④ 边界：恰好配额全过，10 把 key 不漂移 ----------------------------
        print("[验收 ④] 恰好 10 请求全过，10 把独立 key 行为一致")
        ok = True
        for key in key_bound:
            codes = [chat(key).status_code for _ in range(10)]
            ok &= all(code == 200 for code in codes)
        ok_all &= check(ok, "10 把 key × 恰好 10 请求 → 全 200（off-by-one 零漂移）")
        c.close()
    finally:
        gw.terminate()
        for m in mocks:
            m.terminate()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 09 · 限流验收卡（RPM/TPM 双维令牌桶 · per key）

- 装置：注册表网关 + --rate-limit；配额在 keys.db（CLI --rpm/--tpm 可设）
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
