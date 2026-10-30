#!/usr/bin/env python
"""gateway 04 验收：虚拟 key 的认证/授权/轮换/落库安全 + 结果卡。

断言：
  ① 无 key → 401 missing；乱 key → 401 invalid；合法 key + 白名单内模型 → 200；
     白名单外模型 → 403 model_forbidden；过期 key → 401 key_expired
  ② rotate 后旧 key 连发 5 次全部 401（立即失效），新 key 200
  ③ keys.db 全量 dump 中 grep 不到任何明文 key（哈希落库断言）
  ④ 附加：["*"] 白名单 key 可调任意模型；禁用 key → 401 key_disabled

用法::

    auth_lab.py --out ../../results/gateway_04_keys_card.md
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
REGISTRY = f"{GW_ROOT}/03_model_registry/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
GW_PORT = 8000


def cli(*args: str) -> str:
    r = subprocess.run(
        [sys.executable, "-m", "minigw.cli", "--db", KEYS_DB, *args],
        capture_output=True, text=True, timeout=30,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"},
    )
    if r.returncode != 0:
        raise RuntimeError(f"cli {args} failed: {r.stderr}")
    return r.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if os.path.exists(KEYS_DB):
        os.remove(KEYS_DB)

    # CLI 造三把 key（明文只在 stdout 出现一次）
    key_admin = cli("create", "--name", "admin", "--models", "*")
    key_mini = cli("create", "--name", "mini-only", "--models", "qwen-mini", "--days", "30")
    key_exp = cli("create", "--name", "expired", "--models", "*", "--days", "-1")
    plaintexts = [key_admin, key_mini, key_exp]

    env = {"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"}
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", str(GW_PORT),
         "--registry", REGISTRY, "--keys-db", KEYS_DB],
        stdout=open("/tmp/minigw_04.log", "w"), stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{GW_PORT}"
    try:
        import httpx
        c = httpx.Client(timeout=120.0, trust_env=False)
        for _ in range(30):
            try:
                if c.get(f"{base}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            print("网关未就绪"); return 1

        checks: list[str] = []

        def check(ok: bool, label: str) -> bool:
            checks.append(("✅ " if ok else "❌ ") + label)
            print(f"  {'✅' if ok else '❌'} {label}")
            return ok

        def chat(model: str, key: str | None) -> httpx.Response:
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            return c.post(f"{base}/v1/chat/completions", headers=headers, json={
                "model": model, "temperature": 0, "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}]})

        def err_code(r: httpx.Response) -> str:
            try:
                return r.json()["error"]["code"]
            except Exception:  # noqa: BLE001
                return f"<unparseable {r.status_code}>"

        ok_all = True

        # ---- ① 认证与授权矩阵 ------------------------------------------------
        print("[验收 ①] 认证 / 授权矩阵")
        r = chat("qwen-mini", None)
        ok_all &= check(r.status_code == 401 and err_code(r) == "missing",
                        f"无 key → {r.status_code} {err_code(r)}")
        r = chat("qwen-mini", "gw-not-a-real-key")
        ok_all &= check(r.status_code == 401 and err_code(r) == "invalid",
                        f"乱 key → {r.status_code} {err_code(r)}")
        r = chat("qwen-mini", key_mini)
        ok_all &= check(r.status_code == 200, "合法 key + 白名单内模型 → 200")
        r = chat("qwen-4b", key_mini)
        ok_all &= check(r.status_code == 403 and err_code(r) == "model_forbidden",
                        f"白名单外模型 → {r.status_code} {err_code(r)}")
        r = chat("qwen-mini", key_exp)
        ok_all &= check(r.status_code == 401 and err_code(r) == "key_expired",
                        f"过期 key → {r.status_code} {err_code(r)}")

        # ---- ② 轮换：旧 key 立即失效 ------------------------------------------
        print("[验收 ②] 轮换后旧 key 5 连发全 401")
        key_new = cli("rotate", "--key", key_mini)
        plaintexts.append(key_new)
        codes = [chat("qwen-mini", key_mini).status_code for _ in range(5)]
        ok = all(code == 401 for code in codes)
        ok_all &= check(ok, f"旧 key 5 连发 → {codes}")
        r = chat("qwen-mini", key_new)
        ok_all &= check(r.status_code == 200, "新 key → 200（白名单继承）")

        # ---- ③ 哈希落库：dump 无明文 ------------------------------------------
        print("[验收 ③] keys.db 全量 dump 无明文")
        conn = sqlite3.connect(KEYS_DB)
        dump = "\n".join(conn.iterdump())
        conn.close()
        leaked = [p for p in plaintexts if p in dump]
        ok_all &= check(not leaked, f"5 把明文 key 均不在 dump 中（泄漏 {len(leaked)}）")

        # ---- ④ 附加：* 白名单与禁用 -------------------------------------------
        print("[验收 ④] * 白名单任意模型 + 禁用立即生效")
        r1 = chat("qwen-mini", key_admin)
        r2 = chat("qwen-4b", key_admin)
        ok_all &= check(r1.status_code == 200 and r2.status_code == 200,
                        f"* 白名单两模型 → {r1.status_code}/{r2.status_code}")
        cli("disable", "--key", key_admin)
        r = chat("qwen-mini", key_admin)
        ok_all &= check(r.status_code == 401 and err_code(r) == "key_disabled",
                        f"禁用后 → {r.status_code} {err_code(r)}")
    finally:
        c.close()
        gw.terminate()
        gw.wait(timeout=10)

    verdict = "✅ 断言 ①②③ 全部通过（含附加 ④）" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 04 · 虚拟 API Key 验收卡（认证 / 授权 / 轮换 / 哈希落库）

- 网关：http://127.0.0.1:{GW_PORT}（minigw 0.3.0，--registry + --keys-db）
- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}
- key：admin(*) · mini-only(qwen-mini) · expired(已过期) · 轮换一次 · 禁用一次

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
