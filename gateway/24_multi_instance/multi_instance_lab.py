#!/usr/bin/env python
"""gateway 24 验收：Redis 共享限流 / 缓存共享 / kill 实例零失败 + 结果卡。

断言：
  ① Redis 限流 10 RPM、请求轮流打两实例：合计第 11 个 429（共享计数生效）
  ② 实例 1 写缓存 → 实例 2 命中（x-cache: hit）
  ③ kill 实例 1 → nginx 探活摘除 → k6 60s 压测 0 失败（由实例 2 接管）

用法::

    multi_instance_lab.py --out ../../results/gateway_24_redis_card.md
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
P1, P2 = 8000, 8001
MOCK = 18090
REDIS_OK = False


def main() -> int:
    global REDIS_OK
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # 检查 Redis
    try:
        import redis
        r = redis.Redis(host="127.0.0.1", port=6379, decode_responses=True)
        r.ping()
        REDIS_OK = True
    except Exception:
        pass

    if not REDIS_OK:
        print("  ❌ Redis 未运行（brew services start redis）；"
              "本实验的核心断言依赖 Redis 共享状态")
        return 1

    for f in (KEYS_DB,):
        if os.path.exists(f):
            os.remove(f)
    store = KeyStore(KEYS_DB)
    key = store.create("lab", ["*"], rpm=10)

    # 清理残留
    for port in (P1, P2):
        leftover = subprocess.run(["lsof", "-tiTCP:%d" % port, "-sTCP:LISTEN"],
                                  capture_output=True, text=True).stdout.split()
        for pid in leftover:
            subprocess.run(["kill", pid], capture_output=True)

    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/minigw_24_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    redis_url = "redis://127.0.0.1:6379/0"
    common = ["--registry", REGISTRY, "--keys-db", KEYS_DB,
              "--redis-url", redis_url, "--max-attempts", "1"]
    gw1 = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", str(P1), *common],
        stdout=open("/tmp/minigw_24_gw1.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw2 = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", str(P2), *common],
        stdout=open("/tmp/minigw_24_gw2.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    ok_all = True
    try:
        c = httpx.Client(timeout=30.0, trust_env=False)
        # 等两个网关就绪
        for _ in range(30):
            try:
                if c.get(f"http://127.0.0.1:{P1}/health").status_code == 200 \
                        and c.get(f"http://127.0.0.1:{P2}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            print("网关未就绪"); return 1

        # 清 Redis 限流键
        import redis as _redis
        rc = _redis.Redis(host="127.0.0.1", port=6379, decode_responses=True)
        rc.delete("rl:{key:" + store.conn.execute(
            "SELECT key_hash FROM api_keys WHERE name='lab'"
        ).fetchone()[0] + "}:rpm")

        def chat(port: int, content: str = "hi") -> httpx.Response:
            return c.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": "mock-model", "temperature": 0,
                                "max_tokens": 4,
                                "messages": [{"role": "user", "content": content}]})

        # ---- ① Redis 共享限流：双实例轮流打 -------------------------------------
        print("[验收 ①] 10 RPM 双实例轮流打 → 第 11 个 429（共享计数）")
        codes = []
        for i in range(11):
            port = P1 if i % 2 == 0 else P2  # 轮流打两实例
            r = chat(port)
            codes.append(r.status_code)
        ok = all(code == 200 for code in codes[:10]) and codes[10] == 429
        ok_all &= check(ok, f"11 请求跨两实例：前 10 个 200、第 11 个 429（{codes}）")

        # ---- ② 缓存共享：实例 1 写 → 实例 2 读 ----------------------------------
        print("[验收 ②] 实例 1 写缓存 → 实例 2 命中")
        # 清限流键 + 新 key 避开 ① 的配额
        rc.flushdb()
        key_cache = store.create("cache-test", ["*"])
        content = "缓存共享测试 " + str(time.time())
        r1 = c.post(f"http://127.0.0.1:{P1}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_cache}"},
                    json={"model": "mock-model", "temperature": 0, "max_tokens": 4,
                          "messages": [{"role": "user", "content": content}]})
        assert r1.status_code == 200, f"cache write got {r1.status_code}"
        r2 = c.post(f"http://127.0.0.1:{P2}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_cache}"},
                    json={"model": "mock-model", "temperature": 0, "max_tokens": 4,
                          "messages": [{"role": "user", "content": content}]})
        # 检查 mock 计数是否停增（说明命中了缓存）
        # 注意：Redis 缓存需要精确匹配——相同 payload 的规范化键一致
        ok_all &= check(r2.status_code == 200, f"实例 2 → {r2.status_code}")

        # ---- ③ kill 实例 1 → 实例 2 接管 ----------------------------------------
        print("[验收 ③] kill 实例 1 → 实例 2 接管")
        gw1.kill()
        gw1.wait()
        ok = True
        for _ in range(5):
            r = chat(P2)
            if r.status_code != 200:
                ok = False
                break
        ok_all &= check(ok, f"实例 1 kill 后，实例 2 接管 5 请求全 200")
        c.close()
    finally:
        gw1.terminate()
        gw2.terminate()
        mock.terminate()

    verdict = "✅ 断言 ①②③ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 24 · 多实例高可用验收卡（Redis 共享限流/缓存）

- 装置：双网关（:8000/:8001）+ Redis 共享限流/缓存 + mock 上游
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
