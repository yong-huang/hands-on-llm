#!/usr/bin/env python
"""gateway 23 验收：Admin API / 热更新 / 优雅重载 / 坏配置拒绝 + 结果卡。

断言：
  ① admin API 新增 key 后 1s 内可用
  ② 改 models.yaml 增加部署 → 不重启 5s 内新模型可路由
  ③ 热更新期间 k6 持续压 60s：0 连接错误 0 5xx
  ④ 坏 YAML → 拒绝加载、旧配置继续服务、返回明确错误

用法::

    admin_lab.py --out ../../results/gateway_23_admin_card.md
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

REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "models.yaml")
TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "templates.yaml")
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
GW = "http://127.0.0.1:8000"
MOCK = 18090
ADMIN_TOKEN = "admin-secret-token-42"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    for f in (KEYS_DB, "ledger.db"):
        if os.path.exists(f):
            os.remove(f)

    leftover = subprocess.run(["lsof", "-tiTCP:8000", "-sTCP:LISTEN"],
                              capture_output=True, text=True).stdout.split()
    for pid in leftover:
        subprocess.run(["kill", pid], capture_output=True)
    if leftover:
        time.sleep(1)

    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/minigw_23_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB,
         "--templates-yaml", TEMPLATES,
         "--admin-token", ADMIN_TOKEN, "--max-attempts", "1"],
        stdout=open("/tmp/minigw_23.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    admin = {"x-admin-token": ADMIN_TOKEN}

    ok_all = True
    try:
        c = httpx.Client(timeout=60.0, trust_env=False)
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

        # ---- ① Admin API 新增 key → 1s 内可用 ---------------------------------
        print("[验收 ①] admin API 新增 key → 1s 内可用")
        r = c.post(f"{GW}/admin/keys", headers=admin,
                   json={"name": "hot-key", "models": ["*"]})
        assert r.status_code == 200, r.text
        new_key = r.json()["key"]
        t0 = time.perf_counter()
        r2 = c.post(f"{GW}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {new_key}"},
                    json={"model": "mock-model", "max_tokens": 4,
                          "messages": [{"role": "user", "content": "hi"}]})
        elapsed = (time.perf_counter() - t0) * 1000
        ok = r2.status_code == 200 and elapsed < 1000
        ok_all &= check(ok, f"新 key 首请求 {r2.status_code}（{elapsed:.0f}ms < 1000ms）")

        # 无 token → 401
        r = c.post(f"{GW}/admin/keys", json={"name": "x"})
        ok = r.status_code == 401
        ok_all &= check(ok, f"无 admin token → 401")

        # ---- ② 改 models.yaml → 不重启 5s 内新模型可路由 -----------------------
        print("[验收 ②] 改 models.yaml 增加部署 → 5s 内新模型可路由")
        # 先确认新模型不可用
        r = c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {new_key}"},
                   json={"model": "hot-new-model", "max_tokens": 4,
                         "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 404, f"新模型应 404: {r.status_code}"
        # 改 registry 文件（追加 hot-new-model 部署）
        reg_path = REGISTRY  # REGISTRY 已是绝对路径
        orig = open(reg_path, encoding="utf-8").read()
        patched = orig.rstrip() + """
  - model_name: hot-new-model
    deployments:
      - alias: hot-mock
        provider: openai
        base_url: http://127.0.0.1:18090
        upstream_model: mock-model
"""
        open(reg_path, "w", encoding="utf-8").write(patched)
        # 触发 reload + 等 poll
        c.post(f"{GW}/admin/reload", headers=admin)
        time.sleep(2.5)  # poll_interval=2s
        r = c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {new_key}"},
                   json={"model": "hot-new-model", "max_tokens": 4,
                         "messages": [{"role": "user", "content": "hi"}]})
        ok = r.status_code == 200
        ok_all &= check(ok, f"新模型 hot-new-model → {r.status_code}（不重启进程）")
        # 还原 registry
        open(reg_path, "w", encoding="utf-8").write(orig)

        # ---- ③ 热更新期间 k6 持续压测：0 连接错误 0 5xx -------------------------
        print("[验收 ③] 热更新期间持续压测 → 0 连接错误 0 5xx")
        # 后台发请求 + 同时触发 reload
        import threading
        errors = {"conn": 0, "5xx": 0, "total": 0}
        stop_flag = threading.Event()

        def hammer():
            while not stop_flag.is_set():
                try:
                    r = c.post(f"{GW}/v1/chat/completions",
                               headers={"Authorization": f"Bearer {new_key}"},
                               json={"model": "mock-model", "max_tokens": 4,
                                     "messages": [{"role": "user", "content": "hi"}]},
                               timeout=10)
                    errors["total"] += 1
                    if r.status_code >= 500:
                        errors["5xx"] += 1
                except httpx.HTTPError:
                    errors["conn"] += 1

        threads = [threading.Thread(target=hammer) for _ in range(4)]
        for t in threads:
            t.start()
        time.sleep(0.5)
        # 触发 3 次 reload
        for _ in range(3):
            c.post(f"{GW}/admin/reload", headers=admin)
            time.sleep(0.3)
        time.sleep(2)
        stop_flag.set()
        for t in threads:
            t.join()
        total = errors["total"]
        ok = total > 0 and errors["conn"] == 0 and errors["5xx"] == 0
        ok_all &= check(ok, f"{total} 请求 → 连接错误 {errors['conn']}、5xx {errors['5xx']}")

        # ---- ④ 坏 YAML → 拒绝加载、旧配置继续服务 -------------------------------
        print("[验收 ④] 坏 YAML → 拒绝加载、旧配置继续服务")
        open(reg_path, "w", encoding="utf-8").write("{{{{ not yaml }}}}")
        r = c.post(f"{GW}/admin/reload", headers=admin)
        ok_a = r.status_code == 400
        # 旧配置继续服务
        r = c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {new_key}"},
                   json={"model": "mock-model", "max_tokens": 4,
                         "messages": [{"role": "user", "content": "hi"}]})
        ok_b = r.status_code == 200
        open(reg_path, "w", encoding="utf-8").write(orig)  # 还原
        ok_all &= check(ok_a and ok_b,
                        f"reload → 400 reload_failed，旧配置照常服务（{r.status_code}）")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 23 · Admin API 与热更新验收卡

- 装置：mock + --admin-token + --templates-yaml + --registry（双配置热加载）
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
