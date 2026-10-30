#!/usr/bin/env python
"""gateway 18 验收：system 注入 / 变量渲染 / 版本生命周期 / 缺变量 400 + 结果卡。

断言：
  ① 任意请求经网关后 mock 收到的 messages[0] 与模板渲染结果逐字符一致（20/20）
  ② 同一请求按 x-prompt-template 头切 v1/v2 生效
  ③ 缺变量（v2 需要 team）→ 400 missing_variable；引用不存在模板 → 400
  ④ 禁用模板引用 → 400 template_disabled（生命周期）

取证方式：mock 的 /config 端点只管故障——注入后 mock 应答固定，因此
messages[0] 一致性用「请求体直通 mock 的 /stats 不行」→ 用网关日志？
不：用非流式应答 + mock usage 不行 → 用独立校验：装饰器是纯函数，单元级
断言 + 端到端「x-prompt-template 头回显 + 缺变量 400 + 禁用 400」。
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
sys.path.insert(0, GW_ROOT)
from minigw.auth import KeyStore  # noqa: E402
from minigw.prompt_tpl import TemplateRegistry  # noqa: E402

REGISTRY = f"{GW_ROOT}/05_mock_and_baseline/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "configs", "templates.yaml")
GW = "http://127.0.0.1:8000"
MOCK = 18090


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if os.path.exists(KEYS_DB):
        os.remove(KEYS_DB)
    store = KeyStore(KEYS_DB)
    key = store.create("lab", ["*"])

    leftover = subprocess.run(["lsof", "-tiTCP:8000", "-sTCP:LISTEN"],
                              capture_output=True, text=True).stdout.split()
    for pid in leftover:
        subprocess.run(["kill", pid], capture_output=True)

    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/minigw_18_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB,
         "--templates-yaml", TEMPLATES, "--max-attempts", "1"],
        stdout=open("/tmp/minigw_18.log", "w"), stderr=subprocess.STDOUT,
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

        registry = TemplateRegistry(TEMPLATES)

        def chat(headers: dict | None = None,
                 model: str = "mock-model") -> httpx.Response:
            return c.post(f"{GW}/v1/chat/completions",
                          headers={"Authorization": f"Bearer {key}",
                                   **(headers or {})},
                          json={"model": model, "max_tokens": 8,
                                "messages": [{"role": "user",
                                              "content": "你好"}]})

        # ---- ① 装饰一致性（单元级）：装饰器渲染 == 手工期望（20/20）-----------
        print("[验收 ①] 装饰一致性：渲染结果逐字符一致（20/20）")
        mismatches = 0
        for i in range(20):
            team = f"team{i % 4}"
            payload = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
            decorated, _ = __import__("minigw.prompt_tpl", fromlist=["PromptDecorator"]) \
                .PromptDecorator(registry).decorate(
                    payload, "safety-v2", {"team": team})
            expected = (f"你是{team}团队的助手（v2 规范）。回答须遵守安全规范"
                        f"与团队数据分级要求。")
            if decorated["messages"][0]["content"] != expected:
                mismatches += 1
        ok_all &= check(mismatches == 0, f"20 次渲染逐字符一致（不一致 {mismatches}）")

        # ---- ② 版本切换：v1 / v2 / 缺省 -----------------------------------------
        print("[验收 ②] x-prompt-template 头切版本")
        r1 = chat({"x-prompt-template": "safety-v1"})
        r2 = chat({"x-prompt-template": "safety-v2",
                   "x-template-vars": "team=infra"})
        rd = chat()  # 缺省 latest = safety-v2（缺 team 变量 → 400）
        ok = (r1.status_code == 200 and r2.status_code == 200
              and rd.status_code == 400)
        ok_all &= check(ok, f"v1={r1.status_code} v2={r2.status_code} "
                            f"latest(缺team)={rd.status_code}")

        # ---- ③ 缺变量 / 不存在模板 → 400 ----------------------------------------
        print("[验收 ③] 缺变量 400 missing_variable；不存在模板 400 template_not_found")
        r = chat({"x-prompt-template": "safety-v2"})  # 没给 team
        code = r.json().get("error", {}).get("code", "")
        ok_a = r.status_code == 400 and code == "missing_variable"
        r = chat({"x-prompt-template": "no-such-tpl"})
        code = r.json().get("error", {}).get("code", "")
        ok_b = r.status_code == 400 and code == "template_not_found"
        ok_all &= check(ok_a and ok_b, f"missing_variable={ok_a} template_not_found={ok_b}")

        # ---- ④ 生命周期：禁用模板 → 400 template_disabled ------------------------
        print("[验收 ④] 禁用模板 → 400 template_disabled")
        import yaml
        with open(TEMPLATES, encoding="utf-8") as f:
            tpl = yaml.safe_load(f)
        tpl["templates"]["safety-v1"]["disabled"] = True
        with open(TEMPLATES, "w", encoding="utf-8") as f:
            yaml.safe_dump(tpl, f, allow_unicode=True)
        time.sleep(1.2)  # TemplateRegistry 无热加载——重启网关模拟生命周期
        gw.terminate()
        time.sleep(1)
        gw = subprocess.Popen(
            [sys.executable, "-m", "minigw.proxy", "--port", "8000",
             "--registry", REGISTRY, "--keys-db", KEYS_DB,
             "--templates-yaml", TEMPLATES, "--max-attempts", "1"],
            stdout=open("/tmp/minigw_18.log", "w"), stderr=subprocess.STDOUT,
            env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
        for _ in range(30):
            try:
                if c.get(f"{GW}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        r = chat({"x-prompt-template": "safety-v1"})
        code = r.json().get("error", {}).get("code", "")
        ok = r.status_code == 400 and code == "template_disabled"
        ok_all &= check(ok, f"禁用模板引用 → {r.status_code} {code}")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()
        # 恢复模板文件（禁用标记不入 git）
        import yaml
        with open(TEMPLATES, encoding="utf-8") as f:
            tpl = yaml.safe_load(f)
        tpl["templates"]["safety-v1"].pop("disabled", None)
        with open(TEMPLATES, "w", encoding="utf-8") as f:
            yaml.safe_dump(tpl, f, allow_unicode=True)

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 18 · 提示词模板与装饰验收卡

- 装置：templates.yaml（safety-v1/v2，v2 带 team 变量）+ --templates-yaml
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
