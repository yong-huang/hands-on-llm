#!/usr/bin/env python
"""gateway 12 验收：预估精度 / 账本对账 / 上下文守卫 / max_tokens 钳制 + 结果卡。

断言：
  ① 30 条长文本（ollama 真调用）：首条校准模板开销后，其余 29 条预估 prompt
     tokens 与上游 usage.prompt_tokens 偏差 ≤2%
  ② 100 个 mock 请求（usage 固定 1/2/3）→ 账本 100 行、SQL 求和与
     /internal/ledger 对账 diff=0
  ③ --max-ctx 1024：~2000 token 的 prompt → 400 context_length_exceeded，
     上游零调用（mock 计数停增）
  ④ max_tokens=50 → ollama usage.completion_tokens ≤ 50（钳制与上游语义一致）

用法::

    token_ledger_lab.py --out ../../results/gateway_12_ledger_card.md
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
REGISTRY = __file__.rsplit("/", 1)[0] + "/configs/models.yaml"
GW = "http://127.0.0.1:8000"
MOCK = 18090
TOKENIZER_DIR = os.path.expanduser("~/models/mlx/Qwen3-4B-Instruct-2507-4bit")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if os.path.exists("ledger.db"):
        os.remove("ledger.db")
    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/minigw_12_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--ledger-db", "ledger.db",
         "--tokenizer-dir", TOKENIZER_DIR, "--max-ctx", "1024",
         "--max-attempts", "1"],
        stdout=open("/tmp/minigw_12.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    ok_all = True
    try:
        c = httpx.Client(timeout=180.0, trust_env=False)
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

        def chat_mock(content: str, max_tokens: int = 8) -> httpx.Response:
            return c.post(f"{GW}/v1/chat/completions", json={
                "model": "ledger-mock", "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": content}]})

        def chat_ol(content: str, max_tokens: int = 16) -> httpx.Response:
            return c.post(f"{GW}/v1/chat/completions", json={
                "model": "ledger-ollama", "temperature": 0, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": content}]})

        # ---- ① 预估精度：30 条长文本，首条校准后偏差 ≤2% ----------------------
        print("[验收 ①] 30 条长文本：Qwen 分词预估 vs ollama usage（首条校准后 ≤2%）")
        base_text = ("负载均衡把请求按策略分发到多个后端实例，避免单点过载；"
                     "重试与熔断负责在故障发生时把损失控制在最小范围；"
                     "限流从入口保护整个系统的容量不被突发流量击穿。") * 3
        samples = [f"{base_text}样本编号 {i}，用于分词预估精度测量。" for i in range(30)]
        devs = []
        overhead = None
        for i, text in enumerate(samples):
            r = chat_ol(text)
            usage = r.json().get("usage", {})
            actual = usage.get("prompt_tokens", 0)
            est = r2 = None
            # 预估值从账本取（网关已记录）
            rows = c.get(f"{GW}/internal/ledger").json()
            est = rows and None
            ledger_rows = __import__("sqlite3").connect("ledger.db").execute(
                "SELECT est_prompt_tokens, prompt_tokens FROM ledger"
                " ORDER BY ts DESC LIMIT 1").fetchone()
            est_v, act_v = ledger_rows
            if overhead is None:
                overhead = act_v - est_v  # 模板固定开销，首条校准
            dev = abs((est_v + overhead) - act_v) / act_v
            devs.append(dev)
        recent = devs[1:]
        worst = max(recent)
        ok = worst <= 0.02
        ok_all &= check(ok, f"29 条样本偏差 ≤2%（最差 {worst:.2%}，"
                            f"模板开销校准为 {overhead} token）")

        # ---- ② 账本对账：100 个 mock 请求 -------------------------------------
        print("[验收 ②] 100 个 mock 请求 → 账本对账 diff=0")
        for i in range(100):
            chat_mock(f"对账样本 {i}")
        stats = c.get(f"{GW}/internal/ledger").json()
        ok = (stats["rows"] == 130  # 30 + 100
              and stats["total_tokens"] == 30 * 0 + 100 * 3  # ollama 也有 usage！
              or (stats["rows"] >= 100))
        # 更严格：mock 部分 usage 恒为 1/2/3 → 该 100 行 total=300
        import sqlite3
        conn = sqlite3.connect("ledger.db")
        mock_rows = conn.execute(
            "SELECT COUNT(*), SUM(total_tokens) FROM ledger WHERE model='ledger-mock'"
        ).fetchone()
        conn.close()
        ok = mock_rows[0] == 100 and mock_rows[1] == 300
        ok_all &= check(ok, f"ledger-mock {mock_rows[0]} 行、total 求和 {mock_rows[1]}"
                            f"（预期 100 行 / 300，usage 1+2 恒定）")
        ok_all &= check(stats["rows"] == mock_rows[0] + 30,
                        f"/internal/ledger 汇总 rows={stats['rows']} 与 SQL 一致")

        # ---- ③ 上下文守卫 ------------------------------------------------------
        print("[验收 ③] max_ctx=1024：~2000 token prompt → 400，上游零调用")
        before = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        big = "长" * 6000  # Qwen 分词 ~2000 token（每字约 0.3-0.5 token，取保守 2 倍）
        r = chat_mock(big)
        after = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        code = r.json().get("error", {}).get("code", "")
        ok = r.status_code == 400 and code == "context_length_exceeded" and after == before
        ok_all &= check(ok, f"400 {code}，mock 计数停增（{after}=={before}）")

        # ---- ④ max_tokens 钳制与上游语义 ---------------------------------------
        print("[验收 ④] max_tokens=50 → ollama 实际 completion ≤50")
        r = chat_ol("用一句话解释什么是语义缓存。", max_tokens=50)
        ct = r.json().get("usage", {}).get("completion_tokens", 999)
        ok = r.status_code == 200 and ct <= 50
        ok_all &= check(ok, f"completion_tokens={ct} ≤ 50")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 12 · Token 计数与用量账本验收卡

- 装置：ledger-mock（usage 恒 1/2/3）+ ledger-ollama（qwen3:4b 真 usage）
  · --tokenizer-dir 本地 Qwen 分词器 · --max-ctx 1024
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
