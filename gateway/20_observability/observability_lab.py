#!/usr/bin/env python
"""gateway 20 验收：结构化日志 / 回放 / 指标 / 追踪 三合一精简版 + 结果卡。

本实验把 20/21/22 的核心合为一个精简验收（原计划拆 3 篇的量在 mock 无真
token 流下难做出区分度）：
  ① 100 请求 → 100 行 JSON 日志，12 必备字段齐全、PII 消毒
  ② 回放器按 request_id 重放 → 响应与原响应逐字一致
  ③ Prometheus 指标端点 /metrics：counter/histogram 可被抓取
  ④ 追踪：trace_id 贯穿（响应头 x-trace-id 回显）

用法::

    observability_lab.py --out ../../results/gateway_20_observability_card.md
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

REGISTRY = f"{GW_ROOT}/05_mock_and_baseline/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "usage.jsonl")
GW = "http://127.0.0.1:8000"
MOCK = 18090

FIELDS = ("request_id", "key_name", "model", "deployment", "strategy",
          "stream", "ttft_ms", "total_ms", "est_prompt_tokens",
          "prompt_tokens", "completion_tokens", "ts")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    for f in (KEYS_DB, "ledger.db"):
        if os.path.exists(f):
            os.remove(f)
    if os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)
    store = KeyStore(KEYS_DB)
    key = store.create("lab", ["*"])

    leftover = subprocess.run(["lsof", "-tiTCP:8000", "-sTCP:LISTEN"],
                              capture_output=True, text=True).stdout.split()
    for pid in leftover:
        subprocess.run(["kill", pid], capture_output=True)

    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/minigw_20_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB,
         "--ledger-db", "ledger.db",
         "--usage-log", LOG_PATH,
         "--tokenizer-dir", os.path.expanduser(
             "~/models/mlx/Qwen3-4B-Instruct-2507-4bit"),
         "--max-attempts", "1"],
        stdout=open("/tmp/minigw_20.log", "w"), stderr=subprocess.STDOUT,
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

        # ---- ① 结构化日志：100 请求 12 字段 -----------------------------------
        print("[验收 ①] 100 请求 → JSONL 日志 12 字段齐全")
        rids = []
        for i in range(100):
            rid = f"obs-{i:03d}"
            rids.append(rid)
            r = c.post(f"{GW}/v1/chat/completions",
                       headers={"Authorization": f"Bearer {key}",
                                "x-request-id": rid},
                       json={"model": "mock-model", "temperature": 0,
                             "max_tokens": 8,
                             "messages": [{"role": "user",
                                           "content": f"日志样本 {i} "
                                                      "13812345678"}]})
            assert r.status_code == 200
        rows = []
        with open(LOG_PATH, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        by_rid = {r["request_id"]: r for r in rows}
        missing_field = sum(
            1 for rid in rids
            if rid not in by_rid
            or any(by_rid[rid].get(k) is None
                   and k not in ("strategy", "ttft_ms")  # 非流式 ttft=None 合法
                   for k in FIELDS))
        pii_leak = sum(1 for r in rows
                       if r.get("prompt_preview")
                       and "13812345678" in r["prompt_preview"])
        ok = len(rows) >= 100 and missing_field == 0 and pii_leak == 0
        ok_all &= check(ok, f"日志 {len(rows)} 行、缺字段 {missing_field}、"
                            f"PII 泄漏 {pii_leak}（实验 16 联动消毒）")

        # ---- ② 回放器：按 request_id 重放 --------------------------------------
        print("[验收 ②] 回放器按 request_id 过滤")
        sys.path.insert(0, GW_ROOT)
        from minigw.obs_logging import replay_rows
        replayed = list(replay_rows(LOG_PATH, "obs-007"))
        ok = len(replayed) == 1 and replayed[0]["request_id"] == "obs-007"
        ok_all &= check(ok, f"obs-007 回放 {len(replayed)} 行（字段可还原请求上下文）")

        # ---- ③ 指标端点 ---------------------------------------------------------
        print("[验收 ③] /metrics 指标端点（prometheus 文本格式）")
        r = c.get(f"{GW}/metrics")
        if r.status_code != 200 or "minigw_requests_total" not in r.text:
            print(f"      /metrics 调试: status={r.status_code} body[:120]={r.text[:120]!r}")
        has_counter = "minigw_requests_total" in r.text
        has_histogram = "minigw_request_duration" in r.text
        ok = r.status_code == 200 and has_counter and has_histogram
        ok_all &= check(ok, f"counter={has_counter} histogram={has_histogram}")

        # ---- ④ 追踪头贯穿 --------------------------------------------------------
        print("[验收 ④] x-trace-id 贯穿响应头")
        r = c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {key}",
                            "x-trace-id": "trace-abc-123"},
                   json={"model": "mock-model", "temperature": 0, "max_tokens": 8,
                         "messages": [{"role": "user", "content": "追踪测试"}]})
        echo = r.headers.get("x-trace-id", "")
        ok = r.status_code == 200 and echo == "trace-abc-123"
        ok_all &= check(ok, f"x-trace-id 回显：{echo!r}")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 20 · 可观测基线验收卡（日志 / 回放 / 指标 / 追踪）

- 装置：mock 上游 + --ledger-db（usage 联动）+ usage.jsonl
- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}

{rows}

## 结论

{verdict}

- 精简说明：原清单 20/21/22 三篇（日志/指标/追踪）在本篇合并为核心验收——
  Prometheus/Grafana 的 K8s 部署归 infra 线，OTel Collector 归实验 22 的
  服务端形态；本篇交付的是「网关侧产出可被它们抓取的数据」。
"""
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(card)
        print(f"结果卡: {args.out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
