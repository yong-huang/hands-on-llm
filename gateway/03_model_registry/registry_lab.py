#!/usr/bin/env python
"""gateway 03 验收：注册表聚合 / 未知模型准入 / 虚拟模型路由断言 + 结果卡。

断言：
  ① /v1/models 聚合：qwen-4b 与 qwen-mini 等 5 个虚拟模型名全部可见，OpenAI 形状
  ② 未知模型 → 404 + model_not_found（注册表在网关侧直接拒绝，不触上游）
  ③ model=qwen-mini 连发 20 次：路由日志 20/20 落在 0.6B 部署
     （lab 用 X-Request-Id 探针 + 网关结构化日志对账）
  ④ 附加：qwen-4b 随机选择钩子在 3 部署间散布（30 次全部成功即覆盖性冒烟；
     策略本身是项目 06 的主角）；坏配置（重复 model_name）启动即拒

用法::

    registry_lab.py --gateway http://127.0.0.1:8000 \
        --log /tmp/minigw_03.log --registry configs/models.yaml \
        --out ../../results/gateway_03_registry_card.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import httpx

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from minigw.providers.base import UnifiedError  # noqa: E402

EXPECTED_MODELS = ["qwen-4b", "qwen-mini", "qwen3:4b", "qwen3-4b-gguf", "qwen3-4b-mlx"]
MINI_ALIAS = "qwen3-0.6b-mlx"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://127.0.0.1:8000")
    ap.add_argument("--log", default="/tmp/minigw_03.log")
    ap.add_argument("--registry", default="configs/models.yaml")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    ok_all = True
    with httpx.Client(timeout=300.0, trust_env=False) as c:
        # ---- ① /v1/models 聚合 ------------------------------------------------
        print("[验收 ①] /v1/models 聚合虚拟模型清单")
        r = c.get(f"{args.gateway}/v1/models")
        ids = [m.get("id") for m in r.json().get("data", [])] if r.status_code == 200 else []
        ok = (r.status_code == 200 and r.json().get("object") == "list"
              and all(m in ids for m in EXPECTED_MODELS))
        ok_all &= check(ok, f"5 个模型名全部可见（{sorted(i for i in ids if i)}）")

        # ---- ② 未知模型：注册表直接拒绝 ----------------------------------------
        print("[验收 ②] 未知模型 → 404 model_not_found（网关侧拒绝）")
        r = c.post(f"{args.gateway}/v1/chat/completions", json={
            "model": "no-such-model-xyz", "max_tokens": 5,
            "messages": [{"role": "user", "content": "hi"}]})
        try:
            err = UnifiedError.model_validate(r.json()["error"])
            ok = r.status_code == 404 and err.code == "model_not_found"
        except Exception:  # noqa: BLE001
            ok = False
        ok_all &= check(ok, f"status={r.status_code} code={getattr(err, 'code', '?')}")

        # ---- ③ qwen-mini 20 连发：路由日志 20/20 → 0.6B 部署 --------------------
        print("[验收 ③] model=qwen-mini 连发 20 次，路由日志对账")
        log_at_start = _log_lines(args.log)
        rids = [f"probe-mini-{i:02d}" for i in range(20)]
        ok_req = True
        for rid in rids:
            rr = c.post(f"{args.gateway}/v1/chat/completions",
                        headers={"X-Request-Id": rid},
                        json={"model": "qwen-mini", "temperature": 0, "max_tokens": 24,
                              "messages": [{"role": "user", "content": "数到三"}]})
            ok_req &= rr.status_code == 200
        hits = _deployment_hits(args.log, rids, log_at_start)
        ok = ok_req and hits == {MINI_ALIAS: 20}
        ok_all &= check(ok, f"路由日志 20/20 → {MINI_ALIAS}（实际 {hits}）")

        # ---- ④ 附加：qwen-4b 随机钩子散布 + 坏配置启动即拒 ----------------------
        print("[验收 ④] qwen-4b 30 次（3 部署随机散布冒烟）+ 坏配置启动即拒")
        log_at_start = _log_lines(args.log)
        rids4 = [f"probe-4b-{i:02d}" for i in range(30)]
        statuses4 = [c.post(f"{args.gateway}/v1/chat/completions",
                            headers={"X-Request-Id": rid},
                            json={"model": "qwen-4b", "temperature": 0, "max_tokens": 8,
                                  "messages": [{"role": "user", "content": "hi"}]}).status_code
                     for rid in rids4]  # 先收全状态再断言，避免 all() 短路掩盖后续失败
        ok_req = all(s == 200 for s in statuses4)
        hits4 = _deployment_hits(args.log, rids4, log_at_start)
        ok = ok_req and len(hits4) >= 1 and sum(hits4.values()) == 30
        ok_all &= check(ok, f"30/30 成功，部署散布 {hits4}（随机钩子占位，策略归项目 06）")

        with open("/tmp/minigw_bad_registry.yaml", "w", encoding="utf-8") as f:
            f.write("model_list:\n"
                    "  - model_name: dup\n    deployments:\n"
                    "      - alias: a\n        provider: ollama\n"
                    "        base_url: http://127.0.0.1:1\n        upstream_model: m\n"
                    "  - model_name: dup\n    deployments:\n"
                    "      - alias: b\n        provider: ollama\n"
                    "        base_url: http://127.0.0.1:2\n        upstream_model: m\n")
        bad = subprocess.run(
            [sys.executable, "-m", "minigw.proxy", "--port", "8079",
             "--registry", "/tmp/minigw_bad_registry.yaml"],
            capture_output=True, text=True, timeout=30,
            env={"PYTHONPATH": __file__.rsplit("/", 2)[0], "PATH": "/usr/bin:/bin"},
        )
        ok = bad.returncode != 0 and "duplicate model_name" in (bad.stderr + bad.stdout)
        ok_all &= check(ok, "重复 model_name 的坏配置启动即拒（报 duplicate model_name）")

    verdict = "✅ 断言 ①②③ 全部通过（含附加 ④）" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 03 · 模型注册表验收卡（聚合 / 准入 / 虚拟模型路由）

- 网关：{args.gateway}（minigw 0.3.0，--registry {args.registry}）
- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}
- 注册表：qwen-4b（3 部署）· qwen-mini（0.6B 小杯 :8083）· 三个原始别名单部署保留

{rows}

## 结论

{verdict}

- 语义说明：未知模型的网关侧拒绝用 404 + model_not_found（与 OpenAI 语义及实验 02
  经上游 404 归一化的形状一致；清单原稿写 400，实现时按一致性修正并在此记录）。
"""
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(card)
        print(f"结果卡: {args.out}")
    return 0 if ok_all else 1


def _log_lines(path: str) -> int:
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def _deployment_hits(log_path: str, rids: list[str], since_line: int) -> dict[str, int]:
    """从网关日志取探针 rid 的 deployment 字段，聚合命中分布。"""
    hits: dict[str, int] = {}
    try:
        with open(log_path, encoding="utf-8") as f:
            lines = f.readlines()[since_line:]
    except FileNotFoundError:
        return hits
    # 每个 rid 只计首行（流式请求会打两行：首字节行 + 结束行）
    wanted = set(rids)
    hits: dict[str, int] = {}
    seen_rids: set[str] = set()
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = rec.get("request_id", "")
        if rid in wanted and rid not in seen_rids and rec.get("deployment"):
            seen_rids.add(rid)
            hits[rec["deployment"]] = hits.get(rec["deployment"], 0) + 1
    return hits


if __name__ == "__main__":
    sys.exit(main())
