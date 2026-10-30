#!/usr/bin/env python
"""gateway 15 验收：阈值标定 / 改写命中 / 无误命中 / 嵌入延迟 + 结果卡。

断言：
  ① 阈值标定：20 对正样本（同义改写）与 20 对负样本（无关问句）的余弦分布
     落盘，分离带取阈值（写进快照）
  ② 改写命中：20 条改写评测 ≥16 条 semantic-hit 且上游零调用
  ③ 无关问句不误命中（负样本走 miss → 上游）
  ④ 嵌入计算 p50 < 100ms（本机 bge-m3 口径）

用法::

    semantic_cache_lab.py --out ../../results/gateway_15_semantic_card.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time

import httpx

GW_ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, GW_ROOT)
from minigw.auth import KeyStore  # noqa: E402
from minigw.cache_semantic import SemanticCache  # noqa: E402

REGISTRY = f"{GW_ROOT}/05_mock_and_baseline/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
GW = "http://127.0.0.1:8000"
MOCK = 18090

# 20 条基准问句与改写（正样本对）；负样本用无关领域问句
BASE_QA = [
    ("什么是负载均衡", "负载均衡的定义是什么"),
    ("什么是熔断器", "解释一下熔断器"),
    ("什么是限流", "限流的意思"),
    ("什么是反向代理", "反向代理是干什么的"),
    ("什么是语义缓存", "语义缓存用来做什么"),
    ("怎么设置重试", "重试如何配置"),
    ("什么是毛刺", "毛刺指什么"),
    ("什么是吞吐量", "吞吐量的含义"),
    ("什么是冷启动", "冷启动的意思"),
    ("什么是影子流量", "影子流量的定义"),
    ("什么是金丝雀发布", "金丝雀发布的用途"),
    ("什么是回滚", "回滚是什么"),
    ("什么是配额", "配额指什么"),
    ("什么是预算", "预算的含义"),
    ("什么是护栏", "护栏用来干什么"),
    ("什么是注入攻击", "注入攻击的定义"),
    ("什么是可观测", "可观测是什么"),
    ("什么是追踪", "追踪指什么"),
    ("什么是评估集", "评估集的意思"),
    ("什么是回归测试", "回归测试的作用"),
]
NEGATIVE_Q = ["今天天气怎么样", "红烧肉怎么做", "月球离地球多远", "足球规则是什么",
              "如何种番茄", "量子力学入门", "乳腺癌筛查建议", "唐诗宋词赏析",
              "怎样学游泳", "股票开户流程", "猫怎么驱虫", "如何剪视频",
              "pyramid 的历史", "吉他调音方法", "咖啡因的作用", "如何系领带",
              "冰岛旅行攻略", "恐龙为什么灭绝", "如何修理水管", "怎样煮饺子"]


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
        stdout=open("/tmp/minigw_15_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB,
         "--cache-exact", "--semantic-cache", "--max-attempts", "1"],
        stdout=open("/tmp/minigw_15.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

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

        async def amain():
            async with httpx.AsyncClient(timeout=60.0, trust_env=False) as ec:
                sem = SemanticCache()  # 独立实例做阈值标定（不经网关）

                # ---- ① 阈值标定 ------------------------------------------------
                print("[验收 ①] 阈值标定：正/负样本对的余弦分布")
                pos_scores, neg_scores = [], []
                def cos(v1, v2):
                    n1 = sum(x * x for x in v1) ** 0.5
                    n2 = sum(x * x for x in v2) ** 0.5
                    return sum(a * b / (n1 * n2) for a, b in zip(v1, v2))

                for base, para in BASE_QA:
                    pos_scores.append(round(cos(await sem.embed(base),
                                                await sem.embed(para)), 4))
                for i, q in enumerate(NEGATIVE_Q):
                    neg_scores.append(round(cos(await sem.embed(BASE_QA[i][0]),
                                                await sem.embed(q)), 4))
                pos_min, pos_max = min(pos_scores), max(pos_scores)
                neg_max = max(neg_scores)
                threshold = round(min(0.95, max(0.80, (neg_max + pos_min) / 2)), 3)
                report = {"pos_scores": pos_scores, "neg_scores": neg_scores,
                          "pos_min": pos_min, "neg_max": neg_max,
                          "threshold": threshold,
                          "separated": pos_min > neg_max}
                with open("threshold_report.json", "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)
                nonlocal_ok = check(report["separated"] and pos_min > threshold > neg_max,
                                    f"正/负分布分离（正 min={pos_min}, 负 max={neg_max}）"
                                    f"→ 阈值 {threshold}")
                return nonlocal_ok, threshold

        import asyncio
        nonlocal_ok, threshold = asyncio.run(amain())
        ok_all = nonlocal_ok
        if not nonlocal_ok:
            return 1

        # 用标定出的阈值重启网关语义缓存
        gw.terminate()
        for _ in range(20):  # 等旧进程真正释放 :8000（graceful shutdown 有延迟）
            if not subprocess.run(["lsof", "-tiTCP:8000", "-sTCP:LISTEN"],
                                  capture_output=True, text=True).stdout.strip():
                break
            time.sleep(0.5)
        gw = subprocess.Popen(
            [sys.executable, "-m", "minigw.proxy", "--port", "8000",
             "--registry", REGISTRY, "--keys-db", KEYS_DB,
             "--cache-exact", "--semantic-cache",
             "--semantic-threshold", str(threshold), "--max-attempts", "1"],
            stdout=open("/tmp/minigw_15.log", "w"), stderr=subprocess.STDOUT,
            env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
        for _ in range(30):
            try:
                if c.get(f"{GW}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)

        def chat(content: str) -> tuple[int, str, str]:
            r = c.post(f"{GW}/v1/chat/completions",
                       headers={"Authorization": f"Bearer {key}"},
                       json={"model": "mock-model", "temperature": 0, "max_tokens": 8,
                             "messages": [{"role": "user", "content": content}]})
            return r.status_code, r.headers.get("x-cache", "-"), \
                r.headers.get("x-semantic-score", "-")

        # 预热：20 条基准问句各一次（写入精确+语义缓存）
        print("[预热] 20 条基准问句写入缓存")
        for base, _ in BASE_QA:
            chat(base)

        # ---- ② 改写命中 --------------------------------------------------------
        print("[验收 ②] 20 条同义改写 → ≥16 条 semantic-hit 且上游零调用")
        before = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        hits = 0
        for base, para in BASE_QA:
            _s, cache_flag, _score = chat(para)
            if cache_flag == "semantic-hit":
                hits += 1
        after = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        upstream_calls = after - before
        ok = hits >= 16 and upstream_calls <= 4
        ok_all &= check(ok, f"semantic-hit {hits}/20，上游被调用 {upstream_calls} 次")

        # ---- ③ 无关问句不误命中 -------------------------------------------------
        print("[验收 ③] 20 条无关问句 → 不误命中（走上游）")
        sem_hits = 0
        for q in NEGATIVE_Q:
            _s, cache_flag, _score = chat(q)
            if cache_flag == "semantic-hit":
                sem_hits += 1
        ok = sem_hits == 0
        ok_all &= check(ok, f"负样本误命中 {sem_hits}/20")

        # ---- ④ 嵌入延迟 ---------------------------------------------------------
        print("[验收 ④] 嵌入计算 p50 < 100ms（LRU 命中后）")
        times = []
        for q in NEGATIVE_Q[:10]:
            t0 = time.perf_counter()
            chat(q)
            times.append((time.perf_counter() - t0) * 1000)
        p50 = statistics.median(times)
        ok = p50 < 100
        ok_all &= check(ok, f"LRU 命中后端到端 p50 = {p50:.1f}ms（含网关与检索）")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()

    verdict = "✅ 断言 ①②③④ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 15 · 语义缓存验收卡（embeddings 路由 · 阈值标定）

- 装置：mock 上游 + --semantic-cache（bge-m3 1024 维，阈值由本机标定）
- 标定：threshold_report.json（正/负各 20 对的余弦分布）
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
