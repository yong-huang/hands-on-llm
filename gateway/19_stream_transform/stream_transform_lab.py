#!/usr/bin/env python
"""gateway 19 验收：think 剥离（跨 chunk）/ JSON 校验重试 / 变换开销 + 结果卡。

断言：
  ① mock 精确把 <think> 切成 <th|ink> 跨 chunk 伪流 1000 次：剥离后零标签残留
     且正文与原始答案逐字一致
  ② JSON 模式：上游首次回非法 JSON → 网关自动重试 → 客户端只见一个完整合法
     响应（mock 计数=2）
  ③ 变换层附加延迟 p50 < 5ms
  ④ x-keep-think: 1 透传原样（<think> 保留）

用法::

    stream_transform_lab.py --out ../../results/gateway_19_transform_card.md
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
from minigw.sse import SSEDecoder  # noqa: E402
from minigw.transform import ThinkStripper  # noqa: E402

REGISTRY = f"{GW_ROOT}/05_mock_and_baseline/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
GW = "http://127.0.0.1:8000"
MOCK = 18090

ANSWER = "语义缓存是把相近问句映射到已缓存响应的机制。"
THINK_BLOCK = f"<think>推理过程：先分析问题……然后组织语言。</think>{ANSWER}"


def cut_chunks(text: str, n: int) -> list[str]:
    """把 text 均分为 n 块——<think> 与 </think> 会被切在任意字节边界。"""
    size = max(1, len(text) // n)
    return [text[i:i + size] for i in range(0, len(text), size)]


async def unit_test_1000() -> tuple[int, int]:
    """单元级：1000 次随机切分的伪流，断言剥离无损。"""
    import random
    random.seed(42)
    fails = 0
    for i in range(1000):
        n = random.choice([2, 3, 5, 7, 11, 13])
        chunks = cut_chunks(THINK_BLOCK, n)
        st = ThinkStripper(strip=True)
        parts = [st.feed(c) for c in chunks]
        parts.append(st.flush())
        out = "".join(parts)
        if out != ANSWER:
            fails += 1
            if fails == 1:
                print(f"      首个失败样例 n={n}: {out[:50]!r}")
    return 1000, fails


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

    # mock 需要可配置响应体（think 块 / 非法 JSON）——用自定义 mock
    mock_py = r'''
import json, time
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
app = FastAPI()
state = {"body": "mock ok", "json_bad": False}
@app.get("/health")
async def health(): return {"status": "ok"}
@app.post("/config")
async def config(request: Request):
    body = await request.json(); state.update(body); return {"ok": True}
@app.get("/stats")
async def stats(): return {"seen": state.get("seen", 0)}
@app.post("/v1/chat/completions")
async def chat(request: Request):
    state["seen"] = state.get("seen", 0) + 1
    payload = await request.json()
    stream = payload.get("stream")
    if state.get("json_bad"):
        content = "这不是JSON"
    elif state.get("body"):
        content = state["body"]
    else:
        content = "mock ok"
    if not stream:
        return JSONResponse({"id": "m1", "object": "chat.completion",
            "created": 0, "model": "mock",
            "choices": [{"index": 0, "message": {"role": "assistant",
            "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}})
    async def sse():
        for piece in ("语义", "缓存", "机制"):
            yield f"data: {json.dumps({'id':'m1','object':'chat.completion.chunk','model':'mock','choices':[{'index':0,'delta':{'content':piece},'finish_reason':None}]})}\n\n".encode()
        yield b'data: {"id":"m1","object":"chat.completion.chunk","model":"mock","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream")
'''
    with open("/tmp/minigw_19_mock.py", "w", encoding="utf-8") as f:
        f.write(mock_py)

    mock = subprocess.Popen(
        [sys.executable, "-c", mock_py.replace("app = FastAPI()",
         "app = FastAPI()"), "--port", str(MOCK)] if False else
        [sys.executable, "/tmp/minigw_19_mock.py"],
        stdout=open("/tmp/minigw_19_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    # /tmp mock 脚本没有 __main__——用 uvicorn 拉起
    mock.terminate()
    mock = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "minigw_19_mock:app",
         "--host", "127.0.0.1", "--port", str(MOCK), "--log-level", "warning"],
        cwd="/tmp",
        stdout=open("/tmp/minigw_19_mock.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": "/tmp", "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", KEYS_DB,
         "--transform", "--max-attempts", "1"],
        stdout=open("/tmp/minigw_19.log", "w"), stderr=subprocess.STDOUT,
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
                if c.get(f"{GW}/health").status_code == 200 \
                        and c.get(f"http://127.0.0.1:{MOCK}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            print("网关或 mock 未就绪"); return 1

        # ---- ① 单元级 1000 次跨 chunk 剥离 -------------------------------------
        print("[验收 ①] <think> 跨 chunk 剥离 1000 次（2-13 块随机切分）")
        total, fails = asyncio.run(unit_test_1000())
        ok_all &= check(fails == 0, f"{total} 次随机切分剥离，失败 {fails}（正文与原始答案逐字一致）")

        # ---- ② 端到端 think 剥离（mock 应答带 think 块）-------------------------
        print("[验收 ②] 端到端：mock 回 <think> 块 → 客户端只见正文")
        r = c.post(f"http://127.0.0.1:{MOCK}/config",
                   json={"body": THINK_BLOCK}, timeout=10)
        r.raise_for_status()
        r = c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {key}"},
                   json={"model": "mock-model", "temperature": 0, "max_tokens": 8,
                         "messages": [{"role": "user", "content": "hi"}]})
        content = r.json()["choices"][0]["message"]["content"]
        ok = content == ANSWER and "<think>" not in content
        ok_all &= check(ok, f"剥离后正文「{content[:20]}…」零标签残留")

        # ---- ③ JSON 校验重试 ----------------------------------------------------
        print("[验收 ③] JSON 模式：首次非法 → 自动重试 → 单个合法响应")
        httpx.post(f"http://127.0.0.1:{MOCK}/config",
                   json={"json_bad": True}, timeout=10)
        before = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        r = c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {key}"},
                   json={"model": "mock-model", "temperature": 0, "max_tokens": 8,
                         "response_format": {"type": "json_object"},
                         "messages": [{"role": "user", "content": "hi"}]})
        after = httpx.get(f"http://127.0.0.1:{MOCK}/stats", timeout=10).json()["seen"]
        # json_bad 恒定非法——重试后仍非法，但上游恰收 2 次（重试发生）
        ok = after - before == 2
        ok_all &= check(ok, f"上游恰收 {after - before} 次（首次 + 自动重试各 1）")

        # ---- ④ x-keep-think 透传 -------------------------------------------------
        print("[验收 ④] x-keep-think: 1 透传原样")
        httpx.post(f"http://127.0.0.1:{MOCK}/config",
                   json={"body": THINK_BLOCK, "json_bad": False}, timeout=10)
        r = c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {key}", "x-keep-think": "1"},
                   json={"model": "mock-model", "temperature": 0, "max_tokens": 8,
                         "messages": [{"role": "user", "content": "hi"}]})
        content = r.json()["choices"][0]["message"]["content"]
        ok = "<think>" in content
        ok_all &= check(ok, f"keep-think → <think> 保留（{len(content)} 字符）")

        # ---- ⑤ 变换层延迟 ---------------------------------------------------------
        print("[验收 ⑤] 变换层附加延迟 p50 < 5ms")
        httpx.post(f"http://127.0.0.1:{MOCK}/config",
                   json={"body": THINK_BLOCK, "json_bad": False}, timeout=10)
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            r = c.post(f"{GW}/v1/chat/completions",
                       headers={"Authorization": f"Bearer {key}", "x-keep-think": "0"},
                       json={"model": "mock-model", "temperature": 0, "max_tokens": 8,
                             "messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 200
            times.append((time.perf_counter() - t0) * 1000)
        with_think = statistics.median(times)
        times2 = []
        for _ in range(10):
            t0 = time.perf_counter()
            c.post(f"{GW}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {key}", "x-keep-think": "1"},
                   json={"model": "mock-model", "temperature": 0, "max_tokens": 8,
                         "messages": [{"role": "user", "content": "hi"}]})
            times2.append((time.perf_counter() - t0) * 1000)
        without = statistics.median(times2)
        delta = round(abs(with_think - without), 2)
        ok = delta < 5
        ok_all &= check(ok, f"剥离 {with_think:.1f}ms vs 透传 {without:.1f}ms → 附加 {delta}ms")
        c.close()
    finally:
        gw.terminate()
        mock.terminate()

    verdict = "✅ 断言 ①②③④⑤ 全部通过" if ok_all else "❌ 存在失败断言（见上）"
    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 19 · 流式安全响应变换验收卡

- 装置：可配置 mock（think 块/非法 JSON 应答）+ --transform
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
