#!/usr/bin/env python
"""gateway 02 验收：三供应商统一 schema / finish 对齐 / 三故障归一化 + 结果卡。

断言：
  ① 3 供应商 × 10 条中英请求经网关返回统一 OpenAI schema（pydantic 全过、内容非空）
  ② 同一 prompt（temp=0 / max_tokens=600）三供应商 finish_reason 全为 stop
  ③ 三故障 → 统一 error 信封 + 正确状态映射：
       未知模型（默认路由 ollama 404） → 404 model_not_found
       错误端口（provider 指向无进程端口） → 502 upstream_connect_error
       半截流（原始套接字上游断在中途） → 502 upstream_truncated
  ④ 附加：每供应商 流式拼接 == 非流式（temp=0）——翻译正确性的双向验证

用法::

    providers_translate_lab.py --gateway http://127.0.0.1:8000 \
        --gateway-bad http://127.0.0.1:8002 \
        --out ../../results/gateway_02_providers_card.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import httpx

GATEWAY_ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, GATEWAY_ROOT)  # gateway/（导入 minigw.sse 与统一 schema）

from minigw.providers.base import UnifiedChatResponse, UnifiedError  # noqa: E402
from minigw.sse import SSEDecoder  # noqa: E402

MODELS = ["qwen3:4b", "qwen3-4b-gguf", "qwen3-4b-mlx"]
MODEL_LABEL = {"qwen3:4b": "ollama(qwen3:4b 思考)",
               "qwen3-4b-gguf": "llama.cpp(Instruct GGUF)",
               "qwen3-4b-mlx": "mlx(Instruct 4bit)"}

PROMPTS_10 = [  # 5 中 5 英，短事实型
    "用一句话解释什么是负载均衡。",
    "用一句话解释什么是熔断器。",
    "用一句话解释什么是限流。",
    "用一句话解释什么是反向代理。",
    "用一句话解释什么是语义缓存。",
    "Explain load balancing in one sentence.",
    "Explain a circuit breaker in one sentence.",
    "Explain rate limiting in one sentence.",
    "Explain a reverse proxy in one sentence.",
    "Explain semantic caching in one sentence.",
]
PROMPT_COMMON = "用一句话解释什么是负载均衡。"
MAX_TOKENS_COMMON = 2048  # 思考模型（ollama qwen3:4b）跑完思考 + 作答实测需 ~1250 token


async def chat(client: httpx.AsyncClient, base: str, model: str, prompt: str,
               max_tokens: int = 600) -> dict:
    r = await client.post(f"{base}/v1/chat/completions", json={
        "model": model, "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}]})
    return {"status": r.status_code, "json": _safe_json(r), "headers": r.headers}


async def chat_stream_text(client: httpx.AsyncClient, base: str, model: str,
                           prompt: str, max_tokens: int = 600) -> tuple[str, int]:
    parts: list[str] = []
    n = 0
    async with client.stream("POST", f"{base}/v1/chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "messages": [{"role": "user", "content": prompt}]}) as r:
        if r.status_code != 200:
            return "", 0
        dec = SSEDecoder()
        done = False
        async for raw in r.aiter_bytes():
            for ev in dec.feed(raw):
                n += 1
                if ev["data"] == "[DONE]":
                    done = True
                    break
                delta = json.loads(ev["data"])["choices"][0].get("delta") or {}
                if delta.get("content"):
                    parts.append(delta["content"])
                if delta.get("reasoning"):
                    parts.append(delta["reasoning"])
            if done:
                break
    return "".join(parts), n


def _safe_json(r: httpx.Response) -> dict:
    try:
        return r.json()
    except (json.JSONDecodeError, ValueError):
        return {}


class Truncator:
    """原始套接字上游：收到请求就回半截 HTTP 响应再断开（模拟半截流故障）。"""

    def __init__(self, port: int):
        self.port = port
        self._server: asyncio.Server | None = None

    async def _handle(self, reader: asyncio.StreamReader,
                      writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
        except asyncio.IncompleteReadError:
            pass
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'
                     b'Content-Length: 500\r\n\r\n{"choices"')
        await writer.drain()
        writer.close()  # 声明 500 字节只发 10 字节就断——httpx 将抛 RemoteProtocolError

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", self.port)

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://127.0.0.1:8000")
    ap.add_argument("--gateway-bad", default="http://127.0.0.1:8002",
                    help="故障注入网关（llamacpp→死端口、mlx→半截流 fixture）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    checks: list[str] = []

    def check(ok: bool, label: str) -> bool:
        checks.append(("✅" if ok else "❌") + " " + label)
        print(f"  {'✅' if ok else '❌'} {label}")
        return ok

    # 死端口预检：故障③依赖「连接拒绝」，若端口被占用则该断言失去意义
    try:
        dead = await asyncio.get_event_loop().create_connection(
            lambda: asyncio.Protocol(), "127.0.0.1", 8999)
        dead.transport.close()
        print("  ❌ 预检失败：8999 端口有进程在听，换一个真死端口再跑")
        return 1
    except (ConnectionRefusedError, OSError):
        pass  # 预期：连接被拒

    trunc = Truncator(8091)
    await trunc.start()

    ok_all = True
    # trust_env=False：同理，客户端连本机网关也不走系统代理
    async with httpx.AsyncClient(timeout=300.0, trust_env=False) as c:
        # ---- ① 三供应商 × 10 提示词：统一 schema（pydantic）+ 内容非空 --------
        print("[验收 ①] 3 供应商 × 10 条中英请求：统一 OpenAI schema")
        for model in MODELS:
            oks = []
            for prompt in PROMPTS_10:
                r = await chat(c, args.gateway, model, prompt)
                ok = r["status"] == 200
                if ok:
                    try:
                        unified = UnifiedChatResponse.model_validate(r["json"])
                        ok = (unified.choices[0].message.content.strip() != ""
                              or (unified.choices[0].message.reasoning or "").strip() != "")
                    except Exception as exc:  # noqa: BLE001
                        ok = False
                        print(f"      schema 失败: {exc}")
                oks.append(ok)
            n_pass = sum(oks)
            ok_all &= check(n_pass == 10,
                            f"{MODEL_LABEL[model]}: 10/10 schema+非空（{n_pass}/10 过）")

        # ---- ② 同一 prompt：三供应商 finish_reason 全为 stop -------------------
        print("[验收 ②] 同一 prompt（temp=0）三供应商 finish_reason 全为 stop")
        finishes = {}
        for model in MODELS:
            r = await chat(c, args.gateway, model, PROMPT_COMMON, MAX_TOKENS_COMMON)
            fin = (r["json"].get("choices") or [{}])[0].get("finish_reason")
            finishes[model] = fin
        ok_all &= check(all(f == "stop" for f in finishes.values()),
                        "三供应商 finish_reason = " +
                        str({MODEL_LABEL[m]: f for m, f in finishes.items()}))

        # ---- ③ 三故障注入 → 统一 error 信封 + 状态映射 --------------------------
        print("[验收 ③] 三种上游故障的错误归一化")
        r = await chat(c, args.gateway, "no-such-model-xyz", "hi")
        try:
            err = UnifiedError.model_validate(r["json"]["error"])
            ok = r["status"] == 404 and err.code == "model_not_found"
        except Exception:  # noqa: BLE001
            ok = False
        ok_all &= check(ok, f"未知模型 → {r['status']} model_not_found（默认路由 ollama 404 归一化）")

        r = await chat(c, args.gateway_bad, "qwen3-4b-gguf", "hi")
        try:
            err = UnifiedError.model_validate(r["json"]["error"])
            ok = r["status"] == 502 and err.code == "upstream_connect_error"
        except Exception:  # noqa: BLE001
            ok = False
        ok_all &= check(ok, f"错误端口 → {r['status']} upstream_connect_error")

        r = await chat(c, args.gateway_bad, "qwen3-4b-mlx", "hi")
        try:
            err = UnifiedError.model_validate(r["json"]["error"])
            ok = r["status"] == 502 and err.code == "upstream_truncated"
        except Exception:  # noqa: BLE001
            ok = False
        ok_all &= check(ok, f"半截流 → {r['status']} upstream_truncated")

        # ---- ④ 每供应商：流式拼接 == 非流式（翻译正确性双向验证）----------------
        print("[验收 ④] 每供应商 流式拼接 == 非流式（temp=0）")
        for model in MODELS:
            r = await chat(c, args.gateway, model, PROMPT_COMMON, MAX_TOKENS_COMMON)
            unified = UnifiedChatResponse.model_validate(r["json"])
            msg = unified.choices[0].message
            non_stream = (msg.reasoning or "") + msg.content
            text, n = await chat_stream_text(c, args.gateway, model, PROMPT_COMMON, MAX_TOKENS_COMMON)
            ok = bool(text) and text == non_stream
            ok_all &= check(ok, f"{MODEL_LABEL[model]}: 流式 {n} 事件拼接一致（{len(text)} 字符）")

    await trunc.stop()

    verdict = "✅ 断言 ①②③ 全部通过" + ("（含附加 ④）" if ok_all else "") \
        if ok_all else "❌ 存在失败断言（见上）"

    if args.out:
        rows = "\n".join(f"- {c}" for c in checks)
        card = f"""# gateway 02 · 三供应商协议翻译验收卡（统一 schema · finish 对齐 · 错误归一化）

- 网关：{args.gateway}（minigw 0.2.0，三条路由）+ 故障网关 {args.gateway_bad}
- 上游：ollama :11434（qwen3:4b 思考）· llama-server :8081（Instruct GGUF）· mlx_lm.server :8082（Instruct 4bit）
- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}

## 验收 ①：三供应商 × 10 条中英请求 → 统一 OpenAI schema（pydantic 全过）

{rows}

## 验收 ②：同一 prompt（temp=0 / max_tokens=2048）三供应商 finish_reason 全为 stop

（明细见上方 ② 行的输出字典；思考模型靠预算跑完思考后自然 stop）

## 验收 ③：三种上游故障 → 统一 error 信封 + 状态映射

- 未知模型 → 404 model_not_found；错误端口 → 502 upstream_connect_error；半截流 → 502 upstream_truncated

## 验收 ④（附加）：每供应商 流式拼接 == 非流式（temp=0）

（明细见上方 ④ 行；ollama NDJSON / llama.cpp SSE / mlx SSE+keepalive 三种上游流式
形态都被翻译成统一 OpenAI chunk 流）

## 结论

{verdict}
"""
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(card)
        print(f"结果卡: {args.out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
