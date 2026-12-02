"""bench.py — LLM 推理服务基准工具：流式逐 chunk 打点，算 TTFT / TPOT / ITL / E2E / 吞吐（纯函数库，无命令行）。

口径与 vLLM 的 `vllm bench serve`（vllm/benchmarks/serve.py）一致，打点位置：
  t0        发出请求之前（拿到并发名额之后才计，排队时间不算在请求延迟里）
  首 token  第一个带非空 content / reasoning 的 chunk 到达 —— TTFT = 首 token − t0
  后续每个带文本的 chunk 记一个时间戳，相邻两个的时间差是一个 ITL
  末 token  最后一个带文本的 chunk（只带 finish_reason 的空 chunk 不算）—— E2E = 末 token − t0
  TPOT      = (E2E − TTFT) / (输出 token 数 − 1)，输出 token 数 ≤ 1 的请求不计入 TPOT
  吞吐      整组请求（从发出第一个到全部返回）期间：请求数 / 时长、输出 token 总数 / 时长
输出 token 数：流式响应没有 usage（mlx_lm.server 如此），用分词器对拼好的文本重新分词来数；
非流式响应直接读 usage.completion_tokens，但测不到 TTFT / TPOT。
两种接口都支持（Request.kind）："completion" 走 /v1/completions 原始文本续写（基准默认——数数列表能稳定跑到
max_tokens，对话式 prompt 会提前 EOS，输出长度钉不住）；"chat" 走 /v1/chat/completions。
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field

import httpx
import numpy as np
from framework import localhttp


@dataclass
class Request:
    prompt: str
    prompt_tokens: int
    output_tokens: int              # max_tokens（OSL 上限；模型提前 EOS 时实际输出更短）
    metadata: dict = field(default_factory=dict)   # 透传给请求体的额外字段（mock 的节拍注入等）
    kind: str = "completion"        # "completion" → /v1/completions；"chat" → /v1/chat/completions


@dataclass
class RequestResult:
    t0: float                       # 发出请求的时刻，相对整组开始（秒）
    ttft: float | None = None       # 秒；非流式为 None
    latency: float | None = None    # 秒；E2E
    itls: list[float] = field(default_factory=list)
    output_tokens: int = 0
    prompt_tokens: int | None = None
    finish_reason: str | None = None
    status: int = 200
    stream: bool = True
    text: str = ""                   # 模型输出的全文（质量漂移检测要比对文本）
    error: str | None = None


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def _stat(values: list[float]) -> dict:
    """一个指标的 mean / p50 / p90 / p99（秒）；没有样本时全是 NaN。"""
    fns = (("mean", statistics.mean), ("p50", lambda v: _pct(v, 50)), ("p90", lambda v: _pct(v, 90)), ("p99", lambda v: _pct(v, 99)))
    return {k: (float(f(values)) if values else float("nan")) for k, f in fns}


def aggregate(results: list[RequestResult], duration_s: float) -> dict:
    """一组请求的汇总。"""
    done = [r for r in results if r.error is None and r.status == 200]
    ttft = [r.ttft for r in done if r.ttft is not None]
    tpot = [(r.latency - r.ttft) / (r.output_tokens - 1) for r in done if r.ttft is not None and r.output_tokens > 1]
    itl = [x for r in done for x in r.itls]
    e2e = [r.latency for r in done if r.latency is not None]
    out_sum = sum(r.output_tokens for r in done)
    errs: dict[str, int] = {}
    for r in results:
        if r.error is not None or r.status != 200:
            # 网络层异常（连接被拒 / 超时）不该顶着 HTTP 200 的名头——异常单独归一类
            if r.status == -1:                       # 网络层异常：连接被拒 / 超时，没拿到 HTTP 状态
                key = f"异常 {r.error}"
            else:
                key = f"HTTP {r.status}: {r.error}" if r.error else f"HTTP {r.status}"
            errs[key] = errs.get(key, 0) + 1
    return {"completed": len(done), "total": len(results), "duration_s": duration_s, "output_tokens_sum": out_sum, "errors": errs,
            "output_tokens_mean": out_sum / len(done) if done else float("nan"),
            "finished_by_length": sum(1 for r in done if r.finish_reason == "length"),
            "ttft": _stat(ttft), "tpot": _stat(tpot), "itl": _stat(itl), "e2e": _stat(e2e),
            "request_throughput": len(done) / duration_s if duration_s > 0 else float("nan"),
            "output_throughput": out_sum / duration_s if duration_s > 0 else float("nan")}


def _body(model: str, req: Request, stream: bool, body_extra: dict) -> dict:
    if req.kind == "completion":
        return {"model": model, "prompt": req.prompt, "max_tokens": req.output_tokens, "temperature": 0, "stream": stream,
                **body_extra, **req.metadata}
    return {"model": model, "messages": [{"role": "user", "content": req.prompt}], "max_tokens": req.output_tokens,
            "temperature": 0, "stream": stream, "chat_template_kwargs": {"enable_thinking": False},
            **body_extra, **req.metadata}


def _path(req: Request) -> str:
    return "/v1/completions" if req.kind == "completion" else "/v1/chat/completions"


async def _stream_one(client: httpx.AsyncClient, base: str, model: str, req: Request, body_extra: dict,
                      tokenizer, origin: float) -> RequestResult:
    res = RequestResult(t0=time.perf_counter() - origin)
    try:
        async with client.stream("POST", base + _path(req), json=_body(model, req, True, body_extra)) as r:
            res.status = r.status_code
            if r.status_code != 200:
                res.error = (await r.aread()).decode(errors="replace")[:200]
                return res
            stamps, texts = [], []
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data.strip() == "[DONE]":
                    break
                ch = (json.loads(data).get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                text = delta.get("content") or delta.get("reasoning_content") or ch.get("text") or ""   # chat 用 delta.content，续写接口用 text
                if text:                                  # 只有带文本的 chunk 才算「一个 token 时刻」
                    stamps.append(time.perf_counter() - origin)
                    texts.append(text)
                if ch.get("finish_reason"):
                    res.finish_reason = ch["finish_reason"]
        if stamps:
            res.ttft, res.latency = stamps[0] - res.t0, stamps[-1] - res.t0
            res.itls = [b - a for a, b in zip(stamps, stamps[1:])]
            res.text = "".join(texts)
            res.output_tokens = (len(tokenizer(res.text, add_special_tokens=False).input_ids)
                                 if tokenizer else len(stamps))
    except Exception as exc:  # noqa: BLE001  网络层任何异常都记成失败请求（status=-1：不是 HTTP 状态），不让整组崩掉
        res.status, res.error = -1, f"{type(exc).__name__}: {exc}"[:200]
    return res


async def _plain_one(client: httpx.AsyncClient, base: str, model: str, req: Request, body_extra: dict,
                     tokenizer, origin: float) -> RequestResult:
    res = RequestResult(t0=time.perf_counter() - origin, stream=False)
    try:
        r = await client.post(base + _path(req), json=_body(model, req, False, body_extra))
        res.latency, res.status = (time.perf_counter() - origin) - res.t0, r.status_code
        if r.status_code != 200:
            res.error = r.text[:200]
            return res
        j = r.json()
        res.output_tokens, res.prompt_tokens = j["usage"]["completion_tokens"], j["usage"]["prompt_tokens"]
        res.finish_reason = j["choices"][0].get("finish_reason")
        res.text = j["choices"][0].get("text") or (j["choices"][0].get("message") or {}).get("content") or ""
    except Exception as exc:  # noqa: BLE001
        res.status, res.error = -1, f"{type(exc).__name__}: {exc}"[:200]
    return res


async def run_group(base: str, model: str, requests: list[Request], concurrency: int, tokenizer=None,
                    body_extra: dict | None = None, stream: bool = True) -> tuple[dict, list[RequestResult]]:
    """并发上限 concurrency 的闭环负载：先发完的请求一返回，排队中的下一个立刻发出。返回 (汇总, 逐请求结果)。"""
    if not isinstance(base, str):                 # serving.*_server() 交出来的是 Server 对象，URL 在 .base 里
        raise TypeError("base 必须是 URL 字符串（Server 对象请传 srv.base）")
    sem, body_extra = asyncio.Semaphore(concurrency), body_extra or {}
    origin = time.perf_counter()
    results: list[RequestResult | None] = [None] * len(requests)
    async with localhttp.async_client() as client:               # trust_env=False：回环直连，不进系统代理
        async def worker(i: int, req: Request) -> None:
            async with sem:
                fn = _stream_one if stream else _plain_one
                results[i] = await fn(client, base, model, req, body_extra, tokenizer, origin)
        await asyncio.gather(*(worker(i, r) for i, r in enumerate(requests)))
    out = [r for r in results if r is not None]
    return aggregate(out, time.perf_counter() - origin), out


def build_prompt(tokenizer, isl: int, nonce: int, filler: str, cue_numbers: int = 20) -> tuple[str, int]:
    """造一条恰好 isl 个 token 的原始文本 prompt（续写接口，没有 chat template），返回 (prompt, 实际 token 数)。

    结构：唯一编号 + 填充文本 + 一段数数列表（1…cue_numbers，每行一个）。模型会接着往下数，直到 max_tokens——
    对话式 prompt（「请从 1 数到 N」）会提前 EOS、输出长度钉不住，所以基准走续写。
    开头放唯一编号：mlx_lm.server 有前缀缓存，重复的前缀会让 prefill 被整段跳过，TTFT 就失真了。
    """
    head, cue = f"资料编号：{nonce}。", "\n\n" + "\n".join(str(i) for i in range(1, cue_numbers + 1)) + "\n"
    n = 1
    while len(tokenizer(head + filler * n + cue).input_ids) < isl:      # 先按整句加，直到超过目标
        n += 1
    body = filler * n
    while len(tokenizer(head + body + cue).input_ids) > isl and body:   # 再逐字符裁（只裁填充文本，不动末尾的数数列表）
        body = body[:-1]
    prompt = head + body + cue
    return prompt, len(tokenizer(prompt).input_ids)
