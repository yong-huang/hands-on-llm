#!/usr/bin/env python
"""gateway 01 验收：断言 ①②③（透传 / 流式一致性 / Request-Id）+ 结果卡落盘。

④（k6 附加延迟）由 proxy_skeleton.sh 跑完 k6 后追加到同一张卡。

思考模型说明：默认模型 qwen3:4b 是思考模型，ollama 0.40+ 会把思考文本放进
`reasoning` 字段、正文放 `content`——OpenAI 兼容端点无法关闭思考（think:false
被忽略），所以本验收比较「reasoning + content 合并文本」，对非思考模型
（reasoning 为空）自动退化为纯 content 比较，天然模型无关。

用法::

    proxy_skeleton_lab.py --gateway http://127.0.0.1:8000 \
        --upstream http://127.0.0.1:11434 --model qwen3:4b \
        --out ../../results/gateway_01_proxy_card.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import httpx

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # gateway/（导入 minigw.sse）
from minigw.sse import SSEDecoder  # noqa: E402

PROMPT = "用一句话解释什么是反向代理。"
MAX_TOKENS = 600  # 思考模型要用几百 token 思考，太小则正文为空（finish=length）


def payload(model: str, stream: bool) -> dict:
    return {"model": model, "temperature": 0, "max_tokens": MAX_TOKENS,
            "stream": stream,
            "messages": [{"role": "user", "content": PROMPT}]}


def chat_non_stream(client: httpx.Client, base: str, model: str):
    """返回 (响应, 合并文本, 正文, 思考)。合并 = reasoning + content（模型无关口径）。"""
    r = client.post(f"{base}/v1/chat/completions", json=payload(model, False))
    if r.status_code != 200:
        return r, "", "", ""
    m = r.json()["choices"][0]["message"]
    content = m.get("content") or ""
    reasoning = m.get("reasoning") or ""
    return r, reasoning + content, content, reasoning


def chat_stream(client: httpx.Client, base: str, model: str):
    """读 SSE 流。[DONE] 是 OpenAI 事实标准收尾，协议解析交给 minigw.sse。"""
    events = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    with client.stream("POST", f"{base}/v1/chat/completions",
                       json=payload(model, True)) as r:
        if r.status_code != 200:
            return r, "", "", "", 0
        dec = SSEDecoder()
        done = False
        for chunk in r.iter_bytes():
            for ev in dec.feed(chunk):
                events += 1
                if ev["data"] == "[DONE]":
                    done = True
                    break
                data = json.loads(ev["data"])
                if "error" in data:  # 流内错误事件
                    reasoning_parts.append("[ERROR]")
                    continue
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning"):
                    reasoning_parts.append(delta["reasoning"])
            if done:
                break
        if not done:
            for ev in dec.flush():
                events += 1
    content, reasoning = "".join(content_parts), "".join(reasoning_parts)
    return r, reasoning + content, content, reasoning, events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://127.0.0.1:8000")
    ap.add_argument("--upstream", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    checks: list[tuple[bool, str]] = []

    def check(ok: bool, label: str, detail: str = "") -> bool:
        checks.append((ok, label))
        print(f"  {'✅' if ok else '❌'} {label}{('：' + detail) if detail else ''}")
        return ok

    with httpx.Client(timeout=300.0) as c:
        # ---- ① 非流式透传 ---------------------------------------------------
        print("[验收 ①] 非流式透传：200 + 回答非空")
        r1, full1, content1, reasoning1 = chat_non_stream(c, args.gateway, args.model)
        check(r1.status_code == 200, "非流式经网关返回 200",
              f"status={r1.status_code}")
        check(bool(full1.strip()), "回答非空（reasoning+content 合并口径）",
              f"「{(content1 or reasoning1)[:24]}…」")
        check("x-request-id" in r1.headers and r1.headers["x-request-id"].startswith("gw-"),
              "响应带 gw- 前缀的 X-Request-Id",
              f"rid={r1.headers.get('x-request-id', '缺')}")

        # ---- ② 流式拼接 == 非流式（temp=0 贪心确定性）-------------------------
        print("[验收 ②] 流式拼接 vs 非流式（temp=0 逐字符一致）")
        r2, full2, content2, _r2s, n_events = chat_stream(c, args.gateway, args.model)
        check(r2.status_code == 200, "流式经网关返回 200", f"status={r2.status_code}")
        both_nonempty = bool(full1.strip()) and bool(full2.strip())
        check(both_nonempty, "两侧文本均非空（防空串恒等的假一致）",
              f"非流式 {len(full1)} 字 / 流式 {len(full2)} 字")
        same = both_nonempty and full2 == full1
        check(same, "流式拼接与非流式逐字符一致",
              "" if same else f"流式={full2[:30]!r} 非流式={full1[:30]!r}")
        check(n_events > 1, "SSE 事件数 > 1（确实是流）", f"{n_events} 个事件")

        # ---- ③ X-Request-Id 唯一 --------------------------------------------
        print("[验收 ③] X-Request-Id 每请求唯一")
        ids = [r1.headers.get("x-request-id"), r2.headers.get("x-request-id")]
        for _ in range(2):
            rr, _f, _c, _r = chat_non_stream(c, args.gateway, args.model)
            ids.append(rr.headers.get("x-request-id"))
        check(all(i for i in ids) and len(set(ids)) == len(ids),
              "4 次请求 Request-Id 全部存在且互不相同",
              f"{len(set(i for i in ids if i))}/{len(ids)} 唯一")

        # 对照：直连上游没有这个头（头是网关加的，不是上游的）
        r_up, _f, _c, _r = chat_non_stream(c, args.upstream, args.model)
        check("x-request-id" not in r_up.headers,
              "对照：直连上游响应无 X-Request-Id（证明头由网关注入）")

    ok_all = all(ok for ok, _ in checks)
    verdict = "✅ 断言 ①②③ 全部通过" if ok_all else "❌ 存在失败断言（见上）"

    if args.out:
        preview = (content1.strip() or ("（思考）" + reasoning1.strip()))[:40]
        rows = "\n".join(f"  - {'✅' if ok else '❌'} {label}" for ok, label in checks)
        card = f"""# gateway 01 · 反向代理骨架验收卡（透传 · 流式 · Request-Id）

- 网关：{args.gateway}（minigw 0.1.0 proxy 骨架）
- 上游：{args.upstream} · 模型 {args.model}
- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}
- 提示词：{PROMPT!r}（temp=0 / max_tokens={MAX_TOKENS}）

## 验收 ①：非流式透传

- 状态码 200 + 回答非空：{'✅' if checks[0][0] and checks[1][0] else '❌'}
- 回答节选：「{preview}…」

## 验收 ②：流式拼接 == 非流式（temp=0 逐字符一致）

- 逐字符一致：{'✅' if same else '❌'}（{n_events} 个 SSE 事件拼出 {len(full2)} 字符，
  含思考 {len(_r2s)} 字——qwen3 是思考模型，思考在 reasoning 字段，网关字节级透传两者）

## 验收 ③：X-Request-Id

- 4 次请求唯一且存在：{'✅' if checks[5][0] else '❌'}；直连上游无此头（头由网关注入）：{'✅' if checks[6][0] else '❌'}
- 样例：{ids[0]}

## 明细

{rows}

## 结论（④ k6 附加延迟由脚本追加于文末）

{verdict}
"""
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(card)
        print(f"结果卡: {args.out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
