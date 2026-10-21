"""实验 15 主程序：AsyncEngine + OpenAI 兼容服务的端到端验收。

前置：api_server 已由 async_api.sh 在后台拉起（本 lab 只做 HTTP 客户端）。

验收：
  ① openai SDK 4 路并发流式请求全部成功且内容非空（ThreadPool 并发）
  ② 同一 prompt：流式拼接文本 == 非流式文本（贪心确定性的严格口径）
  ③ curl SSE 裸协议：data: 行可解析、以 [DONE] 结尾
  ④ 并发收益：4 路并发总耗时 < 4 × 单路耗时（批处理收益，阈值 <75%）

用法：python async_api_lab.py --base-url http://127.0.0.1:8321 --out <报告.md>
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

PROMPTS = [
    "用一句话介绍你自己",
    "什么是 KV cache？",
    "解释一下 TTFT。",
    "温度参数的作用？",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8321")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=48)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    ok_all = True
    L = ["# engine 15 · AsyncEngine + OpenAI 兼容服务报告（4 路并发 · 流式/非流式）\n",
         f"- 服务：{base} · Qwen3-0.6B bf16 · 贪心解码（采样参数被接受但忽略）\n"]

    client = OpenAI(base_url=f"{base}/v1", api_key="minivll")

    def stream_once(prompt: str) -> str:
        chunks = client.chat.completions.create(
            model="Qwen3-0.6B",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=args.max_tokens, stream=True)
        parts = []
        for chunk in chunks:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)
        return "".join(parts)

    def nonstream_once(prompt: str) -> str:
        r = client.chat.completions.create(
            model="Qwen3-0.6B",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=args.max_tokens, stream=False)
        return r.choices[0].message.content

    # ---------- 验收 ①：4 路并发流式 ----------
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        stream_texts = list(ex.map(stream_once, PROMPTS))
    conc_s = time.perf_counter() - t0
    nonempty = sum(1 for t in stream_texts if t.strip())
    conc_ok = nonempty == len(PROMPTS)
    ok_all &= conc_ok
    L += ["## 验收 ①：openai SDK 4 路并发流式", "",
          f"- 4 路全部成功且内容非空：{nonempty}/4，{'✅' if conc_ok else '❌'}"
          f"（并发总耗时 {conc_s:.1f} s）",
          f"- 示例回答：「{stream_texts[0][:48]}…」\n"]

    # ---------- 验收 ②：流式管线无损（SSE 拼接 == 引擎生成的 token 解码） ----------
    # 独占口径下做严格断言；并发批组成变化 → bf16 近平局翻转（exp07 口径）
    agree = 0
    for p in PROMPTS[:4]:
        s_text = stream_once(p)                 # 此刻服务空闲，单请求独占
        n_text = nonstream_once(p)
        agree += int(s_text == n_text)
    agree_ok = agree == len(PROMPTS)
    ok_all &= agree_ok
    L += ["## 验收 ②：流式拼接 == 非流式文本（服务空闲，独占贪心口径）", "",
          f"- 4 条 prompt 逐一对照（串行、独占）：{agree}/4 完全一致，{'✅' if agree_ok else '❌'}",
          "- 两路都是单请求独占贪心，任何不一致都意味着流式管线丢/错 token；"
          "并发时批组成随到达顺序变化 → bf16 近平局翻转（exp07 口径），该场景见 ④",
          ""]

    # ---------- 验收 ③：curl SSE 裸协议 ----------
    payload = json.dumps({"model": "Qwen3-0.6B", "stream": True,
                          "messages": [{"role": "user", "content": PROMPTS[0]}],
                          "max_tokens": args.max_tokens})
    raw = subprocess.run(
        ["curl", "-N", "-s", "-X", "POST", f"{base}/v1/chat/completions",
         "-H", "Content-Type: application/json", "-d", payload],
        capture_output=True, text=True, timeout=300).stdout
    lines = [x for x in raw.splitlines() if x.startswith("data: ")]
    done = any(x == "data: [DONE]" for x in lines)
    deltas = 0
    for x in lines:
        if x == "data: [DONE]":
            continue
        obj = json.loads(x[len("data: "):])
        if obj["choices"][0]["delta"].get("content"):
            deltas += 1
    curl_ok = done and deltas > 0
    ok_all &= curl_ok
    L += ["## 验收 ③：curl SSE 裸协议", "",
          f"- data: 行 {len(lines)} 条（含内容 delta {deltas} 条）、[DONE] 收尾："
          f"{'✅' if curl_ok else '❌'}\n"]

    # ---------- 验收 ④：并发收益 ----------
    def serial4():
        return [nonstream_once(p) for p in PROMPTS]
    t0 = time.perf_counter()
    serial4()
    serial_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(nonstream_once, PROMPTS))
    batch4_s = time.perf_counter() - t0
    ratio = batch4_s / serial_s
    thru_ok = ratio < 0.75
    ok_all &= thru_ok
    L += ["## 验收 ④：并发收益（4 路非流式总耗时）", "",
          f"| 方式 | 总耗时 | 相对串行 |",
          f"|:---|---:|---:|",
          f"| 串行 4 次 | {serial_s:.1f} s | 100% |",
          f"| 并发 4 路（批处理） | {batch4_s:.1f} s | **{ratio * 100:.0f}%** |",
          "",
          f"- 阈值 <75%（批吞吐 ≥1.3×）：{'✅ 达标' if thru_ok else '❌ 未达标'}"
          "（收益来自 ModelRunner 批 decode：权重读取一次服务 4 请求）\n"]

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- 引擎与协议分层：AsyncEngine 只产 token 流（调度+批前向），"
          "api_server 只做协议转换（OpenAI JSON/SSE）——采样器接入与"
          "多模型管理属于后续工程。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[async_api_lab] 报告已写入 {args.out}")
    print(f"[async_api_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
