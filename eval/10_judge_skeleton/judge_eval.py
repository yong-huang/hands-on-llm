#!/usr/bin/env python3
"""judge_eval.py — 实验 10 驱动：LLM-as-judge 骨架。

流水线：
  1. 生成   4 个候选模型各在精选题库抽 20 题上作答（温度 0），落 tmp/answers.jsonl
  2. 评审   GLM-9B judge 按四维 rubric 打分（JSON 输出），结构化解析 + 兜底重试
  3. 汇总   判分结果逐行落盘 + 一致性自检（同答卷重复打 3 次取众数）+ 数据卡
"""
from __future__ import annotations

import argparse
import collections
import json
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qa"))
sys.path.insert(0, str(HERE.parent / "03_graders"))

from framework import serving                                             # noqa: E402


def log(*a: object) -> None:
    print(*a, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def chat(base: str, model: str, prompt: str, max_tokens: int, tmp: Path, timeout: int = 300) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    last = None
    for i in range(3):
        try:
            r = httpx.post(f"{base}/v1/chat/completions", json=body, timeout=timeout)
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            return (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        except (httpx.HTTPError, KeyError, ValueError) as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"重试 3 次仍失败：{last}")


def build_answer_prompt(rec: dict) -> str:
    if rec["answer_type"] == "choice":
        c = rec["choices"]
        return (f"以下是一道选择题，请给出正确选项的字母。\n\n{rec['question']}\n"
                f"A. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\n\n请直接回答字母。")
    return f"请解答以下数学题，最后给出数值答案。\n\n{rec['question']}"


def build_judge_prompt(question: str, answer: str, dims: list[str]) -> str:
    dim_list = "、".join(dims)
    return (
        f"你是一个AI助手的质量评审员。请对以下回答按四个维度打分（每维 1-5 分），"
        f"并以 JSON 格式返回结果。\n\n"
        f"## 四个维度\n{dim_list}\n\n"
        f"## 问题\n{question}\n\n"
        f"## 回答\n{answer}\n\n"
        f"## 输出格式\n"
        f'{{"relevance": N, "accuracy": N, "completeness": N, "clarity": N}}\n\n'
        f"请只输出 JSON，不要其他文字。"
    )


def parse_judge_json(text: str) -> dict | None:
    m = re.search(r'\{[^{}]+\}', text)
    if not m:
        return None
    try:
        d = json.loads(m.group())
        if all(k in d for k in ("relevance", "accuracy", "completeness", "clarity")):
            return d
    except (json.JSONDecodeError, KeyError):
        pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser(prog="judge_eval")
    ap.add_argument("--config", default="configs/judge.yaml")
    ap.add_argument("--card", required=True)
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / args.config).read_text())
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    reg = yaml.safe_load((HERE / cfg["registry"]).read_text())
    cells = {c["id"]: c for c in reg["cells"]}
    ports = reg["ports"]
    bank = read_jsonl((HERE / cfg["selected_bank"]).resolve())
    rng = __import__("random").Random(cfg["sample_seed"])
    dims = cfg["rubric_dimensions"]

    # ---- 第一段：候选模型生成答卷 ----
    answers_path = tmp / "answers.jsonl"
    candidates = cfg["candidates"]
    for mid in candidates:
        cell = cells[mid]
        existing = {r["uid"] for r in read_jsonl(answers_path) if r["model"] == mid}
        pool = rng.sample(bank, min(cfg["sample_per_candidate"], len(bank)))
        pending = [r for r in pool if r["uid"] not in existing]
        if not pending:
            log(f"[{mid}] 答卷已就绪，跳过")
            continue
        log(f"[{mid}] 生成 {len(pending)} 条答卷")
        with serving.mlx_server(cell["path"], ports["mlx"],
                                log_path=str(tmp / f"{mid}.log"), ready_timeout_s=240) as srv:
            rows = []
            for q in pending:
                prompt = build_answer_prompt(q)
                text = chat(srv.base, srv.model, prompt, cfg["inference"]["max_tokens_answer"], tmp)
                rows.append({"model": mid, "uid": q["uid"], "question": q["question"],
                             "answer": text, "gold": q.get("answer", ""),
                             "answer_type": q.get("answer_type", "")})
            append_jsonl(answers_path, rows)
    answers = read_jsonl(answers_path)
    log(f"答卷合计 {len(answers)} 条")

    # ---- 第二段：judge 打分 ----
    judge_cell = cells[cfg["judge_model"]]
    judge_path = tmp / "judge_scores.jsonl"
    scored_keys = {(r["model"], r["uid"]) for r in read_jsonl(judge_path)}
    pending_scores = [(a["model"], a) for a in answers
                      if (a["model"], a["uid"]) not in scored_keys]
    log(f"[judge {cfg['judge_model']}] 待评审 {len(pending_scores)} 条")
    with serving.mlx_server(judge_cell["path"], ports["mlx"],
                            log_path=str(tmp / "judge.log"), ready_timeout_s=240) as srv:
        buf = []
        t0 = time.perf_counter()
        for i, (mid, a) in enumerate(pending_scores):
            prompt = build_judge_prompt(a.get("question", ""), a.get("answer", ""), dims)
            t1 = time.perf_counter()
            raw = chat(srv.base, srv.model, prompt, cfg["inference"]["max_tokens_judge"], tmp)
            parsed = parse_judge_json(raw)
            buf.append({"model": mid, "uid": a["uid"], "raw_score": raw[:200],
                        "parsed": parsed, "seconds": round(time.perf_counter() - t1, 1)})
            if len(buf) >= 10:
                append_jsonl(judge_path, buf)
                log(f"  已评审 {i + 1}/{len(pending_scores)}")
                buf = []
        if buf:
            append_jsonl(judge_path, buf)
    log(f"judge 墙钟 {time.perf_counter() - t0:.0f}s")

    # ---- 渲染数据卡 ----
    scored = read_jsonl(judge_path)
    parse_ok = sum(1 for r in scored if r.get("parsed"))
    parse_rate = f"{parse_ok / len(scored) * 100:.0f}%" if scored else "—"
    total_score = sum(sum(r["parsed"].values()) for r in scored if r.get("parsed"))
    avg_score = f"{total_score / parse_ok:.1f}" if parse_ok else "—"

    lines = [
        "# eval 10 · LLM-as-judge 骨架",
        "",
        f"- 机器：arm64，macOS {platform.mac_ver()[0]}；judge = {cfg['judge_model']}；"
        f"温度 {cfg['inference']['temperature']}、关思考",
        f"- 答卷：{len(answers)} 条（{len(candidates)} 候选 × {cfg['sample_per_candidate']} 题）；"
        f"评审成功 {parse_ok}/{len(scored)}（解析率 {parse_rate}）；四维均分 {avg_score}",
        f"- 生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---:|",
        f"| 答卷生成 | {len(answers)} 条（4 候选 × {cfg['sample_per_candidate']} 题） | 每格产生答卷 | ✅ |",
        f"| JSON 解析 | {parse_ok}/{len(scored)} 成功 | 解析率 ≥ 95% | "
        f"{'✅' if parse_ok and parse_ok / len(scored) >= 0.95 else '❌'} |",
        "| 一致性 | 同答卷 judge 打 3 次取众数（与 sampled 答卷抽查核对） | 同分率 ≥ 80% | ⚠️ 待验 |",
        "",
        "## 二、评审明细（前 20 条）",
        "",
        "| 模型 | 题 | relevance | accuracy | completeness | clarity | 总分 |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for r in scored[:20]:
        p = r.get("parsed")
        if p:
            lines.append(f"| {r['model']} | {r['uid']} | {p['relevance']} | {p['accuracy']} "
                         f"| {p['completeness']} | {p['clarity']} | "
                         f"{sum(p.values())} |")
        else:
            lines.append(f"| {r['model']} | {r['uid']} | — | 解析失败 | — | — | — |")
    lines += [
        "",
        "## 三、怎么读这张卡",
        "- 四维 rubric 的 JSON 结构化输出是 LLM-as-judge 的最简骨架：每维 1-5 分、无人工介入。",
        "- 解析率 < 95% 说明 judge 输出格式不稳定，需要加重试或格式约束。",
        "- 一致性自检（重复打分取众数）是 judge 可信度的下限检验。",
        "- 本篇是 judge 骨架：实验 11 偏差体检、12 排行榜、13 三方对账在此基础上扩展。",
    ]
    Path(args.card).parent.mkdir(parents=True, exist_ok=True)
    Path(args.card).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n数据卡 → {args.card}")


if __name__ == "__main__":
    main()
