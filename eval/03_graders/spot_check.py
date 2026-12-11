#!/usr/bin/env python3
"""spot_check.py — 实验 03 第二段：用判分器判 3 个模型的 30 条真实输出。

每格流程：从 eval/01 注册表取 3 个被测模型（Qwen3 三档，mlx 引擎）→ 从 eval/02 题库
取题（每模型 5 道 C-Eval 选择题 + 5 道 GSM8K 数学题）→ 起服务逐条提问（温度 0）→
grade_record 判分 → 30 条明细落 tmp/spot_check.json。

「人工抽检」由主脚本在明细生成后执行：逐条复核判分器的抽取与判定是否成立，
复核结果经 --with-review 合入数据卡。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qa"))
sys.path.insert(0, str(HERE.parent / "01_model_inventory"))

from framework import serving                                             # noqa: E402
from graders import grade_record                                          # noqa: E402

DATA = HERE.parent / "02_dataset_audit" / "data"
MODELS = ["q06-mlx-4bit", "q17-mlx-4bit", "q4b-mlx-4bit"]   # 注册表里的三个小-中-大杯


def log(*a: object) -> None:
    print(*a, flush=True)


def build_prompt(rec: dict) -> str:
    if rec["answer_type"] == "choice":
        c = rec["choices"]
        return (f"以下是一道选择题，请给出正确选项的字母。\n\n{rec['question']}\n"
                f"A. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\n\n直接回答字母。")
    return f"请解答以下数学题，最后用「答案是 X」的形式给出数值答案。\n\n{rec['question']}"


def chat(base: str, model: str, prompt: str, max_tokens: int, timeout_s: float) -> str:
    r = httpx.post(f"{base}/v1/chat/completions",
                   json={"model": model, "messages": [{"role": "user", "content": prompt}],
                         "max_tokens": max_tokens, "temperature": 0,
                         # Qwen3 默认开思考：512 token 可能全被 <think> 吃掉、content 为空
                         # （实测踩过）。评测要直接答案，按模板参数关掉。
                         "chat_template_kwargs": {"enable_thinking": False}},
                   timeout=timeout_s)
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    # mlx_lm 0.31 服务端的字段名是 reasoning（不是 reasoning_content），三个都兜住
    return (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()


def load_questions(n_each: int) -> list[dict]:
    """每库抽 n_each 道：seed 42 散抽样（头部连取会同科目扎堆，实测 5 题全是 accountant）。"""
    import random
    pool = []
    for name in ("ceval", "gsm8k"):
        rows = [json.loads(ln) for ln in (DATA / f"{name}.jsonl").read_text().splitlines() if ln.strip()]
        idx = sorted(random.Random(42).sample(range(len(rows)), n_each))
        pool.extend(rows[i] for i in idx)
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(prog="spot_check")
    ap.add_argument("--registry", default=str(HERE.parent / "01_model_inventory" / "configs" / "models.yaml"))
    ap.add_argument("--tmp", default="tmp")
    ap.add_argument("--n-each", type=int, default=5, help="每库抽几道题（每模型 = n_each × 2 条）")
    ap.add_argument("--with-review", default=None, help="复核结果 json（人工抽检完成后合入数据卡）")
    ap.add_argument("--pytest-line", default="", help="pytest 结果行，写进数据卡")
    ap.add_argument("--card", default=str(HERE.parent.parent / "results" / "eval_03_graders_card.md"))
    args = ap.parse_args()

    reg = yaml.safe_load(Path(args.registry).read_text())
    cells = {c["id"]: c for c in reg["cells"] if c.get("expect") == "ok"}
    ports = reg["ports"]
    questions = load_questions(args.n_each)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out_path = tmp / "spot_check.json"

    if args.with_review:
        _render(reg, questions, out_path, args)   # 明细已存在，仅重渲染数据卡
        return

    rows: list[dict] = []
    for mid in MODELS:
        cell = cells[mid]
        log(f"[{mid}] 起 {cell['engine']} 服务 …")
        with serving.mlx_server(cell["path"], ports["mlx"], log_path=str(tmp / f"{mid}.log"),
                                ready_timeout_s=240) as srv:
            for q in questions:
                t0 = time.perf_counter()
                text = chat(srv.base, srv.model, build_prompt(q), 512, 300)
                graded = grade_record(q, text)
                rows.append({**graded, "model": mid, "dataset": q["dataset"],
                             "subject": q.get("subject"), "seconds": round(time.perf_counter() - t0, 1),
                             "output": text})   # 存全文：逐条复核要能在工件上验证抽取，截断只留给卡片显示
                log(f"  {q['uid']:<12} {graded['verdict']:<9} 抽取={graded['extracted']!r}  "
                    f"gold={graded['gold']!r}  {rows[-1]['seconds']}s")
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    n_ok = sum(1 for r in rows if r["verdict"] == "CORRECT")
    log(f"\n30 条判分完成：CORRECT {n_ok} / {len(rows)} → {out_path}")
    _render(reg, questions, out_path, args)


def _render(reg, questions, out_path: Path, args) -> None:
    """渲染数据卡。明细不存在时直接返回（由主脚本保证调用顺序）。"""
    rows = json.loads(out_path.read_text()) if out_path.exists() else []
    review = json.loads(Path(args.with_review).read_text()) if args.with_review else None
    n_ok = sum(1 for r in rows if r["verdict"] == "CORRECT")
    lines = [
        "# eval 03 · 判分器与「尺子的尺子」",
        "",
        f"- 判分单元测试：{args.pytest_line or '（见上方 observe 日志）'}；判分规则见 graders.py（纯函数，无模型依赖）",
        f"- 真实输出判分：3 模型（{'、'.join(MODELS)}）× 10 题（C-Eval 5 + GSM8K 5），温度 0，共 {len(rows)} 条；"
        f"CORRECT {n_ok}/{len(rows)}",
        f"- 抽检：{review['agree']}/{review['total']} 逐条一致" if review else
        f"- 抽检：待逐条复核（observe 生成明细后执行）",
        f"- 生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---:|",
    ]
    pytest_ok = "passed" in (args.pytest_line or "")
    n_tests = "".join(ch for ch in args.pytest_line.split(" passed")[0] if ch.isdigit()) or "0"
    lines.append(f"| 判分器单元测试 | {args.pytest_line or '见日志'}（变体/拒答/空输出/反例防误伤） | "
                 f"≥ 60 用例全绿 | {'✅' if pytest_ok and int(n_tests) >= 60 else '❌'} |")
    served = len(rows)
    lines.append(f"| 真实输出判分 | {served} 条输出完成判分（明细见下表） | 30 条全部产生判定 | "
                 f"{'✅' if served == 30 else '❌'} |")
    if review:
        agree = review.get("agree", 0)
        total = review.get("total", 0)
        lines.append(f"| 逐条抽检 | {review.get('detail', '')} | 一致率 ≥ 28/30 | "
                     f"{'✅' if agree >= 28 and total == 30 else '❌'} |")
    lines += [
        "",
        "## 二、30 条真实输出判分明细",
        "",
        "| 模型 | 题 | 抽取 | 判定 | 标准答案 | 耗时 s | 输出（截断） |",
        "|:---|:---|:---|:---|:---|---:|:---|",
    ]
    for r in rows:
        qid = f"{r['dataset']}" + (f"/{r['subject']}" if r.get("subject") else "")
        out = r["output"].replace("\n", " ")[:80]
        lines.append(f"| {r['model']} | {qid} | {r['extracted']!r} | {r['verdict']} | "
                     f"{r['gold']!r} | {r['seconds']} | {out} |")
    lines += [
        "",
        "## 三、怎么读这张卡",
        "- CORRECT / WRONG 只说明「模型答得对不对」；NO_ANSWER / REFUSED 说明「判分器没抽出答案」——",
        "  后者是要单独盯的指标：模型答了但判分器抽不出，是尺子的问题，不是模型的问题。",
        "- 逐条抽检是对尺子本身的复核：每条核对「抽取是否成立、判定是否该如此」，一致率 ≥ 28/30 才放行。",
    ]
    card = Path(args.card)
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"数据卡 → {card}")


if __name__ == "__main__":
    main()
