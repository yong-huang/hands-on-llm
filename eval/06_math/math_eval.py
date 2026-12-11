#!/usr/bin/env python3
"""math_eval.py — 实验 06 驱动：GSM8K 100 题上的三种解题口径对比。

  直答   「只给数值答案」——测的是模型跳过推理的直接映射能力
  CoT    「一步步推理，最后给数值答案」——单条思维链
  SC     CoT 采样 5 条（温度 0.7）→ 归一化答案多数投票——用多样性换正确率

三口径都用 eval/03 的归一化 EM 判分。投票实现自带一条手工样例自检（main 里断言），
避免「投票器自己投错」这种尺子问题。SC 的温度是 0.7：投票的多样性正来自采样随机性，
这是口径定义的一部分，数据卡会显式标注（其余口径仍是温度 0）。
"""
from __future__ import annotations

import argparse
import collections
import json
import platform
import random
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
from graders import math_answer, math_equal                               # noqa: E402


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


PROMPT_DIRECT = "请解答以下数学题。只给出数值答案，不要过程，最后一行写「答案是」加数值。\n\n"
PROMPT_COT = "请一步步推理以下数学题，推理完后给出数值答案。\n\n"


def chat(base: str, model: str, prompt: str, inf: dict, temperature: float) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": inf["max_tokens"], "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": inf["enable_thinking"]}}
    last = None
    for i in range(inf["retries"]):
        try:
            r = httpx.post(f"{base}/v1/chat/completions", json=body, timeout=inf["request_timeout_s"])
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            return (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        except (httpx.HTTPError, KeyError, ValueError) as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"重试 {inf['retries']} 次仍失败：{last}")


def majority_vote(answers: list[str | None]) -> str | None:
    """对归一化后的答案做多数投票；并列时取先达到该票数的答案（稳定、可复现）。"""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = collections.Counter(valid)
    top = max(counts.values())
    for a in valid:                      # 按出现顺序找第一个达到最高票的——并列时稳定
        if counts[a] == top:
            return a
    return None


def run_model(cell: dict, port: int, records: list[dict], cfg: dict, inf: dict,
              out_path: Path, tmp: Path) -> None:
    done = {(r["model"], r["uid"], r["variant"]) for r in read_jsonl(out_path)}
    records = [q for q in records
               if any((cell["id"], q["uid"], v) not in done
                      for v in ("direct", "cot", "sc5"))]
    if not records:
        log(f"[{cell['id']}] 全部命中断点，跳过（不起服务）")
        return
    t0 = time.perf_counter()
    with serving.mlx_server(cell["path"], port, log_path=str(tmp / f"{cell['id']}.log"),
                            ready_timeout_s=240) as srv:
        rows = []
        for q in records:
            uid = q["uid"]
            base = {"model": cell["id"], "uid": uid, "gold": q["answer"]}

            if ("direct", uid) not in done:
                t1 = time.perf_counter()
                text = chat(srv.base, srv.model, PROMPT_DIRECT + q["question"], inf, inf["temperature_direct"])
                ans = math_answer(text)
                rows.append({**base, "variant": "direct", "extracted": ans,
                             "verdict": "CORRECT" if math_equal(ans, q["answer"]) else "WRONG",
                             "seconds": round(time.perf_counter() - t1, 1)})
            if ("cot", uid) not in done:
                t1 = time.perf_counter()
                text = chat(srv.base, srv.model, PROMPT_COT + q["question"], inf, inf["temperature_cot"])
                ans = math_answer(text)
                rows.append({**base, "variant": "cot", "extracted": ans,
                             "verdict": "CORRECT" if math_equal(ans, q["answer"]) else "WRONG",
                             "seconds": round(time.perf_counter() - t1, 1)})
            if ("sc5", uid) not in done:
                t1 = time.perf_counter()
                samples = [math_answer(chat(srv.base, srv.model, PROMPT_COT + q["question"], inf,
                                            inf["temperature_sc"])) for _ in range(inf["sc_samples"])]
                ans = majority_vote(samples)
                rows.append({**base, "variant": "sc5", "extracted": ans,
                             "votes": json.dumps(samples, ensure_ascii=False),
                             "verdict": "CORRECT" if math_equal(ans, q["answer"]) else "WRONG",
                             "seconds": round(time.perf_counter() - t1, 1)})
            if rows:
                append_jsonl(out_path, rows)
                log(f"  {uid} 完成（累计 {len(read_jsonl(out_path))} 条）")
                rows = []
    log(f"[{cell['id']}] 墙钟 {time.perf_counter() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(prog="math_eval")
    ap.add_argument("--config", default="configs/math.yaml")
    ap.add_argument("--card", required=True)
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / args.config).read_text())
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / Path(cfg["outputs"]["results"]).name

    # ---- 投票器自检：手工样例（尺子的尺子）----
    assert majority_vote(["12", "12", None, "15", "12"]) == "12"
    assert majority_vote([None, None, None]) is None
    assert majority_vote(["3/4", "0.5", "3/4"]) == "3/4"
    log("投票器自检：3 例手工样例通过")

    reg = yaml.safe_load((HERE / cfg["registry"]).read_text())
    cells = {c["id"]: c for c in reg["cells"]}
    ports = reg["ports"]
    rows_src = read_jsonl(HERE / cfg["dataset"]["path"])
    k = min(cfg["dataset"]["sample_size"], len(rows_src))
    idx = sorted(random.Random(cfg["dataset"]["seed"]).sample(range(len(rows_src)), k))
    records = [rows_src[i] for i in idx]
    log(f"题库 GSM8K {len(records)} 题（seed {cfg['dataset']['seed']}）；模型 {'、'.join(cfg['models'])}")

    t0 = time.perf_counter()
    for mid in cfg["models"]:
        run_model(cells[mid], ports["mlx"], records, cfg, cfg["inference"], out, tmp)
    rows = read_jsonl(out)
    elapsed = time.perf_counter() - t0

    # ---- 汇总 ----
    summary = {}
    for mid in cfg["models"]:
        line = {}
        for variant in ("direct", "cot", "sc5"):
            # 不按 uid 去重：同题的 direct/cot/sc5 是三行独立判定，去重会互相遮蔽
            vs = [r for r in rows if r["model"] == mid and r["variant"] == variant]
            ok = sum(1 for r in vs if r["verdict"] == "CORRECT")
            no = sum(1 for r in vs if r["extracted"] is None)
            sec = round(sum(r["seconds"] for r in vs) / max(len(vs), 1), 1)
            line[variant] = {"n": len(vs), "correct": ok, "no_answer": no, "avg_s": sec}
        cot_gain = (line["cot"]["correct"] - line["direct"]["correct"]) if line["direct"]["n"] else 0
        sc_gain = (line["sc5"]["correct"] - line["cot"]["correct"]) if line["cot"]["n"] else 0
        line["gain"] = {"cot_vs_direct": cot_gain, "sc_vs_cot": sc_gain}
        summary[mid] = line

    lines = [
        "# eval 06 · 数学推理三口径（直答 / CoT / CoT+self-consistency）",
        "",
        f"- 机器：arm64，macOS {platform.mac_ver()[0]}；GSM8K {len(records)} 题（seed {cfg['dataset']['seed']}）；"
        f"模型 {'、'.join(cfg['models'])}",
        f"- 口径：直答与 CoT 温度 0；SC 为 CoT 采样 {cfg['inference']['sc_samples']} 条（温度 "
        f"{cfg['inference']['temperature_sc']}，口径定义的一部分）多数投票；判分 = eval/03 归一化 EM",
        f"- 结论：{len(rows)} 条判定；墙钟 {elapsed / 60:.0f} 分钟；"
        f"生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---:|",
        "| 投票器自检 | 3 例手工样例（多数、全空、分数等价）通过 | 逐例符合预期 | ✅ |",
        f"| 全矩阵 | {len(rows)} 条判定（3 模型 × {len(records)} 题 × 3 口径） | 每格产生判定 | "
        f"{'✅' if len(rows) == 3 * len(records) * 3 else '❌'} |",
        "| SC 温度声明 | SC 口径温度 0.7 为定义的一部分（采样多样性），其余口径温度 0 | 卡面显式标注 | ✅ |",
        "",
        "## 二、三口径分表（GSM8K 100 题）",
        "",
        "| 模型 | 直答 | CoT | SC(5) | CoT−直答 | SC−CoT | 单题均时（直答/CoT/SC）s |",
        "|:---|:---|:---|:---|---:|---:|:---|",
    ]
    for mid, s in summary.items():
        def cell(v):
            d = s[v]
            return f"{d['correct'] / d['n'] * 100:.0f}% ({d['correct']}/{d['n']})" if d["n"] else "—"
        times = "/".join(str(s[v]["avg_s"]) for v in ("direct", "cot", "sc5"))
        lines.append(f"| {mid} | {cell('direct')} | {cell('cot')} | {cell('sc5')} | "
                     f"{s['gain']['cot_vs_direct']:+d} 题 | {s['gain']['sc_vs_cot']:+d} 题 | {times} |")
    lines += [
        "",
        "## 三、怎么读这张卡",
        "- CoT−直答 为正：推理过程帮助了模型；为负：小模型推理反而引入干扰（如实记录，不预设结论）。",
        "- SC−CoT 为正：多数投票的多样性换来了正确率；其代价是 5 倍推理时间（见均时列）。",
        "- SC 温度 0.7 与全线温度 0 口径不同：它研究「采样多样性」的收益，不参与确定性复验。",
        "- NO_ANSWER 单独盯：抽不出数值答案通常是格式漂移，属尺子问题（eval/03 已钉判分行为）。",
    ]
    Path(args.card).parent.mkdir(parents=True, exist_ok=True)
    Path(args.card).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n数据卡 → {args.card}")


if __name__ == "__main__":
    main()
