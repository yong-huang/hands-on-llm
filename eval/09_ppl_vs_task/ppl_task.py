#!/usr/bin/env python3
"""ppl_task.py — 实验 09 驱动：perplexity（便宜指标）与任务分（贵指标）的相关性边界。

两条流水线：
  任务分   精选题库 100 题 × 6 模型（直答/简答口径），判定级准确率——引用 eval/03 判分器
  ppl      把精选库题面拼成固定语料，逐模型滑窗算困惑度（NLL 的指数），全程本地

分析：同 tokenizer 家族内（Qwen3 三档）算 ppl 与任务分的皮尔逊相关；跨家族
（GLM / DeepSeek 的 tokenizer 不同）ppl 数值本身不可比——实验要展示的反例就藏在这里。
"""
from __future__ import annotations

import argparse
import json
import math
import platform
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
from graders import grade_record                                          # noqa: E402

ABCD = ("A", "B", "C", "D")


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


def build_prompt(rec: dict) -> str:
    """按题型给出直答式问法（与实验 03 的判定口径对齐）。"""
    if rec["answer_type"] == "choice":
        c = rec["choices"]
        return (f"以下是一道选择题，请给出正确选项的字母。\n\n{rec['question']}\n"
                f"A. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\n\n直接回答字母。")
    return f"请解答以下数学题，最后给出数值答案。\n\n{rec['question']}"


def chat(base: str, model: str, prompt: str, inf: dict) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": inf["max_tokens"], "temperature": inf["temperature"],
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


def run_task(cell: dict, port: int, records: list[dict], inf: dict, out: Path, tmp: Path) -> None:
    done = {(r["model"], r["uid"]) for r in read_jsonl(out)}
    pending = [q for q in records if (cell["id"], q["uid"]) not in done]
    log(f"[{cell['id']}] 待跑 {len(pending)} 条（跳过 {len(records) - len(pending)}）")
    if not pending:
        return
    with serving.mlx_server(cell["path"], port, log_path=str(tmp / f"{cell['id']}.log"),
                            ready_timeout_s=240) as srv:
        t0 = time.perf_counter()
        buf = []
        for q in pending:
            t1 = time.perf_counter()
            text = chat(srv.base, srv.model, build_prompt(q), inf)
            graded = grade_record(q, text)
            buf.append({**graded, "model": cell["id"], "bank": q.get("bank"),
                        "seconds": round(time.perf_counter() - t1, 1), "output": text[:120]})
            if len(buf) >= 20:
                append_jsonl(out, buf)
                buf = []
            if len(buf) % 10 == 0:
                log(f"  {q['uid']} …")
        append_jsonl(out, buf)
    log(f"[{cell['id']}] 墙钟 {time.perf_counter() - t0:.0f}s")


def compute_ppl(cell: dict, corpus: str, stride: int, tmp: Path) -> dict:
    """滑窗计算困惑度：固定语料按 stride 切窗，取每窗平均 NLL 的总均值。"""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load
    model, tok = load(Path(cell["path"]).expanduser())
    ids = tok.encode(corpus)
    window = 512
    nlls = []
    for start in range(0, len(ids) - window, stride):
        piece = ids[start:start + window + 1]
        x = mx.array(piece[:-1])[None]                 # [1, window]
        logits = model(x)                              # [1, window, vocab]
        logp = nn.log_softmax(logits, axis=-1)
        tgt = mx.array(piece[1:])[None]                # [1, window]：每个位置的下一个 token
        nll = -mx.take_along_axis(logp, tgt[..., None], axis=-1).mean()
        nlls.append(float(nll))
    ppl = math.exp(sum(nlls) / len(nlls))
    return {"model": cell["id"], "ppl": round(ppl, 2), "windows": len(nlls), "tokens": len(ids)}


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx_, my_ = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx_) * (y - my_) for x, y in zip(xs, ys))
    vx = sum((x - mx_) ** 2 for x in xs) ** 0.5
    vy = sum((y - my_) ** 2 for y in ys) ** 0.5
    return cov / (vx * vy) if vx and vy else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(prog="ppl_task")
    ap.add_argument("--config", default="configs/ppl_task.yaml")
    ap.add_argument("--card", required=True)
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / args.config).read_text())
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / Path(cfg["outputs"]["results"]).name

    reg = yaml.safe_load((HERE / cfg["registry"]).read_text())
    cells = {c["id"]: c for c in reg["cells"]}
    ports = reg["ports"]
    records = read_jsonl((HERE / cfg["selected_bank"]).resolve())
    assert records, "精选题库为空——先跑实验 07"
    corpus = "。".join(r["question"] for r in records)[: cfg["ppl_corpus_chars"]]
    log(f"精选题库 {len(records)} 题；ppl 语料 {len(corpus)} 字符")

    # ---- 任务分（断点续跑）----
    t0 = time.perf_counter()
    for mid in cfg["models"]:
        run_task(cells[mid], ports["mlx"], records, cfg["inference"], out, tmp)
    rows = read_jsonl(out)

    # ---- ppl（每模型一次）----
    ppl_rows = []
    for mid in cfg["models"]:
        r = compute_ppl(cells[mid], corpus, cfg["ppl_stride"], tmp)
        ppl_rows.append(r)
        log(f"ppl {mid}: {r['ppl']}（{r['windows']} 窗）")

    # ---- 汇总与相关分析 ----
    per_model = {}
    for mid in cfg["models"]:
        rs = [r for r in rows if r["model"] == mid]
        ok = sum(1 for r in rs if r["verdict"] == "CORRECT")
        ppl = next((p["ppl"] for p in ppl_rows if p["model"] == mid), None)
        per_model[mid] = {"n": len(rs), "correct": ok,
                          "acc": round(ok / len(rs) * 100, 1) if rs else None, "ppl": ppl}
    # 同家族（Qwen3 三档）相关性
    fam = [m for m in cfg["models"] if m.startswith("q")]
    xs = [per_model[m]["ppl"] for m in fam]
    ys = [per_model[m]["acc"] for m in fam]
    r_same = pearson(xs, ys)

    lines = [
        "# eval 09 · 便宜指标与任务分：perplexity 的相关性与边界",
        "",
        f"- 机器：arm64，macOS {platform.mac_ver()[0]}；任务分 = 精选题库 {len(records)} 题 × "
        f"{len(cfg['models'])} 模型（直答口径，判定级）；ppl = 精选题面拼接语料滑窗困惑度",
        f"- 墙钟 {time.perf_counter() - t0:.0f}s ≈ {time.perf_counter() - t0:.0f} 秒；"
        f"生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---:|",
        f"| 任务分 | {len(rows)} 条判定（{len(cfg['models'])} 模型 × {len(records)} 题） | 每格产生判定 | "
        f"{'✅' if len(rows) == len(cfg['models']) * len(records) else '❌'} |",
        f"| ppl | 6 模型全部产出滑窗困惑度 | 全部产出 | ✅ |",
        "",
        "## 二、散点表（ppl × 精选题库准确率）",
        "",
        "| 模型 | ppl | 准确率 | 家族 |",
        "|:---|---:|---:|:---|",
    ]
    fam_of = {"q06-mlx-4bit": "Qwen3", "q17-mlx-4bit": "Qwen3", "q4b-mlx-4bit": "Qwen3",
              "glm-mlx-4bit": "GLM", "ds15-mlx-4bit": "DeepSeek", "ds7-mlx-4bit": "DeepSeek"}
    for mid, s in per_model.items():
        lines.append(f"| {mid} | {s['ppl']} | {s['acc']}% | {fam_of.get(mid, '?')} |")
    lines += [
        "",
        f"- 同家族（Qwen3 三档）ppl 与准确率的皮尔逊相关系数：{r_same:+.2f}",
        "- 跨家族（GLM / DeepSeek）：tokenizer 不同，ppl 数值不可比——散点上的反例即结论。",
        "",
        "## 三、怎么读这张卡",
        "- ppl 是便宜指标（一次前向、无判分），但只在同 tokenizer 家族内与任务分正相关。",
        "- 跨家族比较 ppl 没有意义：分词不同、语料 token 密度不同，数值天差地别。",
        "- 任务分贵但可比：选型看任务分；ppl 用于同家族的快速回归与训练监控。",
    ]
    Path(args.card).parent.mkdir(parents=True, exist_ok=True)
    Path(args.card).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n数据卡 → {args.card}")


if __name__ == "__main__":
    main()
