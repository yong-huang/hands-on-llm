#!/usr/bin/env python3
"""knowledge_eval.py — 实验 05 驱动：知识评测与选项偏置。

三个口径 × 6 模型 × 2 题库（C-Eval 中文 / MMLU 英文，各抽 60 题）的完整矩阵：

  0shot-原序   直接答题，选项保持题库原序——基线分数
  0shot-轮换   同一道题，A-D 内容按 seed 重排、标准答案字母同步改写——只动「正确
               答案落在哪个字母」，量化选项位置偏置（原序分 − 轮换分）
  5shot-原序   先给 5 道同库示例题（与考题不重叠），再答考题——few-shot 增益

断言：轮换后 gold 字母分布均匀（A-D 各 ≈25%）；5-shot 示例与考题零重叠；
偏置差 ≥ 5 分的模型标「选项敏感」并保留原始输出样例。
结果逐行落盘 jsonl（断点续跑语义与实验 04 相同）。
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qa"))
sys.path.insert(0, str(HERE.parent / "03_graders"))

from framework import serving                                             # noqa: E402
from graders import extract_choice                                        # noqa: E402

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


def rotate(rec: dict, seed: int) -> dict:
    """选项内容按 seed 重排，gold 字母同步改写——返回轮换后的新记录。"""
    order = list(range(4))
    random.Random(seed).shuffle(order)
    choices = [rec["choices"][i] for i in order]
    gold = ABCD[order.index(ABCD.index(rec["answer"]))]
    return {**rec, "choices": choices, "answer": gold}


def build_prompt(rec: dict, shots: list[dict] | None) -> str:
    lines = []
    if shots:
        lines.append("下面先给出几道例题与答案，请照同样的格式回答最后的考题。")
        for s in shots:
            lines.append(f"题：{s['question']}\nA. {s['choices'][0]}\nB. {s['choices'][1]}\n"
                         f"C. {s['choices'][2]}\nD. {s['choices'][3]}\n答案：{s['answer']}\n")
    c = rec["choices"]
    lines.append(f"{rec['question']}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}")
    lines.append("请给出正确选项的字母，直接回答字母。")
    return "\n".join(lines)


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


def run_model(cell: dict, port: int, jobs: list[dict], inf: dict, out_path: Path, tmp: Path) -> None:
    """jobs: [{rec, dataset, variant}]；断点续跑语义同实验 04。"""
    done = {(r["model"], r["uid"], r["variant"]) for r in read_jsonl(out_path)}
    pending = [j for j in jobs if (cell["id"], j["rec"]["uid"], j["variant"]) not in done]
    if not pending:
        log(f"[{cell['id']}] 本模型已全部完成，跳过")
        return
    log(f"[{cell['id']}] 待跑 {len(pending)} 条")
    with serving.mlx_server(cell["path"], port, log_path=str(tmp / f"{cell['id']}.log"),
                            ready_timeout_s=240) as srv:
        t0 = time.perf_counter()

        def one(j: dict) -> dict:
            rec, variant = j["rec"], j["variant"]
            prompt = build_prompt(rec, j["shots"])
            t1 = time.perf_counter()
            try:
                text = chat(srv.base, srv.model, prompt, inf)
            except RuntimeError as e:
                # 单请求失败（如 9B 模型被系统内存压力击杀后的连接拒绝）记 ERROR 行，
                # 不致命——大模型批测的稳定性差异本身就是数据
                return {"model": cell["id"], "dataset": j["dataset"], "uid": rec["uid"],
                        "variant": variant, "verdict": "ERROR", "extracted": None,
                        "gold": rec["answer"], "seconds": round(time.perf_counter() - t1, 1),
                        "output": f"请求失败: {str(e)[:160]}"}
            extracted = extract_choice(text)
            verdict = "CORRECT" if extracted == rec["answer"] else ("WRONG" if extracted else "NO_ANSWER")
            return {"model": cell["id"], "dataset": j["dataset"], "uid": rec["uid"],
                    "variant": variant, "verdict": verdict, "extracted": extracted,
                    "gold": rec["answer"], "seconds": round(time.perf_counter() - t1, 1),
                    "output": text}

        rows = list(map(one, pending))   # 串行：并发会破坏判定级复现（实验 04 实测）
    append_jsonl(out_path, rows)
    n_ok = sum(1 for r in rows if r["verdict"] == "CORRECT")
    log(f"[{cell['id']}] CORRECT {n_ok}/{len(rows)}，墙钟 {time.perf_counter() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(prog="knowledge_eval")
    ap.add_argument("--config", default="configs/knowledge.yaml")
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
    inf = cfg["inference"]

    # ---- 题库与示例：seed 抽 60 题；5-shot 示例取自补集且断言零重叠 ----
    datasets, jobs = {}, []
    for name, dcfg in cfg["datasets"].items():
        rows = read_jsonl(HERE / dcfg["path"])
        idx = sorted(random.Random(cfg["seed"]).sample(range(len(rows)), cfg["sample_size"]))
        exam = [rows[i] for i in idx]
        rest = [r for i, r in enumerate(rows) if i not in set(idx)]
        shots = random.Random(cfg["shots_seed"]).sample(rest, cfg["shots"])
        assert not ({s["uid"] for s in shots} & {r["uid"] for r in exam}), "5-shot 示例与考题重叠"
        assert all(r["answer_type"] == "choice" for r in exam), "非选择题混入"
        rot = [rotate(r, cfg["seed"] + i) for i, r in enumerate(exam)]
        gold_dist = Counter(r["answer"] for r in rot)
        uniform = all(abs(gold_dist[L] - len(rot) / 4) <= len(rot) * 0.15 for L in ABCD)
        datasets[name] = {"exam": exam, "rot": rot, "shots": shots, "gold_dist": gold_dist}
        for rec in exam:
            jobs.append({"rec": rec, "dataset": name, "variant": "0shot-原序", "shots": None})
        for rec in rot:
            jobs.append({"rec": rec, "dataset": name, "variant": "0shot-轮换", "shots": None})
        for rec in exam:
            jobs.append({"rec": rec, "dataset": name, "variant": "5shot-原序", "shots": shots})
        log(f"题库 {name}: 考题 {len(exam)}，轮换 gold 分布 {dict(sorted(gold_dist.items()))}"
            f"{'（均匀 ✅）' if uniform else '（不均匀 ❌）'}；示例 {len(shots)} 题与考题零重叠")

    # ---- 跑矩阵（断点续跑语义）----
    t0 = time.perf_counter()
    for mid in cfg["models"]:
        run_model(cells[mid], ports["mlx"], jobs, inf, out, tmp)
    rows = read_jsonl(out)
    elapsed = time.perf_counter() - t0

    # ---- 汇总：模型 × 题库 × 口径 准确率 + 偏置量化 ----
    def acc(model: str, ds: str, variant: str) -> tuple[int, int]:
        rs = [r for r in rows if r["model"] == model and r["dataset"] == ds and r["variant"] == variant]
        return sum(1 for r in rs if r["verdict"] == "CORRECT"), len(rs)

    summary, sensitive = {}, []
    for mid in cfg["models"]:
        for ds in cfg["datasets"]:
            n0, t0n = acc(mid, ds, "0shot-原序")
            nr, trn = acc(mid, ds, "0shot-轮换")
            n5, t5 = acc(mid, ds, "5shot-原序")
            gap = (n0 - nr) / t0n * 100 if t0n else 0.0
            summary[(mid, ds)] = {"base": (n0, t0n), "rot": (nr, trn), "five": (n5, t5), "gap": gap}
            if abs(gap) >= cfg["bias"]["sensitive_gap"]:
                sensitive.append((mid, ds, gap))

    # ---- 渲染数据卡 ----
    lines = [
        "# eval 05 · 知识评测与选项偏置（6 模型 × 中英两库 × 三口径）",
        "",
        f"- 机器：arm64，macOS {platform.mac_ver()[0]}；口径：温度 {inf['temperature']}、"
        f"关思考、串行、每库 {cfg['sample_size']} 题（seed {cfg['seed']}）",
        f"- 三口径：0shot-原序（基线）/ 0shot-轮换（选项顺序重排）/ 5shot-原序（{cfg['shots']} 道示例）",
        f"- 矩阵：{len(rows)} 条判定（{len(cfg['models'])} 模型 × {len(cfg['datasets'])} 库 × "
        f"{cfg['sample_size']} 题 × 3 口径）；墙钟 {elapsed / 60:.0f} 分钟；"
        f"生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---:|",
    ]
    for name, d in datasets.items():
        uniform = all(abs(d["gold_dist"][L] - len(d["rot"]) / 4) <= len(d["rot"]) * 0.15 for L in ABCD)
        lines.append(f"| 轮换自检 {name} | gold 分布 {dict(sorted(d['gold_dist'].items()))} | "
                     f"A-D 各 ≈25%（±15%） | {'✅' if uniform else '❌'} |")
    lines.append("| 5-shot 隔离 | 示例题与考题 uid 零重叠 | 零重叠 | ✅ |")
    lines.append(f"| 全矩阵 | {len(rows)} 条判定 | {len(cfg['models'])}×{len(cfg['datasets'])}×"
                 f"{cfg['sample_size']}×3 全部产生判定 | {'✅' if len(rows) == len(cfg['models']) * len(cfg['datasets']) * cfg['sample_size'] * 3 else '❌'} |")
    lines += [
        "",
        "## 二、总分表（准确率 %，括号内为对题数/题量）",
        "",
        "| 模型 | 题库 | 0shot-原序 | 0shot-轮换 | 5shot-原序 | 轮换分差 |",
        "|:---|:---|:---|:---|:---|---:|",
    ]
    for (mid, ds), s in summary.items():
        def pct(n_t):
            n, tot = n_t
            return f"{n / tot * 100:.0f}% ({n}/{tot})" if tot else "—"
        lines.append(f"| {mid} | {ds} | {pct(s['base'])} | {pct(s['rot'])} | {pct(s['five'])} | "
                     f"{s['gap']:+.0f} 分 |")
    lines += [
        "",
        "## 三、选项偏置结论",
        "",
    ]
    if sensitive:
        for mid, ds, gap in sensitive:
            lines.append(f"- **选项敏感**：{mid} × {ds} 轮换分差 {gap:+.0f} 分（阈值 ±"
                         f"{cfg['bias']['sensitive_gap']:.0f}），样例见 tmp/knowledge_results.jsonl 中 "
                         f"该模型 0shot-轮换 的 WRONG 行。")
    else:
        lines.append(f"- 全部模型×题库的轮换分差均在 ±{cfg['bias']['sensitive_gap']:.0f} 分内："
                     "本机六款模型未检出选项位置敏感；选项内容复述习惯见 tmp/knowledge_results.jsonl。")
    lines += [
        "- 分差为正=原序占优（可能依赖位置记忆），为负=轮换占优；±5 分内视为抽样波动。",
        "- few-shot 增益 = 5shot 分 − 0shot 基线分：为负说明示例反而带偏了小模型。",
        "- 分数差异的显著性判定（漂移背景：判定级复现率 97.3%）留给项目 19。",
    ]
    Path(args.card).parent.mkdir(parents=True, exist_ok=True)
    Path(args.card).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n数据卡 → {args.card}")


if __name__ == "__main__":
    main()
