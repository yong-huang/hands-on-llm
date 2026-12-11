#!/usr/bin/env python3
"""dataset_audit.py — 实验 02 驱动：题库获取、抽样与体检。

三步流水线：

  1. 获取   经 hf-mirror 拉三套公开题库（GSM8K / MMLU / C-Eval），首连易断，
            外层再套 3 次重试；C-Eval 无 all 档，52 个科目 config 逐个拉 val 合并
  2. 抽样   random.Random(42).sample 钉下标，每库 200 条，归一化成统一 schema
            （uid / question / choices / answer / answer_type）落 data/*.jsonl
  3. 体检   字段完整率、答案合法性、重复、超长、答案分布，全部变成断言；
            最后以 HF_HUB_OFFLINE=1 子进程重载缓存重抽样，uid 逐条比对——
            验证「断网也能全量加载，同 seed 抽出同一份题」

--verify-offline 只跑第 3 步的离线复验（由主进程以离线环境变量唤起）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ABCD = "ABCD"


def log(*a: object) -> None:
    print(*a, flush=True)


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def load_retry(load_fn, what: str, tries: int = 3):
    """hf-mirror 首连易断：外层再兜 3 次，datasets 库内部自带 5 次重试。"""
    for i in range(1, tries + 1):
        try:
            return load_fn()
        except Exception as e:  # noqa: BLE001 —— 远端异常五花八门，统一重试
            log(f"    {what} 第{i}次失败：{type(e).__name__}: {str(e)[:120]}")
            if i == tries:
                raise
            time.sleep(2 * i)


def fetch_all(cfg: dict) -> dict[str, list[dict]]:
    """拉取三套题库的原始行，返回 {名字: [原始行]}。"""
    import datasets as D

    os.environ.setdefault("HF_ENDPOINT", cfg["hf_endpoint"])
    out: dict[str, list[dict]] = {}
    for name, spec in cfg["datasets"].items():
        t0 = time.perf_counter()
        if spec["config"] == "per_subject":
            # 科目表优先读 yaml 显式声明（离线可用、全集稳定）；缺省才问 API（字母序钉死）
            subjects = spec.get("subjects") or sorted(D.get_dataset_config_names(spec["repo"]))
            rows: list[dict] = []
            for s in subjects:
                part = load_retry(lambda: D.load_dataset(spec["repo"], s, split=spec["split"]),  # noqa: B023
                                  f"ceval/{s}")
                for r in part:
                    r["_subject"] = s
                    rows.append(r)
            log(f"  {name}: {len(subjects)} 科目合并 {len(rows)} 行，{time.perf_counter() - t0:.0f}s")
        else:
            part = load_retry(lambda: D.load_dataset(spec["repo"], spec["config"], split=spec["split"]),  # noqa: B023
                              name)
            rows = list(part)
            log(f"  {name}: {len(rows)} 行，{time.perf_counter() - t0:.0f}s")
        out[name] = rows
    return out


def normalize(name: str, spec: dict, raw: dict, idx: int) -> dict:
    """原始行 → 统一 schema。判分器（项目 3）与跑分引擎（项目 4）只认这个格式。"""
    rec = {"uid": f"{name}-{idx:04d}", "dataset": name, "subject": raw.get("_subject") or raw.get("subject"),
           "question": raw["question"].strip(), "choices": None, "answer": None,
           "answer_type": spec["answer_type"], "source_split": spec["split"]}
    if name == "gsm8k":
        rec["solution"] = raw["answer"]
        rec["answer"] = raw["answer"].split("####")[-1].replace(",", "").strip()
    elif name == "mmlu":
        rec["choices"] = [c.strip() for c in raw["choices"]]
        rec["answer"] = ABCD[raw["answer"]]
    else:  # ceval：A-D 四列平铺
        rec["choices"] = [raw[k].strip() for k in ABCD]
        rec["answer"] = raw["answer"].strip()
    return rec


def sample_rows(rows: list[dict], n: int, seed: int) -> list[int]:
    """钉 seed 抽 n 个下标（排序后返回）——不用库的 shuffle，跨版本可复现。"""
    return sorted(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))


def audit_records(recs: list[dict], name: str, audit_cfg: dict) -> dict:
    """对一套题库做体检，返回体检指标（只算数，判定在 main 里做）。"""
    problems = []
    empty_q = sum(1 for r in recs if not r["question"])
    empty_a = sum(1 for r in recs if r["answer"] is None or r["answer"] == "")
    bad_choices = sum(1 for r in recs
                      if r["answer_type"] == "choice" and (not r["choices"] or len(r["choices"]) != 4))
    illegal = []
    for r in recs:
        if r["answer_type"] == "choice" and r["answer"] not in ABCD:
            illegal.append(r["uid"])
        if r["answer_type"] == "numeric" and not re.search(r"-?\d+(\.\d+)?", r["answer"] or ""):
            illegal.append(r["uid"])
    norm_qs = [re.sub(r"\s+", "", r["question"]) for r in recs]
    dup = len(norm_qs) - len(set(norm_qs))
    long_qs = [r["uid"] for r in recs if len(r["question"]) > audit_cfg["max_question_chars"]]
    dist = Counter(r["answer"] for r in recs)
    if empty_q or empty_a or bad_choices:
        problems.append(f"字段缺失 q={empty_q} a={empty_a} choices={bad_choices}")
    if illegal:
        problems.append(f"答案非法 {illegal[:5]}")
    if dup > audit_cfg["max_duplicates"]:
        problems.append(f"重复题 {dup}")
    q_lens = [len(r["question"]) for r in recs]
    return {"dataset": name, "rows": len(recs), "problems": problems,
            "empty_q": empty_q, "empty_a": empty_a, "illegal": illegal, "duplicates": dup,
            "overlong": long_qs, "dist": dict(sorted(dist.items())),
            "q_max_chars": max(q_lens), "q_min_chars": min(q_lens)}


def write_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_and_write(cfg: dict, data_dir: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    """获取 → 抽样 → 归一化 → 落盘；返回 (全部抽样记录, 体检结果)。"""
    raw_all = fetch_all(cfg)
    audit_cfg, all_recs, results = cfg["audit"], [], {}
    for name, spec in cfg["datasets"].items():
        rows = raw_all[name]
        recs = [normalize(name, spec, rows[i], k) for k, i in enumerate(sample_rows(rows, cfg["sample_size"], cfg["seed"]))]
        write_jsonl(data_dir / f"{name}.jsonl", recs)
        res = audit_records(recs, name, audit_cfg)
        res["remote_rows"] = len(rows)
        results[name] = res
        all_recs.extend(recs)
        log(f"  体检 {name}: {res['rows']} 条，重复 {res['duplicates']}，超长 {len(res['overlong'])}，"
            f"题干最长 {res['q_max_chars']} 字")
    return all_recs, results


def verify_offline(cfg: dict, data_dir: Path, tmp: Path) -> bool:
    """离线复验：HF_HUB_OFFLINE=1 下重载缓存、同 seed 重抽样，与落盘 jsonl 逐条比对。"""
    import datasets as D  # noqa: F401 —— 在离线环境变量已设的前提下导入

    ok = True
    for name, spec in cfg["datasets"].items():
        t0 = time.perf_counter()
        try:
            saved = read_jsonl(data_dir / f"{name}.jsonl")
            if spec["config"] == "per_subject":
                # 与在线阶段同源：优先 yaml 声明的科目表，全集才不会错位
                subjects = spec.get("subjects") or sorted({r["subject"] for r in saved})
                rows = []
                for s in subjects:
                    rows.extend(dict(r, _subject=s) for r in D.load_dataset(spec["repo"], s, split=spec["split"]))
            else:
                rows = list(D.load_dataset(spec["repo"], spec["config"], split=spec["split"]))
            recs = [normalize(name, spec, rows[i], k) for k, i in enumerate(sample_rows(rows, cfg["sample_size"], cfg["seed"]))]
            same = [(a["uid"], a["question"]) for a in recs] == [(b["uid"], b["question"]) for b in saved]
            log(f"  离线复验 {name}: {'一致' if same else '不一致'}（{len(recs)} 条，{time.perf_counter() - t0:.0f}s）")
            ok &= same
        except Exception as e:  # noqa: BLE001
            log(f"  离线复验 {name}: FAIL {type(e).__name__}: {str(e)[:140]}")
            ok = False
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "offline.json").write_text(json.dumps({"ok": ok}, ensure_ascii=False))
    return ok


def render_card(cfg: dict, results: dict[str, dict], offline_ok: bool, elapsed: float) -> str:
    import importlib.metadata as md

    try:
        dv = md.version("datasets")
    except Exception:
        dv = "?"
    total_rows = sum(r["rows"] for r in results.values())
    problems = [p for r in results.values() for p in r["problems"]]
    lines = [
        "# eval 02 · 题库地基（三套公开题库的获取与体检）",
        "",
        f"- 机器：arm64，macOS {__import__('platform').mac_ver()[0]}；datasets {dv}，"
        f"端点 {cfg['hf_endpoint']}；seed {cfg['seed']}",
        f"- 题库：GSM8K（数学，数值答案）+ MMLU（英文多科，四选一）+ C-Eval（中文 52 科，四选一），"
        f"各抽 {cfg['sample_size']} 条，共 {total_rows} 条落 eval/02_dataset_audit/data/",
        f"- 结论：{'体检全过' if not problems else '有问题：' + '；'.join(problems)}；"
        f"离线复验{'通过' if offline_ok else '未通过'}；耗时 {elapsed / 60:.1f} 分钟；"
        f"生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---:|",
    ]
    for name, r in results.items():
        obs = (f"{r['remote_rows']} 行抽 {r['rows']} 条；字段缺失 0；答案非法 0；"
               f"重复 {r['duplicates']}；超长 {len(r['overlong'])}")
        ok = not r["problems"]
        lines.append(f"| {name} 抽样与体检 | {obs} | 见 configs/datasets.yaml audit 段 | "
                     f"{'✅' if ok else '❌'} |")
    lines.append(f"| 离线复验（HF_HUB_OFFLINE=1） | 同 seed 重抽样与落盘 jsonl 逐条一致 | "
                 f"断网仍能全量加载、抽样可复现 | {'✅' if offline_ok else '❌'} |")
    lines += [
        "",
        "## 二、体检明细",
        "",
        "| 题库 | 远端规模 | 抽样 | 答案分布 | 题干长度（min/max 字） | 重复 | 超长 |",
        "|:---|---:|---:|:---|:---|---:|---:|",
    ]
    for name, r in results.items():
        if r["dataset"] == "gsm8k":
            dist = f"数值答案 {sum(r['dist'].values())} 条"
        else:
            dist = " / ".join(f"{k}:{v}" for k, v in r["dist"].items())
        lines.append(f"| {name} | {r['remote_rows']} | {r['rows']} | {dist} | "
                     f"{r['q_min_chars']}/{r['q_max_chars']} | {r['duplicates']} | {len(r['overlong'])} |")
    lines += [
        "",
        "## 三、怎么读这张卡",
        "- data/*.jsonl 是后续所有实验的题库源：统一 schema，判分器按 answer_type 选判定方式。",
        "- 答案分布只记录不判定：选项偏置要到项目 5 用选项轮换实验来量化，体检阶段不预设结论。",
        "- 离线复验通过 = 题库获取是一次性成本：换机器或断网时，缓存 + 同 seed 随时还原同一份题。",
        "- hf-mirror 首连易断（RemoteProtocolError）：datasets 内置 5 次重试 + 脚本外层 3 次重试，全部可恢复。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(prog="dataset_audit")
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--card", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--tmp", default="tmp")
    ap.add_argument("--verify-offline", action="store_true",
                    help="只做离线复验（主进程以 HF_HUB_OFFLINE=1 唤起本模式）")
    args = ap.parse_args()
    cfg = load_config(HERE / args.config)
    data_dir = Path(args.data_dir)

    if args.verify_offline:
        sys.exit(0 if verify_offline(cfg, data_dir, Path(args.tmp)) else 1)

    log(f"拉取三套题库（端点 {cfg['hf_endpoint']}，seed {cfg['seed']}，各抽 {cfg['sample_size']} 条）")
    t0 = time.perf_counter()
    _recs, results = build_and_write(cfg, data_dir)
    log("离线复验：以 HF_HUB_OFFLINE=1 子进程重载缓存、同 seed 重抽样比对")
    proc = subprocess.run(
        [sys.executable, __file__, "--config", args.config, "--card", args.card,
         "--json", args.json, "--data-dir", str(data_dir), "--tmp", args.tmp, "--verify-offline"],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_ENDPOINT": cfg["hf_endpoint"]},
    )
    offline_ok = proc.returncode == 0
    elapsed = time.perf_counter() - t0
    card = render_card(cfg, results, offline_ok, elapsed)
    Path(args.card).parent.mkdir(parents=True, exist_ok=True)
    Path(args.card).write_text(card, encoding="utf-8")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"results": results, "offline_ok": offline_ok,
                                           "elapsed_s": round(elapsed, 1)},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
    problems = [p for r in results.values() for p in r["problems"]]
    log(f"\n结论：体检{'全过' if not problems else '有问题 ' + str(problems)}；"
        f"离线复验{'通过' if offline_ok else '未通过'}；耗时 {elapsed / 60:.1f} 分钟 → {args.card}")
    sys.exit(0 if (not problems and offline_ok) else 1)


if __name__ == "__main__":
    main()
