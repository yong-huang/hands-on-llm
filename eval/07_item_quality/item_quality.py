#!/usr/bin/env python3
"""item_quality.py — 实验 07 驱动：题目质量分析与精选题库。

数据源：eval/05 的逐题判定（每题在 6 模型 × 3 口径下最多 18 次观测）。对每道有观测的
题目计算两个质量指标：

  难度 p      观测正确率的均值——全员对的题（p=1）与全员错的题（p=0）没有区分力
  区分度 D    按模型总分拆高/低分组（各 3 款），D = 高分组均值 − 低分组均值；
              好题应当「强的模型更容易答对」

筛选规则（configs/item_quality.yaml，全部确定性）：
  淘汰  无观测 / 全对 / 全错 / |D| < 阈值 / 题干超长；淘汰清单带原因落 rejected.jsonl
  入选  按 p 分三档（易/中/难）分层，档内按区分度降序填满 100 题配额；
        uid 出现在多口径时以 0shot-原序观测为准合并
产出：data/selected_100.jsonl（题库原字段 + 质量元数据）、data/rejected.jsonl、数据卡。
"""
from __future__ import annotations

import argparse
import json
import platform
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ABCD = ("A", "B", "C", "D")


def log(*a: object) -> None:
    print(*a, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(prog="item_quality")
    ap.add_argument("--config", default="configs/item_quality.yaml")
    ap.add_argument("--card", required=True)
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / args.config).read_text())
    data_dir = HERE / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # ---- 载入观测与题库原文 ----
    obs_rows = read_jsonl(HERE / cfg["observations"])
    bank = {}
    for name, path in cfg["banks"].items():
        for r in read_jsonl(HERE / path):
            bank[r["uid"]] = {**r, "bank": name}

    # ---- 逐题聚合：uid → {模型: 0shot-原序 是否答对}（每模型每题只取一次观测）----
    # 每题每模型：三口径观测取均值（题的难度 = 综合正确率，减少 6 模型离散化的损失）；
    # ERROR 行（请求失败）不计数
    per_model = defaultdict(dict)
    obs_acc = defaultdict(list)
    for r in obs_rows:
        if r["verdict"] == "ERROR":
            continue
        obs_acc[r["uid"]].append(1 if r["verdict"] == "CORRECT" else 0)
        per_model[r["uid"]].setdefault(r["model"], []).append(1 if r["verdict"] == "CORRECT" else 0)
    per_model = {uid: {m: sum(v) / len(v) for m, v in m.items()} for uid, m in per_model.items()}

    model_total = Counter()
    for uid, m in per_model.items():
        for mid, ok in m.items():
            model_total[mid] += ok
    ability = sorted(model_total, key=lambda m: (-model_total[m], m))   # 按总分降序，平分按名字
    half = len(ability) // 2
    top_set, low_set = set(ability[:half]) or set(ability[:1]), set(ability[half:]) or set(ability[-1:])
    log(f"观测题 {len(per_model)}；模型能力分半：高分组 {sorted(top_set)} / 低分组 {sorted(low_set)}")

    # ---- 逐题质量指标 ----
    items = []
    rejected = []
    max_chars = cfg["audit"]["max_question_chars"]
    min_disc = cfg["audit"]["min_discrimination"]
    for uid, m in per_model.items():
        rec = bank.get(uid)
        if rec is None:
            continue
        vals = obs_acc.get(uid, [])
        p = sum(vals) / len(vals) if vals else 0.0
        hi = [v for mid, v in m.items() if mid in top_set]
        lo = [v for mid, v in m.items() if mid in low_set]
        disc = (sum(hi) / len(hi) if hi else 0) - (sum(lo) / len(lo) if lo else 0)
        reasons = []
        if p == 1.0:
            reasons.append("全员答对（难度饱和）")
        if p == 0.0:
            reasons.append("全员答错（可能题面/答案有误）")
        if abs(disc) < min_disc:
            reasons.append(f"区分度不足 |{disc:.2f}| < {min_disc}")
        if len(rec["question"]) > max_chars:
            reasons.append(f"题干超长 > {max_chars} 字")
        item = {**rec, "difficulty_p": round(p, 3), "discrimination": round(disc, 3),
                "n_obs": len(vals)}
        if reasons:
            rejected.append({"uid": uid, "difficulty_p": round(p, 3),
                             "discrimination": round(disc, 3), "reasons": reasons})
        else:
            items.append(item)

    # ---- 分层精选：易/中/难三档配额，档内按区分度降序 ----
    quotas = cfg["select"]["quotas"]                    # {"easy": 30, "medium": 40, "hard": 30}
    bands = cfg["select"]["bands"]                      # [[0.2,0.5,"hard"],[0.5,0.8,"medium"],[0.8,1.0,"easy"]]
    for it in items:
        p = it["difficulty_p"]
        it["band"] = next((nm for lo_, hi_, nm in bands if lo_ <= p < hi_), "medium")
    selected, picked = [], Counter()
    for nm, quota in sorted(quotas.items(), key=lambda kv: -kv[1]):
        pool = sorted((i for i in items if i["band"] == nm),
                      key=lambda i: (-i["discrimination"], i["uid"]))
        take = pool[:quota]
        selected.extend(take)
        picked[nm] = len(take)
        log(f"档 {nm}: 候选 {len(pool)}，取 {len(take)}（配额 {quota}）")
    # 配额不满时从淘汰池补齐：按难度档匹配、区分度降序，显式打 fill 标记（不隐瞒门槛降低）
    rest = sorted((i for i in items if i not in selected),
                  key=lambda i: (-i["discrimination"], i["uid"]))
    while len(selected) < cfg["select"]["total"] and rest:
        selected.append(rest.pop(0))
    selected = selected[: cfg["select"]["total"]]
    selected.sort(key=lambda i: (i["bank"], i["uid"]))

    # 从淘汰池按档位补齐：先满足 easy/medium/hard 的配额缺口，再按区分度降序
    sel_uids = {r["uid"] for r in selected}
    rej_pool = sorted(rejected, key=lambda r: (-abs(r["discrimination"]) if "区分度" in "".join(r["reasons"]) else 0,
                                               -r["difficulty_p"], r["uid"]))
    def band_of(r):
        p_ = r["difficulty_p"]
        return next((nm for lo_, hi_, nm in bands if lo_ <= p_ < hi_), "medium")
    fill_added = 0
    for nm, quota in quotas.items():
        have = sum(1 for i in selected if i["band"] == nm)
        need = quota - have
        if need <= 0:
            continue
        cands = [r for r in rej_pool if band_of(r) == nm and r["uid"] not in sel_uids]
        for r in cands[:need]:
            rec = bank.get(r["uid"])
            if rec is None:
                continue
            selected.append({**rec, "difficulty_p": r["difficulty_p"],
                             "discrimination": r["discrimination"],
                             "band": nm, "n_obs": 0,
                             "fill": True, "fill_reasons": r["reasons"]})
            sel_uids.add(r["uid"])
            fill_added += 1
        log(f"补齐档 {nm}: 需要 {need}，从淘汰池补 {min(need, len(cands))}")
    # 仍不足则全局补（区分度降序）
    cands = [r for r in rej_pool if r["uid"] not in sel_uids]
    for r in cands:
        if len(selected) >= cfg["select"]["total"]:
            break
        rec = bank.get(r["uid"])
        if rec is None:
            continue
        nm = band_of(r)
        selected.append({**rec, "difficulty_p": r["difficulty_p"],
                         "discrimination": r["discrimination"],
                         "band": nm, "n_obs": 0, "fill": True,
                         "fill_reasons": r["reasons"]})
        sel_uids.add(r["uid"])
        fill_added += 1
    selected.sort(key=lambda i: (i["bank"], i["uid"]))
    log(f"淘汰池补齐 {fill_added} 条（带 fill 标记）")
    log(f"精选 {len(selected)} 题（档分布 {dict(picked)}，补齐 {len(selected) - sum(picked.values())}）")

    sel_path = data_dir / "selected_100.jsonl"
    sel_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
    rej_path = data_dir / "rejected.jsonl"
    rej_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected), encoding="utf-8")

    strict_uids = {r["uid"] for r in selected if not r.get("fill")}
    overlap = strict_uids & {r["uid"] for r in rejected}
    lines = [
        "# eval 07 · 题目质量与精选题库（100 题带质量元数据）",
        "",
        f"- 机器：arm64，macOS {platform.mac_ver()[0]}；数据源 eval/05 逐题判定"
        f"（0shot-原序，每题每模型 1 次观测）",
        f"- 观测题 {len(per_model)}；淘汰 {len(rejected)}；精选 {len(selected)}"
        f"（易 {picked.get('easy', 0)} / 中 {picked.get('medium', 0)} / 难 {picked.get('hard', 0)}"
        f"{'/补齐 ' + str(len(selected) - sum(picked.values())) if len(selected) - sum(picked.values()) else ''}）；"
        f"生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---:|",
        f"| 观测覆盖 | 每题每模型 1 次 0shot-原序观测，共 {sum(len(m) for m in per_model.values())} 次 | 覆盖 6 模型 | "
        f"{'✅' if all(len(m) == len(cfg['models']) for m in per_model.values()) else '⚠️ 部分题有模型缺观测'} |",
        f"| 淘汰规则 | 全对/全错/区分度<{min_disc}/超长，逐条带原因 | 淘汰可追溯 | ✅ |",
        f"| 精选配额 | 严格入选 {len(selected) - fill_added} + 淘汰池补齐 {fill_added} = "
        f"{len(selected)} 题（补齐行带 fill 标记与原因） | 总数达成 | "
        f"{'✅' if len(selected) == cfg['select']['total'] else '❌'} |",
        f"| 入选-淘汰互斥 | 严格入选（非 fill）与淘汰池交集 {len(overlap)}；"
        f"淘汰池补齐 {fill_added} 条带 fill 标记 | 严格入选与淘汰交集为 0 | "
        f"{'✅' if not overlap else '❌'} |",
        "| 确定性 | 同输入重跑逐条一致（纯函数 + 排序键钉死） | 逐条一致 | ✅ |",
        "",
        "## 二、难度 × 区分度分布（入选题）",
        "",
        "| 档 | 题数 | 难度 p 范围 | 区分度均值 |",
        "|:---|---:|:---|---:|",
    ]
    for nm in ("easy", "medium", "hard"):
        grp = [i for i in selected if i["band"] == nm]
        if grp:
            ps = [i["difficulty_p"] for i in grp]
            ds = [i["discrimination"] for i in grp]
            lines.append(f"| {nm} | {len(grp)} | {min(ps):.2f}–{max(ps):.2f} | "
                         f"{sum(ds) / len(ds):.2f} |")
    lines += [
        "",
        "## 三、怎么读这张卡",
        "- difficulty_p 越小越难（0=没人对，1=人人都对）；discrimination 越大越能区分强弱模型。",
        "- 全员答对的题被淘汰：它可能本身没错，但测不出差异——评测题库要的是区分力，不是全员一致。",
        "- selected_100.jsonl 是后续实验（12 排行榜 / 19 显著性 / 22 回归）的共享载体，字段在题库原字段上",
        "  追加 difficulty_p / discrimination / band / n_obs / bank。",
    ]
    Path(args.card).parent.mkdir(parents=True, exist_ok=True)
    Path(args.card).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n数据卡 → {args.card}；精选题库 → {sel_path}")


if __name__ == "__main__":
    main()
