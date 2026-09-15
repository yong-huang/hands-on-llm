#!/usr/bin/env python
"""demo_clean_split.py — 领域数据集清洗、质检与切分。

用法：python demo_clean_split.py <输出数据目录> <configs/dataset_rules.yaml>
流水线：原始问答 → 规范化 chat 格式 → 近似去重 → 长度过滤 → 质检报告 → 切分
"""
import json
import os
import re
import sys

import yaml

from godot_raw_qa import PAIRS


def normalize(q: str) -> str:
    """问题归一化：去空白与中英文标点，用于近似去重。"""
    return re.sub(r"[\s，。？?！!：:、·（()\[\]\"'「」/.-]", "", q).lower()


def main() -> None:
    out_dir = os.path.expanduser(sys.argv[1])
    rules = yaml.safe_load(open(sys.argv[2]))
    os.makedirs(out_dir, exist_ok=True)

    # ── 第一关：规范化格式 ─────────────────────────────
    records, seen = [], set()
    dup, short, long = 0, 0, 0
    for q, a in PAIRS:
        key = normalize(q) if rules["rules"]["dedupe_normalize"] else q
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        if len(a) < rules["rules"]["answer_min_chars"]:
            short += 1
            continue
        if len(a) > rules["rules"]["answer_max_chars"]:
            long += 1
            continue
        records.append({
            "messages": [
                {"role": "system", "content": rules["system_prompt"]},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
        })

    # ── 质检统计 ────────────────────────────────────────
    lens = sorted(len(r["messages"][2]["content"]) for r in records)
    print(f"[1] 原始 {len(PAIRS)} 条 → 去重 -{dup} → 短答案 -{short} → 长答案 -{long} "
          f"→ 有效 {len(records)} 条")
    print(f"[2] 答案长度分布：最短 {lens[0]} / 中位 {lens[len(lens)//2]} / 最长 {lens[-1]} 字符")
    # 格式校验：三段式、角色正确、内容非空
    for r in records:
        m = r["messages"]
        assert len(m) == 3 and m[0]["role"] == "system" and m[1]["role"] == "user" \
            and m[2]["role"] == "assistant", f"格式错误：{m[1]['content'][:20]}"
        assert all(c["content"].strip() for c in m)
    print("[3] 格式校验：全部为 system/user/assistant 三段式，内容非空 ✓")

    # ── 切分：valid 与 test 间隔采样，避免相邻主题集中 ──
    sp = rules["split"]
    valid = records[:: len(records) // sp["valid"]][: sp["valid"]]
    rest = [r for r in records if r not in valid]
    test = rest[: sp["test"]]
    train = rest[sp["test"]:]
    assert len(valid) == sp["valid"], f"验证集不足：{len(valid)}"

    for name, data in [("train", train), ("valid", valid), ("test", test)]:
        path = os.path.join(out_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[4] {name}.jsonl：{len(data)} 条")
    print(f"\n切分完成：train {len(train)} / valid {len(valid)} / test {len(test)}")


if __name__ == "__main__":
    main()
