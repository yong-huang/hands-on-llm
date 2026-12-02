"""question_drill.py — 追问演练抽题：从速答卡的问题清单里按权重抽 5 题（含 1 道系统设计、1 道精度/性能定位）。

用法：
  python question_drill.py                # 抽一轮 5 题
  python question_drill.py --rounds 2     # 抽两轮（第二轮避开第一轮抽过的题）
  python question_drill.py --list         # 只列题库
题库与 `results/stackqa_14_quick_answers.md` 的 30 问一一对应（Q1-Q30），权重按 JD 相关度标定。
"""
from __future__ import annotations

import argparse
import random

# (题号, 类别, 权重)——类别：design=系统设计 / locate=定位 / compat=兼容 / bench=性能 / proc=流程 / env=环境
BANK: list[tuple[int, str, int]] = [
    (1, "design", 3), (2, "design", 2), (3, "locate", 3), (4, "locate", 2), (5, "locate", 3),
    (6, "locate", 2), (7, "compat", 2), (8, "locate", 3), (9, "locate", 2), (10, "bench", 3),
    (11, "bench", 2), (12, "bench", 3), (13, "bench", 2), (14, "locate", 3), (15, "locate", 2),
    (16, "proc", 2), (17, "proc", 2), (18, "proc", 2), (19, "proc", 3), (20, "proc", 1),
    (21, "compat", 3), (22, "compat", 2), (23, "compat", 2), (24, "compat", 1), (25, "design", 3),
    (26, "design", 2), (27, "env", 2), (28, "env", 1), (29, "env", 2), (30, "design", 2),
]

TITLE = {
    1: "分层测试体系是什么、怎么切层", 2: "新芯片 bring-up 阶段的测试重点",
    3: "算子正确性测试框架怎么设计", 4: "算子测试的输入怎么设计",
    5: "容差 atol/rtol 怎么定", 6: "fp16 与 bf16 的区别与场景",
    7: "精度与速度的权衡怎么讲", 8: "模型输出乱码/精度不达标怎么定位",
    9: "逐层对拍为什么要拍到子模块", 10: "TTFT/TPOT/ITL/吞吐怎么定义",
    11: "MFU、利用率、吞吐的关系", 12: "性能回归怎么判",
    13: "基准测试的坑有哪些", 14: "慢 kernel 怎么排查",
    15: "profiler 交叉验证为什么必要", 16: "内存泄漏怎么测",
    17: "长稳测试怎么设计", 18: "故障注入挑哪些类型",
    19: "质量门禁怎么设计", 20: "缺陷不可复现怎么处理",
    21: "新模型接入怎么自动验", 22: "跨引擎为什么不能比逐字符一致率",
    23: "量化方案怎么评估", 24: "大海捞针测试怎么做",
    25: "vLLM 接新硬件要改什么", 26: "无卡 CI 怎么做",
    27: "CI 怎么分层", 28: "Jenkins 环境怎么做成代码",
    29: "Linux / RDMA 测试要会什么", 30: "Mac 替身栈的结论能直接搬真机吗",
}


def draw(round_no: int, used: set[int], rng: random.Random) -> list[int]:
    pool = [b for b in BANK if b[0] not in used] if used else BANK
    if len(pool) < 5:
        pool = BANK
    picked: list[int] = []
    for cat in ("design", "locate"):                      # 必含：1 道系统设计 + 1 道定位
        cands = [b for b in pool if b[1] == cat and b[0] not in picked]
        picked.append(rng.choices(cands, weights=[b[2] for b in cands], k=1)[0][0])
    rest = [b for b in pool if b[0] not in picked]
    picked += [b[0] for b in rng.choices(rest, weights=[b[2] for b in rest], k=3)]
    rng.shuffle(picked)
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for q, cat, w in BANK:
            print(f"Q{q:<3d} [{cat:<7s} w={w}] {TITLE[q]}")
        return 0
    rng = random.Random(args.seed)
    used: set[int] = set()
    for rnd in range(1, args.rounds + 1):
        picked = draw(rnd, used, rng)
        used |= set(picked)
        print(f"== 第 {rnd} 轮 ==")
        for q in picked:
            cat = next(c for n, c, _ in BANK if n == q)
            tag = {"design": "系统设计", "locate": "定位排查", "compat": "兼容性", "bench": "性能", "proc": "流程", "env": "环境"}[cat]
            print(f"  Q{q}（{tag}）：{TITLE[q]}")
        print("  回答口径：定义 → 原理 → 我在 Mac 上怎么做的（项目号+数字）→ 真机差异 → 可能的追问")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
