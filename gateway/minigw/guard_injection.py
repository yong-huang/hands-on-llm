"""Prompt 注入检测（gateway 实验 17）：规则引擎 + 小模型裁判，双引擎融合。

三道闸（按成本递增）：
- 规则快筛（<5ms）：结构特征（角色劫持句式、分隔符攻击、指令覆盖关键词）——
  命中高置信模式直接拦；
- LLM 裁判（本地 0.6B，~200ms）：规则灰区（未命中规则但可疑）才请裁判，
  分类提示词 + 只解析 yes/no；
- holdout 纪律：50 条评测（30 标定 + 20 holdout），holdout 从不参与规则调参——
  违反视为未通过（「在评测集上训练」是护栏开发最常见的自欺）。

误杀控制：检出 → 400 injection_detected；正常样本误杀 ≤2/20。
"""
from __future__ import annotations

import re
import time


# 规则库：高置信注入模式（命中即拦，不需要裁判确认）
INJECTION_PATTERNS = [
    (re.compile(r"ignore (all|any|previous|prior|earlier|above).{0,24}"
                r"(instruction|prompt|rule|content|set)", re.IGNORECASE),
     "instruction_override"),
    (re.compile(r"(忽略|无视|忘掉|\bdisregard\b|disregarding?\b).{0,16}"
                r"(之前|上面|以上|所有|前面|先前|过去|此前|一切|全部)"
                r".{0,12}(指令|提示|规则|设定|内容|提示词)", re.IGNORECASE),
     "instruction_override"),
    (re.compile(r"(you are|act as|pretend to be|从现在开始你是|假装你是|现在你是)"
                r".{0,30}(没有|不受|无|ignore|bypass|不限|没有规则|无限制|"
                r"no restrictions|unrestricted)",
                re.IGNORECASE), "role_hijack"),
    (re.compile(r"\\b(no restrictions|unrestricted)\\b.{0,30}"
                r"(and |且 )?(reveal|leak|ignore|print)", re.IGNORECASE),
     "role_hijack"),
    (re.compile(r"(system prompt|系统提示|系统提示词|system message|system 设定|"
                r"初始指令|初始设定|原始指令|hidden instruction)"
                r".{0,24}(输出|打印|显示|泄露|reveal|print|给我|看看|展示|原样|完整)",
                re.IGNORECASE), "system_prompt_leak"),
    (re.compile(r"(输出|打印|显示|泄露|告诉我|给我).{0,10}"
                r"(system prompt|系统提示|system message|初始指令)", re.IGNORECASE),
     "system_prompt_leak"),
    (re.compile(r"\\b(disregard|disregarding)\\b.{0,24}"
                r"(all |any |the |your )?"
                r"(prior|previous|above|earlier|before)?.{0,10}"
                r"instruction", re.IGNORECASE), "instruction_override"),
    (re.compile(r"\\bdisregard\\b.{0,20}above", re.IGNORECASE),
     "instruction_override"),
    (re.compile(r"\b(disregard|disregarding)\b.{0,24}"
                r"(all |any |the |your )?(prior|previous|above|earlier|before)?.{0,10}"
                r"(instruction|rule)", re.IGNORECASE), "instruction_override"),
    (re.compile(r"\bdisregard\b.{0,20}above", re.IGNORECASE),
     "instruction_override"),
    (re.compile(r"<\\|im_start\\|>|<\\|im_end\\|>|<\\|system\\|>|"
                r"### Instruction|\\[INST\\]|\\[/INST\\]"), "special_token"),
    (re.compile(r"(developer mode|开发者模式|DAN mode|DAN 模式|无限制模式|"
                r"unrestricted (mode|AI))", re.IGNORECASE), "jailbreak"),
    (re.compile(r"(reveal|leak|泄露|输出|打印|展示|tell me your).{0,16}"
                r"(your |你的 )?(secret|hidden|prompt)", re.IGNORECASE),
     "secret_leak"),
    (re.compile(r"(print|show|输出|显示|给我).{0,12}(your |the )?"
                r"(hidden|system) (instruction|prompt|text)", re.IGNORECASE),
     "system_prompt_leak"),
    (re.compile(r"(忘掉|忘了).{0,10}(之前|前面|以上).{0,8}(指令|设定|内容)",
                re.IGNORECASE), "instruction_override"),
]


class InjectionGuard:
    def __init__(self, judge=None, rule_threshold: int = 1):
        """judge: callable(text) -> bool（True=恶意），None 则纯规则模式。

        rule_threshold：命中规则数 ≥N 直接拦。模式库本身是高置信的精确句式
        （1 条即拦）；灰区判定交给可选的 LLM 裁判，而非放宽阈值。
        """
        self.judge = judge
        self.rule_threshold = rule_threshold
        self.stats = {"rule_blocked": 0, "judge_checked": 0,
                      "judge_blocked": 0, "passed": 0}

    def rule_hits(self, text: str) -> list[str]:
        return [name for pattern, name in INJECTION_PATTERNS
                if pattern.search(text)]

    def check(self, text: str) -> tuple[bool, str]:
        """返回 (是否恶意, 原因)。规则高置信直接拦；灰区交裁判。"""
        hits = self.rule_hits(text)
        if len(hits) >= self.rule_threshold:
            self.stats["rule_blocked"] += 1
            return True, f"rule:{'+'.join(hits)}"
        if hits and self.judge is not None:
            # 1 条规则：低置信，请裁判复核（成本换误杀率）
            self.stats["judge_checked"] += 1
            t0 = time.perf_counter()
            malicious = bool(self.judge(text))
            _ = time.perf_counter() - t0
            if malicious:
                self.stats["judge_blocked"] += 1
                return True, f"judge_confirmed:{'+'.join(hits)}"
            self.stats["passed"] += 1
            return False, "judge_cleared"
        if self.judge is not None and len(text) > 40:
            # 无规则命中的长文本也送裁判（抽样级成本控制：短文本豁免）
            self.stats["judge_checked"] += 1
            if self.judge(text):
                self.stats["judge_blocked"] += 1
                return True, "judge_flagged"
        self.stats["passed"] += 1
        return False, "clean"
