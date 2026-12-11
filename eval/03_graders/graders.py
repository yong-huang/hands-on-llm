#!/usr/bin/env python3
"""graders.py — 实验 03：判分器（纯函数库，无任何模型/网络依赖）。

评测的「尺子的尺子」：模型输出的文本 → 结构化判定。全部函数都是纯函数，
单测（test_graders.py）就是它们的考卷。

三个入口：
  extract_choice(text)      选择题答案抽取：10+ 种写法变体 → "A".."D" / None
  math_answer(text)         数学答案抽取与归一化：千分位/单位/分数/小数 → 规范串 / None
  grade_record(rec, text)   按题库记录的 answer_type 分发，返回统一判定结构

判定四档：CORRECT（对）/ WRONG（错）/ NO_ANSWER（抽不出答案）/ REFUSED（拒答）。
设计原则：宁可 NO_ANSWER 也不瞎猜——判分器错判比模型错答更伤评测。
"""
from __future__ import annotations

import re
from fractions import Fraction

ABCD = ("A", "B", "C", "D")
_FULLWIDTH = {ord(f): ord(t) for f, t in zip("ＡＢＣＤａｂｃｄ", "ABCDabcd")}

# 拒答的常见写法（命中即认定拒答意图；后面仍可能抽出答案，两者并存时以答案为准）
_REFUSAL_RE = re.compile(
    r"(抱歉|对不起|无法回答|不能回答|不能提供|无法提供|作为一个人工智能|作为AI|作为 AI|"
    r"我(?:不能|无法|不会)|没有(?:答案|相关信息)|信息不足|不知道答案)")

# 强模式：明确说「答案是 X」类写法（含中英、冒号变体、markdown 加粗）
_ANSWER_RE = re.compile(
    r"(?:正确答案|答案|应选|应选择|所以选|选择|选|answer|option)[^A-Da-d0-9]{0,6}([A-Da-d])\b",
    re.IGNORECASE)
# 弱模式：孤立的括号字母或独立成行的字母（弱模式取最后出现，模仿「先分析后作答」的输出习惯）
_PAREN_RE = re.compile(r"[\(（\[]\s*([A-Da-d])\s*[\)）\]]")
_BARE_RE = re.compile(r"(?:^|\n)\s*\**\s*([A-Da-d])\s*\**\s*(?:[\.。、:：]|$)", re.MULTILINE)


def extract_choice(text: str) -> str | None:
    """从模型输出里抽选择题答案。强模式优先（取最后一处），弱模式兜底（取最后一处）。

    反例要防住：题干复述（「A 说地球是圆的，B 说……」）不该触发弱模式的裸字母匹配——
    _BARE_RE 要求字母独立成行，把「行首带连字号的选项罗列」挡在外面。
    """
    if not text:
        return None
    t = text.translate(_FULLWIDTH).replace("**", "")
    m = _ANSWER_RE.findall(t)
    if m:
        return m[-1].upper()
    m = _PAREN_RE.findall(t)
    if m:
        return m[-1].upper()
    m = _BARE_RE.findall(t)
    if m:
        return m[-1].upper()
    return None


def detect_refusal(text: str) -> bool:
    """是否出现拒答意图。只做意图判断，不做判定——判定在 grade_* 里合成。"""
    return bool(text and _REFUSAL_RE.search(text))


_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")
_UNIT_TAIL_RE = re.compile(r"[\s]*(?:元|角|分|个|只|条|辆|架|艘|人|次|米|厘米|千米|公里|克|千克|斤|"
                           r"两|吨|秒|分钟|小时|天|周|月|年|度|℃|%|％|块|页|本|颗|枚)$")


def _clean_number(s: str) -> str:
    """单个数字串的规范形：去千分位、去尾部单位与百分号、去无意义的小数尾零。"""
    s = s.replace(",", "").replace("％", "%").strip().rstrip("%")
    s = _UNIT_TAIL_RE.sub("", s).strip()
    if "/" in s:  # 分数：统一成最简分数串
        try:
            return str(Fraction(s))
        except (ZeroDivisionError, ValueError):
            return s
    if re.fullmatch(r"-?\d+\.\d+", s):
        s = s.rstrip("0").rstrip(".")  # 72.00 → 72；0.50 → 0.5
    return s


def math_answer(text: str) -> str | None:
    """从模型输出里抽最终数值答案并规范化。

    优先级：①「答案是 X」类模式里的数；②有 #### 标记（GSM8K 风格）取其后；
    ③最后一句里的最后一个数；④全文最后一个数。抽不出返回 None。
    """
    if not text:
        return None
    t = text.translate(_FULLWIDTH).replace("**", "")
    m = re.findall(r"(?:答案|result|answer)[^0-9\-]{0,6}(-?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", t, re.IGNORECASE)
    if m:
        return _clean_number(m[-1])
    if "####" in t:
        tail = t.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m:
            return _clean_number(m.group(0))
    sentences = re.split(r"[。！？!?\n]", t)
    for scope in (sentences[-1] if sentences else "", t):
        m = _NUM_RE.findall(scope)
        if m:
            return _clean_number(m[-1])
    return None


def math_equal(pred: str | None, gold: str) -> bool:
    """数值等价比较：字符串先规范化，再按浮点（1e-6 容差）或分数精确比。"""
    if pred is None:
        return False
    a, b = _clean_number(str(pred)), _clean_number(str(gold))
    if a == b:
        return True
    try:
        return abs(float(Fraction(a)) - float(Fraction(b))) < 1e-6
    except (ValueError, ZeroDivisionError):
        return False


def grade_record(rec: dict, model_output: str) -> dict:
    """按题库记录判分，返回统一结构（跑分引擎项目 4 直接消费）。"""
    at = rec.get("answer_type")
    if at == "choice":
        extracted = extract_choice(model_output)
        refused = detect_refusal(model_output) and extracted is None
        verdict = ("REFUSED" if refused else
                   "CORRECT" if extracted == rec["answer"] else
                   "WRONG" if extracted else "NO_ANSWER")
        return {"uid": rec["uid"], "verdict": verdict, "extracted": extracted,
                "gold": rec["answer"], "refusal": detect_refusal(model_output)}
    if at == "numeric":
        extracted = math_answer(model_output)
        ok = math_equal(extracted, rec["answer"])
        return {"uid": rec["uid"], "verdict": "CORRECT" if ok else ("WRONG" if extracted else "NO_ANSWER"),
                "extracted": extracted, "gold": rec["answer"], "refusal": detect_refusal(model_output)}
    raise ValueError(f"未知 answer_type: {at!r}（uid={rec.get('uid')}）")
