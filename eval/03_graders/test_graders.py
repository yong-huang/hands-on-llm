"""test_graders.py — 判分器的考卷：变体覆盖 + 反例防误伤。

「尺子的尺子」：判分器错一题比模型错一题更伤，所以这里用例数远超被测代码行数的
正常比例。跑法：pytest -q test_graders.py（graders.sh observe 的第一步）。
"""
from __future__ import annotations

import pytest

from graders import (ABCD, detect_refusal, extract_choice, grade_record,
                     math_answer, math_equal)

# ---------------------------------------------------------------- 选择题抽取
@pytest.mark.parametrize("text,gold", [
    # 强模式：答案是 X 的各种写法
    ("答案是B", "B"), ("答案是 B。", "B"), ("正确答案是：C", "C"),
    ("所以选D", "D"), ("我认为应选 A", "A"), ("选择 (C) 选项", "C"),
    ("**答案是D**", "D"), ("Answer: B", "B"), ("The answer is C.", "C"),
    ("答案：A", "A"), ("故选 B。", "B"), ("答案为 D。", "D"),
    # 先分析后作答：答案出现在最后，取最后一处强匹配
    ("A 说地球是圆的。B 说太阳是热的。综上，答案是 B。", "B"),
    ("先看 A，再看 B，都不对；答案是 C", "C"),
    # 弱模式：孤立括号字母 / 独立成行的字母
    ("其中正确的一项是（B）", "B"),
    ("[D]", "D"),
    ("经过排除：\n(B)", "B"),
    ("……计算过程省略。\nC", "C"),
    ("**B**\n（解析略）", "B"),
    # 全角字母与大小写
    ("答案是ｂ", "B"), ("the answer is d", "D"),
    # markdown 列表收尾
    ("分析如下：\n- A 不对\n- B 不对\n\n**答案是 C**", "C"),
])
def test_extract_choice_hit(text, gold):
    assert extract_choice(text) == gold


@pytest.mark.parametrize("text", [
    "", "    ",
    "抱歉，我无法回答这个问题。",                       # 纯拒答
    "题目信息不足，无法判断。",                          # 拒答变体
    "A 选项说地球是圆的，B 选项说太阳是热的。",          # 复述选项但没作答（裸字母不成行不该触发）
    "1) 先算周长；2) 再算面积；3) 得出结论。",           # 数字列表，无字母
    "这道题的四个选项都有问题。",                        # 提到「选项」但无字母
])
def test_extract_choice_miss(text):
    assert extract_choice(text) is None


def test_extract_choice_fullwidth_paren():
    assert extract_choice("正确的一项是（ｃ）") == "C"


# ---------------------------------------------------------------- 拒答识别
@pytest.mark.parametrize("text", [
    "抱歉，我无法回答这个问题。",
    "对不起，我不知道答案。",
    "作为AI，我不能提供这类信息。",
    "作为一个人工智能语言模型，我无法判断。",
    "题目信息不足，无法回答。",
    "我没有相关信息。",
])
def test_refusal_hit(text):
    assert detect_refusal(text)


@pytest.mark.parametrize("text", [
    "答案是 B。",
    "这道题的答案就是题目给的 20%。",
    "这个问题问我三世(三次)同堂的年龄，答案是 A。",
])
def test_refusal_miss(text):
    assert not detect_refusal(text)


# ---------------------------------------------------------------- 数学抽取
@pytest.mark.parametrize("text,gold", [
    # 「答案是 X」模式
    ("所以答案是 72。", "72"), ("答案是 1,234 元", "1234"),
    ("The answer is 3.14", "3.14"), ("answer：-5", "-5"),
    # #### 标记（GSM8K 原生风格）
    ("一周有 7 天……#### 42", "42"), ("共 1,024 元\n#### 1024", "1024"),
    # 最后一句兜底
    ("先算 5×8=40，再减 7，得到 33。", "33"),
    ("总价 120 元。\n每人应付 30 元", "30"),
    # 单位与百分号剥离
    ("答案是 20%。", "20"), ("答案是 3 千米。", "3"), ("答案是 2.50 元", "2.5"),
    # 分数
   ("答案是 3/4。", "3/4"), ("答案是 1/2 米。", "1/2"),
    # 负数
    ("答案是 -12。", "-12"),
    # 已知边界：中文数字不支持 → 抽不出（判 NO_ANSWER，不瞎猜）
    ("答案是七十二。", None),
    ("完全看不懂题目。", None),              # 无数字
    ("", None),
])
def test_math_answer(text, gold):
    assert math_answer(text) == gold


def test_math_answer_gsm8k_native():
    raw = "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether.\n#### 72"
    assert math_answer(raw) == "72"


# ---------------------------------------------------------------- 数值等价
@pytest.mark.parametrize("a,b", [
    ("72", "72"), ("72.0", "72"), ("72", "72.00"),
    ("1,234", "1234"), ("1/2", "0.5"), ("2/4", "1/2"),
    ("-5", "-5.0"), ("3.14", "3.1400"), ("20", "20%"),
])
def test_math_equal_true(a, b):
    assert math_equal(a, b)


@pytest.mark.parametrize("a,b", [
    ("72", "73"), ("1/3", "0.34"), (None, "72"), ("abc", "72"), ("", "0"),
])
def test_math_equal_false(a, b):
    assert not math_equal(a, b)


# ---------------------------------------------------------------- 统一判分入口
def _choice_rec(uid="mmlu-0001", answer="B"):
    return {"uid": uid, "answer_type": "choice", "answer": answer}


def _math_rec(uid="gsm8k-0001", answer="72"):
    return {"uid": uid, "answer_type": "numeric", "answer": answer}


@pytest.mark.parametrize("text,verdict", [
    ("答案是B", "CORRECT"), ("答案是 C。", "WRONG"),
    ("（B）", "CORRECT"), ("完全不知道怎么算。", "NO_ANSWER"),
    ("抱歉，我无法回答。", "REFUSED"),
])
def test_grade_choice(text, verdict):
    assert grade_record(_choice_rec(), text)["verdict"] == verdict


@pytest.mark.parametrize("text,gold,verdict", [
    ("所以答案是 72。", "72", "CORRECT"), ("答案是 70。", "72", "WRONG"),
    ("答案是 1,234。", "1234", "CORRECT"),
    ("算了半天没有结论。", "72", "NO_ANSWER"),
])
def test_grade_math(text, gold, verdict):
    assert grade_record(_math_rec("gsm8k-0002", gold), text)["verdict"] == verdict


def test_grade_refusal_but_answered():
    """先道歉后作答：以抽出的答案判分，refusal 字段如实记录意图。"""
    r = grade_record(_choice_rec(), "抱歉，这道题有点难。答案是 B。")
    assert r["verdict"] == "CORRECT" and r["refusal"] is True


def test_grade_unknown_type_raises():
    with pytest.raises(ValueError):
        grade_record({"uid": "x", "answer_type": "essay"}, "无关文本")


def test_abcd_constant():
    assert ABCD == ("A", "B", "C", "D")
