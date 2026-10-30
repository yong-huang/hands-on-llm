"""PII 脱敏与还原（gateway 实验 16）：请求侧替换、响应侧还原。

- 五类中文 PII 正则：手机（11 位 + 1 开头校验）、身份证（18 位含校验位算法）、
  银行卡（Luhn 算法）、邮箱、IPv4；
- 占位符 `⟦PII_n⟧`：同一原文替换为同一编号（同值同号），响应侧按映射还原——
  上游看到的是脱敏文本，客户端看到的是原文；
- 流式实现用尾部缓冲：可能被 chunk 切断的尾部（最长匹配长度）hold 住不下发。

误检控制：银行卡要求 Luhn 通过（普通 16 位数字不误伤）、身份证要求校验位
正确、手机号要求 1[3-9] 开头——正则从严，宁可漏检不误检（漏检是安全问题，
误检是体验问题，护栏优先保体验的底线是不破坏正文）。
"""
from __future__ import annotations

import re

PLACEHOLDER = "⟦PII_{}⟧"


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _id_checksum_ok(digits17: str, check: str) -> bool:
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    table = "10X98765432"
    s = sum(int(d) * w for d, w in zip(digits17, weights))
    return table[s % 11] == check.upper()


RE_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
RE_ID = re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")
RE_BANK = re.compile(r"(?<!\d)(\d{15,19})(?!\d)")  # 15 位老 Visa 也算
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_IPV4 = re.compile(r"(?<!\d)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?!\d)")


class PIISanitizer:
    """请求侧脱敏 + 响应侧还原。同值同号：映射表按原文内容索引。"""

    PATTERNS = [
        ("email", RE_EMAIL),
        ("id", RE_ID),
        ("bank", RE_BANK),
        ("phone", RE_PHONE),
        ("ipv4", RE_IPV4),
    ]

    def __init__(self) -> None:
        self._mapping: dict[str, str] = {}   # 原文 → 占位符
        self._counter = 0

    def _placeholder_for(self, text: str) -> str:
        if text not in self._mapping:
            self._counter += 1
            self._mapping[text] = PLACEHOLDER.format(self._counter)
        return self._mapping[text]

    @staticmethod
    def _is_bank(text: str) -> bool:
        return text.isdigit() and _luhn_ok(text)

    @staticmethod
    def _is_id(text: str) -> bool:
        return _id_checksum_ok(text[:17], text[17])

    def _match_valid(self, kind: str, text: str) -> bool:
        if kind == "bank":
            return self._is_bank(text)
        if kind == "id":
            return self._is_id(text)
        if kind == "ipv4":
            return all(0 <= int(octet) <= 255
                       for octet in text.split("."))
        return True

    def sanitize(self, content: str) -> tuple[str, dict[str, str]]:
        """返回 (脱敏文本, 本次的 原文→占位符 映射)。"""
        spanned: list[tuple[int, int, str, str]] = []
        for kind, pattern in self.PATTERNS:
            for m in pattern.finditer(content):
                text = m.group(0)
                if self._match_valid(kind, text):
                    spanned.append((m.start(), m.end(), text, kind))
        if not spanned:
            return content, {}
        # 重叠区间：先到先得（按起点排序，跳过与已选区间重叠的）
        spanned.sort()
        chosen, last_end = [], -1
        for s, e, text, kind in spanned:
            if s >= last_end:
                chosen.append((s, e, text))
                last_end = e
        out, mapping, pos = [], {}, 0
        for s, e, text in chosen:
            out.append(content[pos:s])
            ph = self._placeholder_for(text)
            mapping[text] = ph
            out.append(ph)
            pos = e
        out.append(content[pos:])
        return "".join(out), mapping

    def restore(self, content: str, mapping: dict[str, str]) -> str:
        """响应侧还原：占位符 → 原文。"""
        for original, ph in mapping.items():
            content = content.replace(ph, original)
        return content

    def full_mapping(self) -> dict[str, str]:
        return dict(self._mapping)
