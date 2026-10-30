"""流式安全的响应变换（gateway 实验 19）：think 剥离、JSON 校验重试。

- think 剥离：Qwen3 的 `<think>…</think>` 可能被上游 chunk 切在任意字节边界
  （`<th` + `ink>`），状态机以「已见前缀」推进——只有确认不在 think 块内的
  文本才放行给客户端。状态：TEXT → MAYBE_OPEN(<) → IN_THINK → MAYBE_CLOSE(</)。
- JSON 模式校验：payload 带 response_format=json_object 时，非流式响应的
  content 必须是合法 JSON——非法自动重试一次（仅非流式；流式的重试边界在
  实验 07 已定义为「首字节提交前」）。
- 变换管线：可插拔（transform 列表），header x-keep-think: 1 透传原样。
"""
from __future__ import annotations

import json

OPEN_TAG = "<think>"
CLOSE_TAG = "</think>"


class ThinkStripper:
    """跨 chunk 的 think 块剥离状态机。

    核心难点：标签与正文都可能被切在任意字节边界（`<th`|`ink>`、`</th`|`ink>`）。
    策略：缓冲「可能与标签前缀重叠」的尾部，确认后再放行——放行条件是缓冲区
    不再是任何标签前缀的候选。
    """

    def __init__(self, strip: bool = True):
        self.strip = strip
        self.state = "TEXT"          # TEXT | IN_THINK | MAYBE_CLOSE
        self._buf = ""               # 尚未放行的尾部（标签前缀候选）

    def feed(self, text: str) -> str:
        """喂一段解码后的文本，返回可安全放行的部分。"""
        if not self.strip:
            return text
        self._buf += text
        out = []
        while self._buf:
            if self.state == "TEXT":
                idx = self._buf.find(OPEN_TAG)
                if idx >= 0:
                    out.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(OPEN_TAG):]
                    self.state = "IN_THINK"
                    continue
                # 可能是标签前缀的尾部要 hold（最长 OPEN_TAG-1 字符）
                keep = self._partial_suffix(self._buf, OPEN_TAG)
                if keep < len(self._buf):
                    out.append(self._buf[:len(self._buf) - keep])
                    self._buf = self._buf[len(self._buf) - keep:]
                break
            if self.state == "IN_THINK":
                idx = self._buf.find(CLOSE_TAG)
                if idx >= 0:
                    self._buf = self._buf[idx + len(CLOSE_TAG):]
                    self.state = "TEXT"
                    continue
                keep = self._partial_suffix(self._buf, CLOSE_TAG)
                if keep < len(self._buf):
                    self._buf = self._buf[len(self._buf) - keep:]
                break
        return "".join(out)

    @staticmethod
    def _partial_suffix(buf: str, tag: str) -> int:
        """buf 尾部有多少字符是 tag 的前缀（可能被下一 chunk 补全）。"""
        for keep in range(min(len(buf), len(tag) - 1), 0, -1):
            if tag.startswith(buf[-keep:]):
                return keep
        return 0

    def flush(self) -> str:
        """流结束：缓冲区里残留的文本（TEXT 态）或 think 残渣（IN_THINK 态）。

        TEXT 态残留是正文（被 hold 的潜在前缀没等来后续），放行；
        IN_THINK 态残留是未闭合的 think 块——丢弃（半截思考不该给客户端）。
        """
        buf, self._buf = self._buf, ""
        if self.state == "TEXT":
            return buf
        self.state = "TEXT"
        return ""


def validate_json(content: str) -> bool:
    try:
        json.loads(content)
        return True
    except (json.JSONDecodeError, ValueError):
        return False
