"""用量账本的结构化日志（gateway 实验 20）：每成功请求一行 JSON。

12 字段：request_id / key_name / model / deployment / strategy / stream /
ttft_ms / total_ms / est_prompt_tokens / prompt_tokens / completion_tokens /
ts。PII 字段经脱敏器消毒（实验 16 联动）；错误 100% 记录、成功按采样率记录
（sample 字段标记）。回放器（replay）从日志挑行重放请求。
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator


class UsageLogger:
    """JSONL 按天滚动日志。写入由网关在响应完成时触发（异步安全：同步 append）。"""

    FIELDS = ("request_id", "key_name", "model", "deployment", "strategy",
              "stream", "ttft_ms", "total_ms", "est_prompt_tokens",
              "prompt_tokens", "completion_tokens", "ts")

    def __init__(self, path: str, sample_rate: float = 1.0,
                 pii_sanitizer=None):
        self.path = path
        self.sample_rate = sample_rate
        self._pii = pii_sanitizer
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._day = self._today()

    @staticmethod
    def _today() -> str:
        return time.strftime("%Y-%m-%d")

    def _fh(self):
        day = self._today()
        if day != self._day:
            self._day = day
        return open(self.path, "a", encoding="utf-8")

    def log(self, **fields) -> None:
        # 采样：错误必记，成功按采样率
        sample = fields.pop("sample", True)
        if not sample or (not fields.get("error") and
                          time.monotonic() % 1 > self.sample_rate):
            if not fields.get("force"):
                return
        fields["ts"] = fields.get("ts") or time.strftime("%Y-%m-%dT%H:%M:%S")
        row = {k: fields.get(k) for k in self.FIELDS}
        row["sample"] = sample
        if self._pii is not None and fields.get("prompt_preview"):
            clean, _ = self._pii.sanitize(str(fields["prompt_preview"])[:120])
            row["prompt_preview"] = clean
        with self._fh() as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def replay_rows(path: str, request_id: str | None = None) -> Iterator[dict]:
    """回放器：按 request_id 过滤（None = 全部）。"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if request_id is None or row.get("request_id") == request_id:
                yield row
