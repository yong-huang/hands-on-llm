"""Token 计数与用量账本（gateway 实验 12）。

- TokenCounter：transformers 离线加载本地 Qwen tokenizer 做 prompt 预估——
  与 ollama/llama.cpp 同族分词器，内容 token 数与上游 usage 同口径；
  上游的 prompt_tokens 还含 chat-template 固定开销（角色标记等），由调用方
  用首个样本校准为常量。
- TokenLedger：sqlite 账本（每成功请求一行：预估/实际上游 usage 并排落库），
  /internal/ledger/stats 汇总对账。
- 上下文守卫：预估 prompt 超过 max_ctx → 400 context_length_exceeded，
  上游零调用；max_tokens 超出剩余窗口时钳制到剩余量。
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (
    request_id        TEXT PRIMARY KEY,
    key_name          TEXT,
    model             TEXT,
    deployment        TEXT,
    est_prompt_tokens INTEGER,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    total_tokens      INTEGER,
    status            INTEGER,
    ts                REAL
);
"""


class TokenCounter:
    """本地 Qwen tokenizer 预估器；加载失败退化为 len/3 启发式。"""

    def __init__(self, tokenizer_dir: str | None):
        self._tok = None
        self._heuristic = False
        if tokenizer_dir:
            try:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(tokenizer_dir)
            except Exception:  # noqa: BLE001  回退启发式，不阻断网关启动
                self._tok = None
        if self._tok is None:
            self._heuristic = True

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        if self._heuristic:
            return max(1, math.ceil(len(text) / 3))
        return len(self._tok(text)["input_ids"])

    def estimate_messages(self, messages: list[dict]) -> int:
        return sum(self.count_text(m.get("content", "")) for m in messages)


class TokenLedger:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def record(self, request_id: str, key_name: str, model: str, deployment: str,
               est_prompt: int, usage: dict | None, status: int) -> None:
        u = usage or {}
        self.conn.execute(
            "INSERT OR REPLACE INTO ledger (request_id, key_name, model, deployment,"
            " est_prompt_tokens, prompt_tokens, completion_tokens, total_tokens,"
            " status, ts) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (request_id, key_name, model, deployment, est_prompt,
             u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
             u.get("total_tokens", 0), status, time.time()))
        self.conn.commit()

    def totals(self) -> dict:
        row = self.conn.execute(
            "SELECT COUNT(*) n, SUM(prompt_tokens) p, SUM(completion_tokens) c,"
            " SUM(total_tokens) t FROM ledger").fetchone()
        return {"rows": row["n"], "prompt_tokens": row["p"] or 0,
                "completion_tokens": row["c"] or 0, "total_tokens": row["t"] or 0}

    def rows(self, limit: int = 200) -> list[dict]:
        rs = self.conn.execute(
            "SELECT * FROM ledger ORDER BY ts LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rs]


def usage_of(result: Any) -> dict | None:
    """从统一响应里取 usage（非流式）；缺失返回 None。"""
    try:
        u = result.get("usage")
        return dict(u) if u else None
    except AttributeError:
        return None


def extract_key_name(key_hash_prefix: str = "", key_name: str = "") -> str:
    return key_name or key_hash_prefix[:8] or "anonymous"


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)
