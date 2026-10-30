"""虚拟 API Key 存储（gateway 实验 04）：标准库 sqlite3，无 ORM。

安全模型：
- 明文只在 create/rotate 的返回瞬间存在一次，库里只落 SHA-256；
- 鉴权 = 对来路 key 做同样哈希再查表——库被拖走也拿不到可用 key；
- 字段：模型白名单（JSON 数组，["*"] 不限）、过期时间、禁用位；
- 网关是单进程事件循环，sqlite 连接无需跨线程（注释即契约，实验 24 多实例时重审）。
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import time
from dataclasses import dataclass

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    key_hash   TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    models     TEXT NOT NULL,
    expires_at REAL NOT NULL,
    disabled   INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    rotated_to TEXT,
    rpm        REAL,
    tpm        REAL,
    budget     REAL
);
"""


def _hash(key_plain: str) -> str:
    return hashlib.sha256(key_plain.encode()).hexdigest()


@dataclass
class VerifyResult:
    ok: bool
    reason: str          # ok / missing / invalid / key_disabled / key_expired / model_forbidden
    name: str = ""
    key_hash: str = ""
    rpm: float | None = None
    tpm: float | None = None
    budget: float | None = None


class KeyStore:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # ---- 管理面 -------------------------------------------------------------

    def create(self, name: str, models: list[str], days: float | None = None,
               rpm: float | None = None, tpm: float | None = None,
               budget: float | None = None) -> str:
        """返回明文 key（唯一一次）；days=None 永不过期，days<=0 可造已过期 key。"""
        key_plain = f"gw-{secrets.token_hex(32)}"
        expires_at = 0.0 if days is None else time.time() + days * 86400
        self.conn.execute(
            "INSERT INTO api_keys (key_hash, name, models, expires_at, disabled,"
            " created_at, rpm, tpm, budget) VALUES (?,?,?,?,0,?,?,?,?)",
            (_hash(key_plain), name, json.dumps(models), expires_at, time.time(),
             rpm, tpm, budget))
        self.conn.commit()
        return key_plain

    def disable(self, key_plain: str) -> bool:
        cur = self.conn.execute("UPDATE api_keys SET disabled=1 WHERE key_hash=?",
                                (_hash(key_plain),))
        self.conn.commit()
        return cur.rowcount > 0

    def rotate(self, key_plain: str, models: list[str] | None = None) -> str | None:
        """旧 key 立即禁用并指向新 key；新 key 白名单默认继承。返回新明文。"""
        row = self.conn.execute(
            "SELECT name, models FROM api_keys WHERE key_hash=?",
            (_hash(key_plain),)).fetchone()
        if row is None:
            return None
        new_plain = self.create(row["name"],
                                models if models is not None else json.loads(row["models"]))
        self.conn.execute(
            "UPDATE api_keys SET disabled=1, rotated_to=? WHERE key_hash=?",
            (_hash(new_plain), _hash(key_plain)))
        self.conn.commit()
        return new_plain

    def list_keys(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT key_hash, name, models, expires_at, disabled, created_at"
            " FROM api_keys ORDER BY created_at").fetchall()
        return [{"key_prefix": r[0][:8], "name": r[1], "models": r[2],
                 "expired": bool(r[3] and r[3] < time.time()), "disabled": bool(r[4])}
                for r in rows]

    # ---- 数据面 -------------------------------------------------------------

    def verify(self, key_plain: str, model: str | None) -> VerifyResult:
        if not key_plain:
            return VerifyResult(False, "missing")
        row = self.conn.execute("SELECT * FROM api_keys WHERE key_hash=?",
                                (_hash(key_plain),)).fetchone()
        if row is None:
            return VerifyResult(False, "invalid")
        if row["disabled"]:
            return VerifyResult(False, "key_disabled")
        if row["expires_at"] and row["expires_at"] < time.time():
            return VerifyResult(False, "key_expired")
        allowed = json.loads(row["models"])
        if model is not None and model not in allowed and "*" not in allowed:
            return VerifyResult(False, "model_forbidden", row["name"])
        # 关键字构造：VerifyResult 的字段在 schema 演进中插过队（name），
        # 位置参数曾把 budget 装进 tpm——实验 13 的预算闸因此静默失效
        return VerifyResult(True, "ok", name=row["name"], key_hash=row["key_hash"],
                            rpm=row["rpm"], tpm=row["tpm"], budget=row["budget"])
