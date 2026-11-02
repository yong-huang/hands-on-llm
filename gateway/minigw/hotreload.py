"""Admin API 与配置热更新（gateway 实验 23）。

三件事：
- Admin API：/admin/* 路由（独立 admin token 鉴权），key CRUD + 配置热加载触发；
- 热更新：模板注册表 / models.yaml 修改后原子切换内部状态（不重启进程），
  坏配置拒绝加载（旧配置继续服务）+ 返回明确错误；
- 优雅重载：在途请求用旧配置跑完，新请求用新配置。

配置来源：--admin-token 启用 admin 路由（不设则 404）。
热更新通过 mtime 轮询（简化，不引 watchdog）+ 手动 POST /admin/reload 触发。
"""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
import time
from pathlib import Path

import yaml


class AdminTokenStore:
    """独立于业务 key 的 admin token（哈希比对，不落明文）。"""

    def __init__(self, token: str):
        self._hash = hashlib.sha256(token.encode()).hexdigest()

    def verify(self, token: str) -> bool:
        return secrets.compare_digest(
            hashlib.sha256(token.encode()).hexdigest(), self._hash)


class HotReloader:
    """配置文件热加载：mtime 轮询 + 回调通知（手动 reload 也走同一通道）。

    reload() 流程：读文件 → yaml.safe_load → 交给 validator（外部闭包）→
    成功则原子替换 self.current；失败则保留旧配置并返回错误信息。
    """

    def __init__(self, paths: dict[str, str], validator: callable,
                 poll_interval: float = 2.0):
        self.paths = paths            # name → file_path
        self.validator = validator    # (name, raw_dict) → new_state or raise
        self.poll_interval = poll_interval
        self.current: dict[str, any] = {}   # name → 加载后的状态对象
        self._mtimes: dict[str, float] = {}
        self._lock = threading.Lock()
        self._task = None
        self.last_error: dict[str, str] = {}
        self.reload_count = 0

    def load_all(self) -> list[str]:
        """启动时加载全部配置；返回错误列表（空 = 全部成功）。"""
        errors = []
        for name, path in self.paths.items():
            try:
                self._load_one(name, path)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        return errors

    def _load_one(self, name: str, path: str) -> None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        new_state = self.validator(name, raw)
        with self._lock:
            self.current[name] = new_state
            self._mtimes[name] = Path(path).stat().st_mtime
            self.reload_count += 1

    def check_and_reload(self) -> dict[str, str]:
        """mtime 轮询入口；返回 {name: error}（空 = 无变更或全部成功）。"""
        errors = {}
        for name, path in self.paths.items():
            p = Path(path)
            if not p.exists():
                continue
            mtime = p.stat().st_mtime
            if self._mtimes.get(name) == mtime:
                continue
            try:
                self._load_one(name, path)
            except Exception as exc:
                errors[name] = str(exc)
                # 保留旧配置继续服务
        return errors

    def reload_one(self, name: str) -> str | None:
        """手动触发单个配置重载；返回错误（None = 成功）。"""
        path = self.paths.get(name)
        if not path:
            return f"unknown config: {name}"
        try:
            self._load_one(name, path)
            return None
        except Exception as exc:
            return str(exc)

    def start_polling(self, loop) -> None:
        """启动后台轮询任务（FastAPI lifespan 内调用）。"""
        async def _poll():
            while True:
                await asyncio.sleep(self.poll_interval)
                errs = self.check_and_reload()
                for name, err in errs.items():
                    print(json.dumps({"event": "hot_reload_error",
                                      "config": name, "error": err}),
                          flush=True)
        import asyncio
        self._task = loop.create_task(_poll())

    def stop_polling(self) -> None:
        if self._task:
            self._task.cancel()


def key_crud(store, action: str, **kw) -> dict:
    """Admin API 的 key CRUD 操作封装。"""
    if action == "create":
        plain = store.create(kw["name"], kw.get("models", ["*"]),
                             days=kw.get("days"),
                             rpm=kw.get("rpm"), tpm=kw.get("tpm"),
                             budget=kw.get("budget"))
        return {"key": plain, "name": kw["name"]}
    if action == "disable":
        ok = store.disable(kw["key"])
        return {"ok": ok}
    if action == "rotate":
        new = store.rotate(kw["key"])
        return {"key": new} if new else {"error": "not found"}
    if action == "list":
        return {"keys": store.list_keys()}
    return {"error": f"unknown action: {action}"}
