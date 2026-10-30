"""主动健康检查（gateway 实验 08）：后台探活任务，故障部署提前摘除。

被动信号（请求失败）要等流量打到坏部署才发现；主动探活按固定周期戳每个
部署的 /health，把「进程死了」的部署在流量感知之前摘出路由候选集——
kill 掉 llama-server 后 10 秒内，请求就不再被选到它（验收 ④ 的前半段）；
进程重启、探活恢复后自动回到候选集（后半段）。

探活路径按供应商种类映射：ollama 没有标准 /health，用 /api/version；
其余（llama-server/mock/mlx）用 /health。
"""
from __future__ import annotations

import asyncio
import time

import httpx

HEALTH_PATH = {"ollama": "/api/version"}  # 其余默认 /health


class HealthMonitor:
    def __init__(self, targets: dict[str, tuple[str, str]], interval: float = 5.0):
        """targets: alias → (base_url, provider_kind)。"""
        self.targets = targets
        self.interval = interval
        self.healthy: dict[str, bool] = {a: True for a in targets}
        self.last_check: dict[str, float] = {}
        self._client = httpx.AsyncClient(trust_env=False, timeout=3.0)
        self._task: asyncio.Task | None = None

    async def _probe_once(self) -> None:
        for alias, (base_url, kind) in self.targets.items():
            path = HEALTH_PATH.get(kind, "/health")
            ok = False
            try:
                r = await self._client.get(f"{base_url}{path}")
                ok = r.status_code == 200
            except httpx.HTTPError:
                ok = False
            if not ok and self.healthy[alias]:
                self.healthy[alias] = False  # 摘除即刻生效（不等下个周期）
            elif ok:
                self.healthy[alias] = True
            self.last_check[alias] = time.time()

    async def _loop(self) -> None:
        while True:
            try:
                await self._probe_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001  探活循环永不因单次异常死亡
                pass
            await asyncio.sleep(self.interval)

    def is_healthy(self, alias: str) -> bool:
        return self.healthy.get(alias, True)

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        await self._client.aclose()

    def snapshot(self) -> dict:
        return {a: {"healthy": h, "last_check": self.last_check.get(a)}
                for a, h in self.healthy.items()}
