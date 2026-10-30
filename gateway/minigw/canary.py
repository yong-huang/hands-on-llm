"""金丝雀发布（gateway 实验 11）：粘性分流、影子模式与自动暂停。

三种形态（POST /internal/canary 动态切换，无需重启）：
- off：无金丝雀行为，注册表顺序即路由；
- shadow（影子）：客户端 100% 收 stable 应答，请求的副本同时发往 canary 部署
  （fire-and-forget，应答丢弃只计数）——用生产流量验证新部署而不冒任何风险；
- canary：按 client key 的哈希把流量分桶——hash(key) % 100 < weight 的 key 走
  canary。哈希分桶天然粘性：同一 key 永远落同一桶（验收 ① 的零漂移依据）。

自动暂停：canary 侧最近 N 个请求的错误率超阈值 → 立即 weight=0 并标记 paused
——放量暂停、流量全部回滚 stable。canary 侧的残余失败由韧性层（07）的回退链
吸收（canary 失败 → fallback stable），客户端无感。
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from collections import deque

DEFAULT_WINDOW = 30
DEFAULT_ERROR_THRESHOLD = 0.30


class CanaryManager:
    def __init__(self, window: int = DEFAULT_WINDOW,
                 error_threshold: float = DEFAULT_ERROR_THRESHOLD):
        self.window_size = window
        self.error_threshold = error_threshold
        self._configs: dict[str, dict] = {}
        self._stats: dict[str, dict] = {}

    # ---- 配置面 -------------------------------------------------------------

    def set_config(self, model: str, stable: str, canary: str,
                   weight: int, mode: str) -> dict:
        if mode not in ("off", "shadow", "canary"):
            raise ValueError(f"unknown canary mode: {mode}")
        if not 0 <= weight <= 100:
            raise ValueError("weight must be 0..100")
        cfg = {"model": model, "stable": stable, "canary": canary,
               "weight": weight, "mode": mode, "paused": False,
               "paused_reason": ""}
        self._configs[model] = cfg
        self._stats.setdefault(model, {"stable": deque(maxlen=self.window_size),
                                       "canary": deque(maxlen=self.window_size),
                                       "shadow_copies": 0})
        return cfg

    def get_config(self, model: str) -> dict | None:
        return self._configs.get(model)

    def snapshot(self) -> dict:
        out = {}
        for model, cfg in self._configs.items():
            st = self._stats[model]
            canary_window = list(st["canary"])
            out[model] = {**cfg,
                          "canary_error_rate": round(
                              sum(1 for ok in canary_window if not ok)
                              / len(canary_window), 3) if canary_window else None,
                          "shadow_copies": st["shadow_copies"]}
        return out

    # ---- 数据面 -------------------------------------------------------------

    def bucket(self, model: str, client_key: str) -> str:
        """粘性分桶：hash(key) % 100 < weight → canary。同 key 永远同桶。"""
        cfg = self._configs[model]
        digest = hashlib.sha256(f"{model}:{client_key}".encode()).hexdigest()
        return "canary" if int(digest[:8], 16) % 100 < cfg["weight"] else "stable"

    def record(self, model: str, target: str, success: bool) -> dict | None:
        """记账并触发自动暂停；返回暂停事件（无则 None）。"""
        st = self._stats.get(model)
        cfg = self._configs.get(model)
        if st is None or cfg is None or cfg["paused"]:
            return None
        if target == "shadow":
            st["shadow_copies"] += 1
            return None
        st[target].append(success)
        if cfg["mode"] == "canary" and target == "canary" \
                and len(st["canary"]) >= self.window_size // 2:
            errors = sum(1 for ok in st["canary"] if not ok)
            if errors / len(st["canary"]) >= self.error_threshold:
                cfg["paused"] = True
                cfg["weight"] = 0
                cfg["paused_reason"] = (
                    f"canary error rate {errors}/{len(st['canary'])} >= "
                    f"{self.error_threshold} — traffic rolled back to stable")
                cfg["paused_at"] = time.time()
                return dict(cfg)
        return None

    async def shadow_copy(self, provider, payload: dict, upstream_model: str) -> None:
        """影子副本：fire-and-forget，应答与异常都只计数。"""
        try:
            shadow_payload = {**payload, "stream": False}
            resp = await provider.chat(shadow_payload, upstream_model)
            self.record_from_payload(payload, resp_ok=True)
        except Exception:  # noqa: BLE001  影子失败不影响主链路
            self.record_from_payload(payload, resp_ok=False)

    def record_from_payload(self, payload: dict, resp_ok: bool) -> None:
        model = payload.get("model", "")
        if model in self._configs:
            self.record(model, "shadow", resp_ok)
