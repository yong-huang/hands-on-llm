"""负载均衡策略（gateway 实验 06）：策略插件化 + 反馈闭环。

四个策略，同一接口：
- round_robin：原子计数轮询——分布均匀的基线；
- weighted：平滑加权轮询（nginx 同款算法）——按 weight 精确配比；
- ewma_latency：延迟指数滑动平均，挑最快的——需要 report() 反馈闭环；
- least_inflight：在途计数最少优先——自反馈，天然压平并发分布。

状态键 = (model_name, alias)：同一部署服务多个虚拟模型时互不污染。
单事件循环内 pick/report 是同步段，无 await 间隙，不需要锁。
"""
from __future__ import annotations

import itertools
from typing import Any

STRATEGIES = ("round_robin", "weighted", "ewma_latency", "least_inflight")

_EWMA_ALPHA = 0.3


class LoadBalancer:
    def __init__(self) -> None:
        self._rr = itertools.count()
        self._ewma: dict[tuple[str, str], float] = {}
        self._inflight: dict[tuple[str, str], int] = {}
        # 平滑加权轮询的每模型游标状态：{model: {"current": {alias: w}, "index": 0}}
        self._swrr: dict[str, dict[str, Any]] = {}

    # ---- 选择 ---------------------------------------------------------------

    def pick(self, strategy: str, model: str,
             deployments: list) -> Any:
        """deployments 是 registry 的 DeploymentConfig 列表（含 alias/weight）。"""
        if strategy == "round_robin":
            return deployments[next(self._rr) % len(deployments)]
        if strategy == "weighted":
            return self._smooth_weighted(model, deployments)
        if strategy == "ewma_latency":
            return self._pick_ewma(model, deployments)
        if strategy == "least_inflight":
            return self._pick_inflight(model, deployments)
        raise ValueError(f"unknown strategy: {strategy}")

    def _smooth_weighted(self, model: str, deployments: list):
        """nginx smooth WRR：总权重 g 的每个完整周期内，各部署被选 gcd 调整后的
        精确比例——300 请求 weight 6/3/1 → 180/90/30 零偏差。"""
        state = self._swrr.setdefault(
            model, {"current": {d.alias: 0 for d in deployments}, "index": 0})
        current = state["current"]
        total = sum(d.weight for d in deployments)
        for d in deployments:
            current[d.alias] += d.weight
        best = max(deployments, key=lambda d: current[d.alias])
        current[best.alias] -= total
        return best

    def _pick_ewma(self, model: str, deployments: list):
        untried = [d for d in deployments if (model, d.alias) not in self._ewma]
        if untried:
            return untried[0]  # 没样本先探一个
        return min(deployments, key=lambda d: self._ewma[(model, d.alias)])

    def _pick_inflight(self, model: str, deployments: list):
        keyed = {(model, d.alias): d for d in deployments}
        best_key = min(keyed, key=lambda k: self._inflight.get(k, 0))
        self._inflight[best_key] = self._inflight.get(best_key, 0) + 1
        return keyed[best_key]

    # ---- 反馈 ---------------------------------------------------------------

    def report(self, strategy: str, model: str, alias: str,
               latency_ms: float) -> None:
        key = (model, alias)
        if strategy == "ewma_latency":
            prev = self._ewma.get(key)
            self._ewma[key] = latency_ms if prev is None else \
                _EWMA_ALPHA * latency_ms + (1 - _EWMA_ALPHA) * prev
        if strategy == "least_inflight":
            self._inflight[key] = max(0, self._inflight.get(key, 1) - 1)

    def snapshot(self, model: str) -> dict:
        """只读视图（调试/验收取证用）。"""
        return {"ewma": {k[1]: round(v, 1) for k, v in self._ewma.items()
                         if k[0] == model},
                "inflight": {k[1]: v for k, v in self._inflight.items()
                             if k[0] == model}}
