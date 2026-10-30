"""成本计价与预算（gateway 实验 13）：per-token 计价、日预算硬停、可注入时钟。

- 计价：prices.yaml 每模型输入/输出分开单价（$/1M tokens 的标准口径）；未知
  模型按 0 计价并打 WARN（账本照记，成本视为免费——「未知免费」比「未知报错」
  对网关可用性更友好，但要可见）。
- 预算：per key 的日预算（budget 字段），当日消费 ≥ 预算 → 429 budget_exceeded
  （上游零调用）；日切由注入的 Clock 判定——测试跨天不靠改系统时间。
- Clock 抽象：真实时间 vs 假时钟（固定起点 + 手动推进），预算的「日窗口」
  判定全部经过它。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import yaml


class RealClock:
    def now(self) -> float:
        return time.time()

    def today(self) -> str:
        return time.strftime("%Y-%m-%d")


class FakeClock:
    """测试时钟：从固定起点开始，advance() 手动推进。"""

    def __init__(self, start: float | None = None):
        self._now = start if start is not None else time.time()

    def now(self) -> float:
        return self._now

    def today(self) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(self._now))

    def advance(self, seconds: float) -> None:
        self._now += seconds


@dataclass
class Price:
    input_per_m: float    # $/1M input tokens
    output_per_m: float   # $/1M output tokens


class PricingEngine:
    """价目表 + 计价；未知模型 0 价 + WARN 标记（可见的免费）。"""

    def __init__(self, prices_yaml: str):
        with open(prices_yaml, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        self._prices: dict[str, Price] = {
            name: Price(p["input_per_m"], p["output_per_m"])
            for name, p in raw.get("prices", {}).items()
        }
        self.unknown_models: set[str] = set()

    def cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> tuple[float, bool]:
        """返回 (美元成本, 是否已知价目)。未知模型 0 成本 + 记入 unknown 集合。"""
        price = self._prices.get(model)
        if price is None:
            self.unknown_models.add(model)
            return 0.0, False
        cost = (prompt_tokens * price.input_per_m
                + completion_tokens * price.output_per_m) / 1_000_000
        return cost, True


class BudgetLedger:
    """per key 日消费账（内存即可——实验 24 迁共享存储时换后端）。

    实际 token 来源是实验 12 的账本；本类只做「按日累计 + 预算判定」。
    """

    def __init__(self, clock: RealClock | FakeClock):
        self._clock = clock
        self._spend: dict[tuple[str, str], float] = {}  # (key_hash, day) → $

    def day_of(self, key_hash: str) -> str:
        return self._clock.today()

    def add(self, key_hash: str, cost: float) -> float:
        day = self._clock.today()
        k = (key_hash, day)
        self._spend[k] = self._spend.get(k, 0.0) + cost
        return self._spend[k]

    def spent_today(self, key_hash: str) -> float:
        return self._spend.get((key_hash, self._clock.today()), 0.0)

    def remaining(self, key_hash: str, budget: float | None) -> float | None:
        if budget is None:
            return None
        return max(0.0, budget - self.spent_today(key_hash))
