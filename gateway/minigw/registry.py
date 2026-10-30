"""模型注册表（gateway 实验 03）：model_list YAML → 可校验、可路由、可聚合。

LiteLLM 的 model_list 同款思路：客户端只见虚拟模型名（model_name），一个名字
背后挂若干部署（deployment——同一个虚拟模型在某上游的一个具体实例）；项目 06
的负载均衡策略就作用在「同一虚拟模型的多个部署」之间。

设计决定：
- 原始别名（qwen3:4b 等）也以单部署虚拟模型的形式登记——实验 01/02 的
  直连用法与既有验收不受影响；
- 未知模型在网关侧直接拒绝：404 + model_not_found（与 OpenAI 语义一致，
  也与实验 02 经上游 404 归一化的结果保持同一形状）；
- 部署选择钩子 select_deployment 现在随机占位，项目 06 换成 LB 策略。
"""
from __future__ import annotations

import random
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class DeploymentConfig(BaseModel):
    alias: str                      # 部署标识（日志/后续金丝雀按它说事）
    provider: Literal["ollama", "llamacpp", "openai"]
    base_url: str
    upstream_model: str             # 上游真实模型名（mlx 要求完整路径）
    weight: int = 1                 # weighted 策略的权重（实验 06）


class ModelEntry(BaseModel):
    model_name: str                 # 对客户端暴露的虚拟模型名
    deployments: list[DeploymentConfig] = Field(min_length=1)

    @field_validator("deployments")
    @classmethod
    def _unique_alias(cls, v: list[DeploymentConfig]) -> list[DeploymentConfig]:
        aliases = [d.alias for d in v]
        if len(aliases) != len(set(aliases)):
            raise ValueError(f"duplicate deployment alias within model: {aliases}")
        return v


class RegistryConfig(BaseModel):
    model_list: list[ModelEntry] = Field(min_length=1)
    load_balance: Literal["round_robin", "weighted", "ewma_latency",
                          "least_inflight"] = "round_robin"

    @field_validator("model_list")
    @classmethod
    def _unique_model_name(cls, v: list[ModelEntry]) -> list[ModelEntry]:
        names = [e.model_name for e in v]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate model_name: {names}")
        return v


class Registry:
    """加载校验后的注册表：名字 → 部署组，外加全局别名 → 部署索引。"""

    def __init__(self, config: RegistryConfig):
        self.config = config
        self.by_name: dict[str, ModelEntry] = {e.model_name: e for e in config.model_list}
        # 同一别名可在多个虚拟模型下复用（LiteLLM 同款允许），但配置必须逐字段一致
        by_alias: dict[str, DeploymentConfig] = {}
        for dep in self._all_deployments:
            seen = by_alias.setdefault(dep.alias, dep)
            if (seen.provider, seen.base_url, seen.upstream_model) != (
                    dep.provider, dep.base_url, dep.upstream_model):
                raise ValueError(
                    f"deployment alias '{dep.alias}' reused with inconsistent config")

    @classmethod
    def load(cls, path: str) -> "Registry":
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        try:
            return cls(RegistryConfig.model_validate(raw))
        except Exception as exc:  # noqa: BLE001  统一成带文件名的配置错误
            raise ValueError(f"registry config invalid ({path}): {exc}") from exc

    @property
    def _all_deployments(self) -> list[DeploymentConfig]:
        return [d for e in self.config.model_list for d in e.deployments]

    def model_names(self) -> list[str]:
        return [e.model_name for e in self.config.model_list]

    def entry(self, model_name: str) -> ModelEntry | None:
        return self.by_name.get(model_name)

    def deployments_of(self, model_name: str) -> list[DeploymentConfig]:
        entry = self.by_name.get(model_name)
        return list(entry.deployments) if entry else []

    @staticmethod
    def select_deployment(entry: ModelEntry) -> DeploymentConfig:
        """部署选择钩子：随机占位，项目 06 在这里换 LB 策略。"""
        return random.choice(entry.deployments)

    def openai_models(self) -> dict:
        """GET /v1/models 的聚合形状：只暴露虚拟模型名，不泄露部署与内部路径。"""
        return {"object": "list",
                "data": [{"id": name, "object": "model",
                          "created": 0, "owned_by": "minigw"}
                         for name in self.model_names()]}
