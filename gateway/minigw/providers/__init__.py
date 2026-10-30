"""Provider 注册与路由：模型别名 → adapter 实例。

路由规则（项目 3 会升级成 YAML 注册表）：
- 请求 model 精确命中某 provider 的别名 → 该 provider，model 翻译成上游名；
- 未命中 → 打默认 provider（ollama），model 原样透传——未知模型的上游 404
  恰好用来演示错误归一化（验收 ③）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .base import Provider
from .llamacpp_native import LlamaCppProvider
from .ollama_native import OllamaProvider
from .openai_compat import OpenAICompatProvider

__all__ = ["ProviderConfig", "build_providers", "pick_provider",
           "OllamaProvider", "LlamaCppProvider", "OpenAICompatProvider"]

_KINDS = {"ollama": OllamaProvider, "llamacpp": LlamaCppProvider,
          "openai": OpenAICompatProvider}


@dataclass
class ProviderConfig:
    kind: str                      # ollama | llamacpp | openai
    base_url: str
    models: dict[str, str]         # 别名 → 上游模型名（llama.cpp 忽略、mlx 要完整路径）
    default: bool = False          # 未命中别名时的兜底


@dataclass
class Route:
    provider: Provider
    upstream_model: str


def build_providers(configs: list[ProviderConfig]) -> dict[str, Provider]:
    providers: dict[str, Provider] = {}
    for cfg in configs:
        cls = _KINDS.get(cfg.kind)
        if cls is None:
            raise ValueError(f"unknown provider kind: {cfg.kind}")
        for alias in cfg.models:
            providers[alias] = cls(cfg.base_url)
    return providers


def pick_provider(providers: dict[str, Provider],
                  configs: list[ProviderConfig],
                  model: str | None) -> Route:
    for cfg in configs:
        if model in cfg.models:
            return Route(providers[model], cfg.models[model])
    for cfg in configs:
        if cfg.default:
            return Route(providers[next(iter(cfg.models))], model or "")
    raise KeyError("no default provider configured")
