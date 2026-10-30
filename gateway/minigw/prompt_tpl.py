"""提示词模板与装饰（gateway 实验 18）：网关侧系统提示注入 + 变量渲染。

- templates.yaml：每个模板含 system 注入文本与变量声明；网关在转发前把
  system 消息插入 messages 头部（已存在 system 时按 replace/append 策略）；
- x-prompt-template 头选择版本（缺省 latest）；`{{var}}` 渲染缺变量 → 400；
- 版本生命周期：模板可禁用（disabled: true），引用被禁用模板 → 400；
- 对照：APISIX ai-prompt-template / Kong ai-prompt-template 的能力子集
  （变量渲染 + 版本选择），差异在装饰位（它们在插件链，本篇在准入闸门后）。
"""
from __future__ import annotations

import re
import threading

import yaml

VAR_PATTERN = re.compile(r"\{\{(\w+)\}\}")


class TemplateError(Exception):
    pass


class TemplateRegistry:
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        self._templates: dict[str, dict] = {}
        self._lock = threading.Lock()
        for name, tpl in (raw.get("templates") or {}).items():
            self._validate(name, tpl)
            self._templates[name] = tpl
        self._latest = raw.get("latest", {})

    @staticmethod
    def _validate(name: str, tpl: dict) -> None:
        if "system" not in tpl:
            raise TemplateError(f"template {name}: missing system")
        declared = set(tpl.get("variables", []))
        used = set(VAR_PATTERN.findall(tpl["system"]))
        if used - declared:
            raise TemplateError(f"template {name}: undeclared variables {used - declared}")

    def resolve(self, name: str | None) -> tuple[str, dict]:
        """返回 (渲染后的 system 文本, 模板元数据)。name=None 用 latest。"""
        name = name or self._latest.get("default")
        with self._lock:
            tpl = self._templates.get(name)
        if tpl is None:
            raise TemplateError(f"template_not_found:{name}")
        if tpl.get("disabled"):
            raise TemplateError(f"template_disabled:{name}")
        return tpl["system"], tpl

    def render(self, system: str, variables: dict[str, str] | None,
               declared: set[str] | None = None) -> str:
        """{{var}} 渲染；缺变量（声明过但调用方没给）→ TemplateError。"""
        def sub(m: re.Match) -> str:
            var = m.group(1)
            if variables and var in variables:
                return variables[var]
            raise TemplateError(f"missing_variable:{var}")
        return VAR_PATTERN.sub(sub, system)


class PromptDecorator:
    """装饰器：注入 system 消息到 messages 头部。"""

    def __init__(self, registry: TemplateRegistry, strategy: str = "replace"):
        self.registry = registry
        self.strategy = strategy  # replace | append

    def decorate(self, payload: dict, template_name: str | None,
                 variables: dict[str, str] | None) -> tuple[dict, str]:
        name = template_name
        system, tpl = self.registry.resolve(template_name)
        # 调用方 URL 传的变量经 header x-template-vars: k=v,k=v 传入
        system = self.registry.render(system, variables,
                                      set(tpl.get("variables", [])))
        messages = list(payload.get("messages", []))
        if messages and messages[0].get("role") == "system" \
                and self.strategy == "append":
            messages[0] = {**messages[0],
                           "content": f"{system}\n{messages[0]['content']}"}
        else:
            messages.insert(0, {"role": "system", "content": system})
        return {**payload, "messages": messages}, name or ""
