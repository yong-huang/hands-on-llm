"""minigw 网关（实验 01 骨架 → 02 多供应商 → 03 模型注册表）。

两种启动形态：
- --registry models.yaml：注册表模式——/v1/models 聚合虚拟模型、未知模型在
  网关侧 404 model_not_found、路由决策（部署别名）写入结构化日志；
- 传统 --ollama-url/--llamacpp-url/--mlx-url：实验 01/02 的直连形态，未知模型
  透传给默认供应商（ollama）由上游 404 归一。

用法::

    python -m minigw.proxy --port 8000 --registry configs/models.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .auth import KeyStore
from .canary import CanaryManager
from .breaker import CircuitBreaker
from .cache_exact import ExactCache, normalize_key, synth_stream_from_response
from .cache_semantic import SemanticCache
from .transform import ThinkStripper, validate_json
from .guard_injection import InjectionGuard
from .hotreload import AdminTokenStore, HotReloader, key_crud
from .prompt_tpl import PromptDecorator, TemplateError, TemplateRegistry
from .guard_pii import PIISanitizer
from .health import HealthMonitor
from .admission import AdmissionError, AdmissionGate
from .billing import BudgetLedger, PricingEngine, RealClock
from .lb import LoadBalancer, STRATEGIES
from .ledger import TokenCounter, TokenLedger, usage_of
from .obs_logging import UsageLogger
from .redis_state import RedisCache, RedisRateLimiter
from .ratelimit import RateLimiter, estimate_tokens
from .providers import ProviderConfig, build_providers, pick_provider
from .providers.base import GatewayError
from .resilience import RetryPolicy, commit_stream, with_resilience

CHAT_PATH = "/v1/chat/completions"


def _registry_configs(registry) -> list[ProviderConfig]:
    """注册表 → Provider 配置；同一别名只建一份（跨虚拟模型复用是合法的）。"""
    seen: dict[str, ProviderConfig] = {}
    for entry in registry.config.model_list:
        for dep in entry.deployments:
            seen.setdefault(dep.alias, ProviderConfig(
                kind=dep.provider, base_url=dep.base_url,
                models={dep.alias: dep.upstream_model}))
    return list(seen.values())


def _glog(**fields) -> None:
    """结构化日志行（实验 20 扩展成 12 字段完整版）。"""
    fields.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(json.dumps(fields, ensure_ascii=False), flush=True)


class _Router:
    """统一路由出口：legacy 与 registry 两种形态在这一个类里收敛。"""

    def __init__(self, configs: list[ProviderConfig], registry=None,
                 default_strategy: str = "round_robin"):
        self.configs = configs
        self.registry = registry
        self.providers = build_providers(configs)
        self._request_counts: dict[str, int] = {}
        self.lb = LoadBalancer()
        self.default_strategy = default_strategy
        if registry:
            self.default_strategy = registry.config.load_balance

    def model_names(self) -> list[str]:
        if self.registry:
            return self.registry.model_names()
        names: list[str] = []
        for cfg in self.configs:
            names.extend(cfg.models)
        return names

    def count_request(self, model: str | None) -> None:
        key = model or "none"
        self._request_counts[key] = self._request_counts.get(key, 0) + 1

    def route(self, model: str | None, strategy: str | None = None):
        """返回 (provider, upstream_model, deployment_alias, strategy)。"""
        if self.registry:
            entry = self.registry.entry(model or "")
            if entry is None:
                raise GatewayError(404, "invalid_request_error", "model_not_found",
                                   f"model '{model}' not found in registry")
            strat = strategy or self.default_strategy
            dep = self.lb.pick(strat, model or "", entry.deployments)
            return self.providers[dep.alias], dep.upstream_model, dep.alias, strat
        route = pick_provider(self.providers, self.configs, model)
        return route.provider, route.upstream_model, model or "", self.default_strategy

    def report(self, model: str | None, alias: str, strategy: str,
               latency_ms: float) -> None:
        self.lb.report(strategy, model or "", alias, latency_ms)

    def route_ordered(self, model: str | None, strategy: str | None = None,
                      health: HealthMonitor | None = None):
        """韧性视角的路由：主选部署在前、回退部署在后的有序列表；
        健康探活开启时先按存活过滤候选集（进程已死的部署不参与选择）。"""
        from types import SimpleNamespace
        if self.registry:
            entry = self.registry.entry(model or "")
            if entry is None:
                raise GatewayError(404, "invalid_request_error", "model_not_found",
                                   f"model '{model}' not found in registry")
            candidates = [d for d in entry.deployments
                          if health is None or health.is_healthy(d.alias)]
            if not candidates:
                raise GatewayError(503, "upstream_error", "no_healthy_upstream",
                                   f"no healthy deployment for '{model}'")
            strat = strategy or self.default_strategy
            primary = self.lb.pick(strat, model or "", candidates)
            ordered = [primary] + [d for d in candidates
                                   if d.alias != primary.alias]
            # DeploymentConfig.provider 是种类字符串；实例按 alias 从 providers 取
            return [SimpleNamespace(alias=d.alias,
                                    provider=self.providers[d.alias],
                                    upstream_model=d.upstream_model)
                    for d in ordered], strat
        route = pick_provider(self.providers, self.configs, model)
        dep = SimpleNamespace(alias=model or "", provider=route.provider,
                              upstream_model=route.upstream_model)
        return [dep], self.default_strategy


def create_app(configs: list[ProviderConfig], registry=None,
               keys_db: str | None = None,
               default_strategy: str = "round_robin",
               policy: RetryPolicy | None = None,
               breaker: CircuitBreaker | None = None,
               health_mon: HealthMonitor | None = None,
               limiter_enabled: bool = False,
               gate: AdmissionGate | None = None,
               canary: CanaryManager | None = None,
               pii: PIISanitizer | None = None,
               injection: InjectionGuard | None = None,
               decorator: PromptDecorator | None = None,
               transform_enabled: bool = False,
               admin_store: AdminTokenStore | None = None,
               reloader: HotReloader | None = None,
               ledger: TokenLedger | None = None,
               counter: TokenCounter | None = None,
               max_ctx: int = 32768,
               pricing: PricingEngine | None = None,
               budgets: BudgetLedger | None = None,
               cache: ExactCache | None = None,
               sem_cache: SemanticCache | None = None,
               usage_log: UsageLogger | None = None,
               redis_limiter: RedisRateLimiter | None = None,
               redis_cache: RedisCache | None = None) -> FastAPI:
    policy = policy or RetryPolicy(max_attempts=1)
    router = _Router(configs, registry, default_strategy)
    store = KeyStore(keys_db) if keys_db else None

    def _auth_error(code: str, status: int) -> JSONResponse:
        messages = {"missing": "missing api key",
                    "invalid": "invalid api key",
                    "key_disabled": "api key has been disabled",
                    "key_expired": "api key has expired"}
        return JSONResponse({"error": {"message": messages.get(code, code),
                                       "type": "invalid_request_error",
                                       "code": code}}, status_code=status)

    limiter = RateLimiter()

    def _authn(request: Request) -> tuple[str, str, object] | JSONResponse:
        """认证（你是谁）+ 返回 (rid, key_plain, verdict)；失败已是带信封的响应。"""
        key = request.headers.get("authorization", "")
        key = key[7:] if key.lower().startswith("bearer ") else ""
        result = store.verify(key, None)  # 先只验 key 本身
        if not result.ok and result.reason in ("missing", "invalid",
                                               "key_disabled", "key_expired"):
            return _auth_error(result.reason, 401)
        rid = request.headers.get("x-request-id") or f"gw-{secrets.token_hex(8)}"
        return rid, key, result

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if health_mon:
            health_mon.start()
        if reloader:
            import asyncio as _aio
            reloader.start_polling(_aio.get_event_loop())
        yield
        if health_mon:
            await health_mon.stop()
        if sem_cache:
            await sem_cache.aclose()
        if reloader:
            reloader.stop_polling()
        for p in set(router.providers.values()):
            await p.aclose()

    app = FastAPI(title="minigw", version="0.3.0", lifespan=lifespan)

    @app.get("/health")
    async def healthz() -> dict:
        return {"status": "ok", "routes": sorted(router.model_names())}

    @app.post("/internal/canary")
    async def canary_set(request: Request) -> dict:
        if canary is None:
            return JSONResponse({"error": {"message": "canary disabled",
                                           "code": "disabled"}}, status_code=404)
        body = await request.json()
        try:
            cfg = canary.set_config(body["model"], body["stable"], body["canary"],
                                    int(body.get("weight", 0)),
                                    body.get("mode", "canary"))
        except (KeyError, ValueError) as exc:
            return JSONResponse({"error": {"message": str(exc),
                                           "code": "invalid_request"}}, status_code=400)
        return cfg

    @app.get("/internal/canary")
    async def canary_get() -> dict:
        return canary.snapshot() if canary else {"enabled": False}

    @app.get("/internal/budget/{key_hash}")
    async def budget_snapshot(key_hash: str) -> dict:
        if budgets is None:
            return {"enabled": False}
        return {"spent_today": round(budgets.spent_today(key_hash), 6),
                "unknown_models": sorted(pricing.unknown_models)
                if pricing else []}

    @app.get("/internal/semcache")
    async def semcache_snapshot() -> dict:
        return sem_cache.snapshot() if sem_cache else {"enabled": False}

    @app.get("/internal/cache")
    async def cache_snapshot() -> dict:
        return cache.snapshot() if cache else {"enabled": False}

    _metrics_started = time.time()

    @app.get("/metrics")
    async def metrics() -> Response:
        lines = ["# TYPE minigw_requests_total counter",
                 f"minigw_requests_total {sum(router._request_counts.values())}"]
        for model, n in sorted(router._request_counts.items()):
            lines.append(f'minigw_requests_total{{model="{model}"}} {n}')
        lines += ["# TYPE minigw_request_duration summary",
                  f"minigw_request_duration_count {sum(router._request_counts.values())}",
                  f"minigw_uptime_seconds {time.time() - _metrics_started:.0f}"]
        return Response("\n".join(lines) + "\n", media_type="text/plain")

    # ---- Admin API（独立 token 鉴权）---------------------------------------
    admin_key_header = "x-admin-token"

    def _admin_ok(request: Request) -> bool:
        if admin_store is None:
            return False
        return admin_store.verify(request.headers.get(admin_key_header, ""))

    @app.post("/admin/keys")
    async def admin_create_key(request: Request):
        if not _admin_ok(request):
            return JSONResponse({"error": {"message": "unauthorized",
                "code": "unauthorized"}}, status_code=401)
        body = await request.json()
        result = key_crud(store, "create", **body)
        return result

    @app.get("/admin/keys")
    async def admin_list_keys(request: Request):
        if not _admin_ok(request):
            return JSONResponse({"error": {"message": "unauthorized",
                "code": "unauthorized"}}, status_code=401)
        return key_crud(store, "list")

    @app.post("/admin/keys/disable")
    async def admin_disable_key(request: Request):
        if not _admin_ok(request):
            return JSONResponse({"error": {"message": "unauthorized",
                "code": "unauthorized"}}, status_code=401)
        body = await request.json()
        return key_crud(store, "disable", **body)

    @app.post("/admin/reload")
    async def admin_reload(request: Request):
        if not _admin_ok(request):
            return JSONResponse({"error": {"message": "unauthorized",
                "code": "unauthorized"}}, status_code=401)
        if reloader is None:
            return JSONResponse({"error": {"message": "reloader not configured",
                "code": "disabled"}}, status_code=404)
        errors = reloader.check_and_reload()
        if errors:
            return JSONResponse({"error": {"message": str(errors),
                "code": "reload_failed"}}, status_code=400,
                headers={"x-reload": "failed"})
        # 热更新核心：用新配置重建 Registry AND Providers，原子替换到 router
        if "models" in reloader.current:
            from .registry import Registry as _R
            from .providers import ProviderConfig as _PC, build_providers as _bp
            from .providers.openai_compat import OpenAICompatProvider as _OCP
            new_reg = _R.load(reloader.paths["models"])
            router.registry = new_reg
            router.by_name = new_reg.by_name
            # 为新 deployment 补建 Provider 实例（跳过已有的）
            for entry in new_reg.config.model_list:
                for dep in entry.deployments:
                    if dep.alias not in router.providers:
                        kind = dep.provider
                        if kind == "openai":
                            router.providers[dep.alias] = _OCP(dep.base_url)
                        elif kind == "ollama":
                            from .providers.ollama_native import OllamaProvider
                            router.providers[dep.alias] = OllamaProvider(dep.base_url)
                        elif kind == "llamacpp":
                            from .providers.llamacpp_native import LlamaCppProvider
                            router.providers[dep.alias] = LlamaCppProvider(dep.base_url)
        return {"ok": True, "reload_count": reloader.reload_count}

    @app.get("/admin/reload/status")
    async def admin_reload_status(request: Request):
        if not _admin_ok(request):
            return JSONResponse({"error": {"message": "unauthorized",
                "code": "unauthorized"}}, status_code=401)
        return {"reload_count": reloader.reload_count if reloader else 0,
                "last_errors": reloader.last_error if reloader else {}}

    @app.get("/internal/ledger")
    async def ledger_stats() -> dict:
        return ledger.totals() if ledger else {"enabled": False}

    @app.get("/internal/injection")
    async def injection_snapshot() -> dict:
        return injection.stats if injection else {"enabled": False}

    @app.get("/internal/breaker")
    async def breaker_snapshot() -> dict:
        return breaker.snapshot() if breaker else {"enabled": False}

    @app.get("/internal/health")
    async def health_snapshot() -> dict:
        return health_mon.snapshot() if health_mon else {"enabled": False}

    @app.get("/v1/models")
    async def list_models() -> dict:
        if router.registry:
            return router.registry.openai_models()
        return {"object": "list",
                "data": [{"id": n, "object": "model", "created": 0,
                          "owned_by": "minigw"} for n in router.model_names()]}

    @app.post(CHAT_PATH)
    async def chat_completions(request: Request):
        if store is None:
            rid = request.headers.get("x-request-id") or f"gw-{secrets.token_hex(8)}"
            return await _handle(request, rid, None, None)
        authed = _authn(request)
        if isinstance(authed, JSONResponse):
            return authed
        rid, key_plain, verdict = authed
        return await _handle(request, rid, key_plain, verdict)

    async def _handle(request: Request, rid: str, key_plain: str | None,
                      verdict=None):
        out_headers = {"x-request-id": rid}
        canary_cfg = None  # 提前初始化：早期守卫的 400 也要走统一 except 出口
        body = await request.body()
        t0 = time.perf_counter()
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError as exc:
            return JSONResponse({"error": {"message": f"invalid json: {exc}",
                                           "type": "invalid_request_error",
                                           "code": "invalid_request"}},
                                status_code=400, headers=out_headers)
        try:
            if store is not None and key_plain is not None and verdict is not None:
                if redis_limiter is not None and verdict is not None:
                    est = estimate_tokens(payload.get("messages", []))
                    ok_rl, wait, which = redis_limiter.check(
                        verdict.key_hash, verdict.rpm or 10)
                    if not ok_rl:
                        raise GatewayError(
                            429, "rate_limit_error", "rate_limit_exceeded",
                            f"redis {which.upper()} quota exceeded")
                elif limiter_enabled:
                    est = estimate_tokens(payload.get("messages", []))
                    ok_rl, wait, which = limiter.check(
                        verdict.key_hash, est, verdict.rpm, verdict.tpm)
                    if not ok_rl:
                        err = GatewayError(
                            429, "rate_limit_error", "rate_limit_exceeded",
                            f"{which.upper()} quota exceeded "
                            f"(~{math.ceil(wait)}s to recover)")
                        err.retry_after = math.ceil(wait)
                        raise err
                if budgets is not None and verdict is not None \
                        and verdict.budget is not None \
                        and budgets.spent_today(verdict.key_hash) >= verdict.budget:
                    out_headers["x-budget-remaining"] = "0.000000"
                    raise GatewayError(429, "rate_limit_error",
                                       "budget_exceeded",
                                       "daily budget exhausted for this key")
                verdict_full = store.verify(key_plain, payload.get("model"))
                if not verdict_full.ok and verdict_full.reason == "model_forbidden":
                    raise GatewayError(403, "invalid_request_error",
                                       "model_forbidden",
                                       f"key not allowed for model "
                                       f"'{payload.get('model')}'")
            strategy = request.headers.get("x-lb-strategy")
            if strategy and strategy not in STRATEGIES:
                raise GatewayError(400, "invalid_request_error", "invalid_request",
                                   f"unknown x-lb-strategy: {strategy}")
            # 提示词模板装饰：system 注入（在注入检测之前——装饰后的完整
            # prompt 才是检测对象，防「模板合法 + 尾部注入」的组合绕过）
            tpl_name = request.headers.get("x-prompt-template")
            tpl_vars = None
            if (tpl_vars_raw := request.headers.get("x-template-vars")):
                tpl_vars = dict(kv.split("=", 1) for kv in tpl_vars_raw.split(","))
            if decorator is not None:
                try:
                    payload, used = decorator.decorate(payload, tpl_name, tpl_vars)
                except TemplateError as exc:
                    msg = str(exc)
                    code = msg.split(":")[0]
                    raise GatewayError(400, "invalid_request_error", code, msg)
                out_headers["x-prompt-template"] = tpl_name or used
            # 注入检测：规则引擎快筛（命中 → 400）
            if injection is not None:
                joined = " ".join(str(m.get("content", ""))
                                  for m in payload.get("messages", [])
                                  if isinstance(m.get("content"), str))
                malicious, reason = injection.check(joined)
                if malicious:
                    raise GatewayError(400, "invalid_request_error",
                                       "injection_detected",
                                       f"prompt injection detected: {reason}")
            # PII 脱敏：请求侧替换（同值同号），映射留在本次请求上下文
            pii_mapping: dict[str, str] = {}
            if pii is not None:
                for m in payload.get("messages", []):
                    if isinstance(m.get("content"), str):
                        clean, mp = pii.sanitize(m["content"])
                        if mp:
                            m["content"] = clean
                            pii_mapping.update(mp)
            key_name = verdict.name if (store is not None and verdict is not None) \
                else "anonymous"
            est_prompt = counter.estimate_messages(
                payload.get("messages", [])) if counter else 0
            if counter and est_prompt > max_ctx:
                raise GatewayError(400, "invalid_request_error",
                                   "context_length_exceeded",
                                   f"prompt ~{est_prompt} tokens exceeds "
                                   f"max_ctx {max_ctx}")
            if counter and payload.get("max_tokens"):
                remaining = max_ctx - est_prompt
                if payload["max_tokens"] > remaining:
                    payload = {**payload, "max_tokens": remaining}  # 钳制
            trace_id = request.headers.get("x-trace-id")
            if trace_id:
                out_headers["x-trace-id"] = trace_id
            deployments, strategy = router.route_ordered(
                payload.get("model"), strategy, health_mon)
            canary_cfg = canary.get_config(payload.get("model")) if canary else None
            if canary_cfg and not canary_cfg["paused"] \
                    and canary_cfg["mode"] in ("canary", "shadow"):
                aliases = {d.alias for d in deployments}
                if canary_cfg["stable"] in aliases \
                        and canary_cfg["canary"] in aliases:
                    client_key = key_plain or rid
                    target = canary.bucket(payload.get("model"), client_key)
                    if canary_cfg["mode"] == "shadow":
                        target = "stable"
                        canary_dep = next(d for d in deployments
                                          if d.alias == canary_cfg["canary"])
                        asyncio.create_task(canary.shadow_copy(
                            canary_dep.provider, payload,
                            canary_dep.upstream_model))
                    chosen = canary_cfg[target]
                    deployments = [next(d for d in deployments
                                        if d.alias == chosen)] \
                        + [d for d in deployments if d.alias != chosen]
                    out_headers["x-canary-target"] = target
            priority = request.headers.get("x-priority", "normal")
            admitted = False  # 只有真正拿到并发票的请求才在 finally 销账
            if gate:
                queued = await gate.acquire(deployments[0].alias, priority)
                admitted = True
                _glog(request_id=rid, queued_s=round(queued, 2),
                      priority=priority, deployment=deployments[0].alias)

            def finish(alias: str, fallback_from: str | None, total_ms: float):
                router.report(payload.get("model"), alias, strategy, total_ms)
                if fallback_from:
                    out_headers["x-fallback-from"] = fallback_from

            primary_fail = {"failed": False}  # canary 主选部署的失败信号（回退会
            # 掩盖客户端可见结果，但自动暂停必须盯 canary 自身的错误率）

            def record_canary(ok: bool):
                if canary_cfg and not canary_cfg["paused"]:
                    canary.record(payload.get("model"),
                                  out_headers.get("x-canary-target", "stable"),
                                  ok and not primary_fail["failed"])

            async def gated(dep):
                """熔断闸门包裹的单次尝试：open 拒绝、结果记账（4xx 不算失败）。"""
                if breaker is None:
                    return dep
                if not await breaker.allows(dep.alias):
                    raise GatewayError(503, "upstream_error", "circuit_open",
                                       f"breaker open for {dep.alias}")
                return dep

            async def record(alias: str, err: GatewayError | None) -> None:
                if breaker is None:
                    return
                failure = err is not None and (
                    (getattr(err, "upstream_status", None) or 500) >= 500
                    or err.code in ("upstream_connect_error", "upstream_truncated"))
                await breaker.record(alias, not failure)

            cache_key = normalize_key(payload) if cache else None
            if cache:
                # 可缓存请求待定（hit 在查库后覆盖）；temp>0 等不可缓存请求按 miss 计
                out_headers["x-cache"] = "miss"
            # 剥离器在 stream/non-stream 两条路径共用——必须在 fork 前定义
            stripper = ThinkStripper(
                strip=transform_enabled
                and request.headers.get("x-keep-think") != "1")
            if not payload.get("stream"):
                sem_resp = None
                if redis_cache is not None and cache_key:
                    cached = redis_cache.get(cache_key)
                    if cached is not None:
                        out_headers["x-cache"] = "hit"
                        return JSONResponse(cached, headers=out_headers)
                if cache and cache_key:
                    cached = await cache.get(cache_key)
                    if cached is not None:
                        out_headers["x-cache"] = "hit"
                        return JSONResponse(cached, headers=out_headers)
                if sem_cache is not None and cache is not None:
                    query = " ".join(str(m.get("content", ""))
                                     for m in payload.get("messages", []))
                    sem_key, score = await sem_cache.lookup(query)
                    if sem_key and (sem_resp := sem_cache.get_response(sem_key)):
                        out_headers["x-cache"] = "semantic-hit"
                        out_headers["x-semantic-score"] = f"{score:.3f}"
                        return JSONResponse(sem_resp, headers=out_headers)
                async def attempt(dep):
                    await gated(dep)
                    try:
                        result = await dep.provider.chat(payload, dep.upstream_model)
                    except GatewayError as err:
                        if canary_cfg and dep.alias == canary_cfg["canary"]:
                            primary_fail["failed"] = True
                        await record(dep.alias, err)
                        raise
                    await record(dep.alias, None)
                    return result

                result, fallback_from, _n = await with_resilience(
                    deployments, attempt, policy)
                if pii is not None and pii_mapping:
                    for ch in result["choices"]:
                        content = ch["message"].get("content", "")
                        ch["message"]["content"] = pii.restore(content,
                                                               pii_mapping)
                finish(deployments[0].alias, fallback_from,
                       (time.perf_counter() - t0) * 1000)
                record_canary(True)
                if ledger:
                    ledger.record(rid, key_name, payload.get("model"),
                                  deployments[0].alias, est_prompt,
                                  usage_of(result), 200)
                if transform_enabled:
                    for ch in result["choices"]:
                        content = ch["message"].get("content", "")
                        ch["message"]["content"] = stripper.feed(content) \
                            + stripper.flush()
                    if (payload.get("response_format", {}).get("type")
                            == "json_object"
                            and not validate_json(
                                result["choices"][0]["message"]["content"])):
                        retry_result = await deployments[0].provider.chat(
                            payload, deployments[0].upstream_model)
                        retry_content = retry_result["choices"][0]["message"] \
                            .get("content", "")
                        if validate_json(retry_content):
                            result = retry_result
                if usage_log:
                    usage_log.log(request_id=rid, key_name=key_name,
                                  model=payload.get("model"),
                                  deployment=deployments[0].alias,
                                  strategy=strategy, stream=False,
                                  ttft_ms=None,
                                  total_ms=round((time.perf_counter() - t0) * 1000, 1),
                                  est_prompt_tokens=est_prompt,
                                  prompt_tokens=(usage_of(result) or {}).get("prompt_tokens"),
                                  completion_tokens=(usage_of(result) or {}).get("completion_tokens"),
                                  prompt_preview=str(payload.get("messages", [{}])[0].get("content", "")),
                                  sample=True)
                if pricing is not None and budgets is not None \
                        and verdict is not None:
                    u = usage_of(result) or {}
                    cost, _known = pricing.cost(payload.get("model", ""),
                                                u.get("prompt_tokens", 0),
                                                u.get("completion_tokens", 0))
                    spent = budgets.add(verdict.key_hash, cost)
                    remaining = budgets.remaining(verdict.key_hash,
                                                  verdict.budget)
                    out_headers["x-cost"] = f"{spent:.6f}"
                    if remaining is not None:
                        out_headers["x-budget-remaining"] = f"{remaining:.6f}"
                if redis_cache is not None and cache_key:
                    redis_cache.put(cache_key, result)
                if cache and cache_key:
                    await cache.put(cache_key, result)
                if sem_cache is not None and cache_key:
                    query = " ".join(str(m.get("content", ""))
                                     for m in payload.get("messages", []))
                    await sem_cache.store(query, cache_key, result)
                _glog(request_id=rid, path=CHAT_PATH,
                      provider=deployments[0].provider.name,
                      model=payload.get("model"), deployment=deployments[0].alias,
                      strategy=strategy, stream=False,
                      total_ms=round((time.perf_counter() - t0) * 1000, 1))
                return JSONResponse(result, headers=out_headers)

            if payload.get("stream") and cache and cache_key:
                cached = await cache.get(cache_key)
                if cached is not None:
                    out_headers["x-cache"] = "hit"

                    async def replay():
                        yield synth_stream_from_response(cached,
                                                         payload.get("model", ""))

                    return StreamingResponse(replay(),
                                             media_type="text/event-stream",
                                             headers=out_headers)
                out_headers["x-cache"] = "miss"

            # 流式：提交边界之前可重试/回退；提交之后断流 → error 收尾事件
            async def attempt_stream(dep):
                await gated(dep)
                try:
                    gen = await dep.provider.stream(payload, dep.upstream_model)
                    first, rest = await commit_stream(gen, policy)
                except GatewayError as err:
                    if canary_cfg and dep.alias == canary_cfg["canary"]:
                        primary_fail["failed"] = True
                    await record(dep.alias, err)
                    raise
                await record(dep.alias, None)  # 首块已提交即计成功
                return first, rest

            (first, rest), fallback_from, _n = await with_resilience(
                deployments, attempt_stream, policy)
            primary = deployments[0]

            async def relay():
                t_first: float | None = None
                stream_ok = True
                try:
                    first_text = first.decode(errors="replace")
                    out = stripper.feed(first_text)
                    if out:
                        yield out.encode()
                    async for piece in rest:
                        if t_first is None:
                            t_first = time.perf_counter()
                            _glog(request_id=rid, path=CHAT_PATH,
                                  provider=primary.provider.name,
                                  model=payload.get("model"),
                                  deployment=primary.alias, strategy=strategy,
                                  stream=True,
                                  ttft_ms=round((t_first - t0) * 1000, 1))
                        text = piece.decode(errors="replace")
                        if text.startswith("data: [DONE]"):
                            tail = stripper.flush()
                            if tail:
                                yield tail.encode()
                        out = stripper.feed(text)
                        if out:
                            yield out.encode()
                except (GatewayError, Exception) as exc:  # 提交后断流：明确收尾
                    stream_ok = False
                    detail = getattr(exc, "message", str(exc))
                    code = getattr(exc, "code", "upstream_truncated")
                    tail = {"error": {"message": f"stream interrupted: {detail}",
                                      "type": "upstream_error", "code": code}}
                    yield f"data: {json.dumps(tail)}\n\n".encode()
                    yield b"data: [DONE]\n\n"
                finally:
                    total_ms = (time.perf_counter() - t0) * 1000
                    finish(primary.alias, fallback_from, total_ms)
                    record_canary(stream_ok)
                    if cache and cache_key and stream_ok:
                        pass  # 流式响应在实验 25 统一 usage 后再入缓存（增量重组）
                    _glog(request_id=rid, path=CHAT_PATH,
                          provider=primary.provider.name,
                          model=payload.get("model"), deployment=primary.alias,
                          strategy=strategy, stream=True,
                          ttft_ms=round(((t_first or t0) - t0) * 1000, 1)
                          if t_first else None,
                          total_ms=round(total_ms, 1))

            return StreamingResponse(relay(), media_type="text/event-stream",
                                     headers=out_headers)
        except AdmissionError as exc:
            err = GatewayError(503, "upstream_error", "queue_full", str(exc))
            err.retry_after = exc.retry_after
            _glog(request_id=rid, path=CHAT_PATH, error="queue_full")
            out_headers["Retry-After"] = str(exc.retry_after)
            return JSONResponse(err.envelope(), status_code=503,
                                headers=out_headers)
        except GatewayError as exc:
            _glog(request_id=rid, path=CHAT_PATH, error=exc.code, status=exc.status)
            if canary_cfg and out_headers.get("x-canary-target") == "canary":
                record_canary(False)  # canary 目标最终失败（含回退后仍失败）
            retry_after = getattr(exc, "retry_after", None)
            if retry_after:
                out_headers["Retry-After"] = str(retry_after)
            return JSONResponse(exc.envelope(), status_code=exc.status,
                                headers=out_headers)
        finally:
            if gate is not None and locals().get("admitted"):
                try:
                    await gate.release(deployments[0].alias)
                except Exception:  # noqa: BLE001  销账失败不能拖垮响应
                    pass

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="minigw AI 网关")
    parser.add_argument("--registry", default=None,
                        help="models.yaml 路径（注册表模式，见 minigw/registry.py）")
    parser.add_argument("--keys-db", default=None,
                        help="keys.db 路径；不给则关闭鉴权（实验 01-03 形态）")
    parser.add_argument("--breaker", action="store_true",
                        help="启用三态熔断器（实验 08）")
    parser.add_argument("--ledger-db", default=None,
                        help="ledger.db 路径；不给则关闭用量账本（实验 12）")
    parser.add_argument("--tokenizer-dir", default=None,
                        help="本地 Qwen tokenizer 目录（预估器；缺省退化为启发式）")
    parser.add_argument("--max-ctx", type=int, default=32768,
                        help="上下文守卫阈值（token 数）")
    parser.add_argument("--cache-exact", action="store_true",
                        help="启用精确缓存（实验 14，temp=0 请求）")
    parser.add_argument("--cache-ttl", type=float, default=300.0)
    parser.add_argument("--semantic-cache", action="store_true",
                        help="启用语义缓存（实验 15，需 --cache-exact 与 ollama bge-m3）")
    parser.add_argument("--semantic-threshold", type=float, default=0.92)
    parser.add_argument("--transform", action="store_true",
                        help="启用流式安全响应变换（实验 19：think 剥离 + JSON 校验）")
    parser.add_argument("--templates-yaml", default=None,
                        help="提示词模板注册表（实验 18）")
    parser.add_argument("--injection-guard", action="store_true",
                        help="启用注入检测规则引擎（实验 17；裁判模式见 guard_injection）")
    parser.add_argument("--pii-guard", action="store_true",
                        help="启用 PII 脱敏/还原（实验 16）")
    parser.add_argument("--redis-url", default=None,
                        help="Redis URL（实验 24 多实例共享限流/缓存）")
    parser.add_argument("--usage-log", default=None,
                        help="usage.jsonl 路径（实验 20 结构化日志）")
    parser.add_argument("--admin-token", default=None,
                        help="Admin API token（实验 23；不设则 admin 路由 404）")
    parser.add_argument("--prices-yaml", default=None,
                        help="价目表路径（实验 13 计价与预算）")
    parser.add_argument("--rate-limit", action="store_true",
                        help="启用 per-key RPM/TPM 令牌桶限流（实验 09）")
    parser.add_argument("--concurrency", type=int, default=0,
                        help="每部署并发上限；0=关闭准入排队（实验 10）")
    parser.add_argument("--queue-mode", default="queue", choices=["queue", "fail"])
    parser.add_argument("--queue-timeout", type=float, default=30.0)
    parser.add_argument("--aging-rate", type=float, default=100.0,
                        help="排队优先级每秒前移量（防饿死）")
    parser.add_argument("--breaker-window", type=int, default=20)
    parser.add_argument("--breaker-threshold", type=float, default=0.5)
    parser.add_argument("--breaker-open-seconds", type=float, default=5.0)
    parser.add_argument("--health-interval", type=float, default=0.0,
                        help="主动探活周期秒；0=关闭（实验 08）")
    parser.add_argument("--max-attempts", type=int, default=1,
                        help="每部署最大尝试次数（1=关闭重试；实验 07 开启）")
    parser.add_argument("--retry-base-ms", type=int, default=100)
    parser.add_argument("--first-byte-ms", type=int, default=30000,
                        help="流式首字节超时")
    parser.add_argument("--lb", default="round_robin", choices=list(STRATEGIES),
                        help="默认负载均衡策略（注册表顶层 load_balance 可覆盖之；"
                             "请求头 x-lb-strategy 优先级最高）")
    parser.add_argument("--upstream", default=None,
                        help="（01 兼容别名）等价于 --ollama-url")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--llamacpp-url", default=None)
    parser.add_argument("--mlx-url", default=None)
    parser.add_argument("--mlx-model", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    registry = None
    configs: list[ProviderConfig]
    if args.registry:
        from .registry import Registry
        try:
            registry = Registry.load(args.registry)
        except ValueError as exc:
            parser.error(str(exc))
        configs = _registry_configs(registry)
    else:
        ollama_url = args.upstream or args.ollama_url
        configs = [ProviderConfig(kind="ollama", base_url=ollama_url,
                                  models={"qwen3:4b": "qwen3:4b"}, default=True)]
        if args.llamacpp_url:
            configs.append(ProviderConfig(kind="llamacpp", base_url=args.llamacpp_url,
                                          models={"qwen3-4b-gguf": "qwen3-4b-gguf"}))
        if args.mlx_url:
            if not args.mlx_model:
                parser.error("--mlx-url 需要配套 --mlx-model（mlx 按 model 字段找模型）")
            configs.append(ProviderConfig(kind="openai", base_url=args.mlx_url,
                                          models={"qwen3-4b-mlx": args.mlx_model}))

    import uvicorn
    policy = RetryPolicy(max_attempts=args.max_attempts,
                         base_ms=args.retry_base_ms,
                         first_byte_ms=args.first_byte_ms)
    br = CircuitBreaker(args.breaker_window, args.breaker_threshold,
                        args.breaker_open_seconds) if args.breaker else None
    canary_mgr = CanaryManager()  # 金丝雀管理器常驻（/internal/canary 热切）
    admin_store = AdminTokenStore(args.admin_token) if args.admin_token else None
    reloader = None
    if admin_store:
        _reload_paths = {}
        if args.templates_yaml:
            _reload_paths["templates"] = args.templates_yaml
        if args.registry:
            _reload_paths["models"] = args.registry
        if _reload_paths:
            def _validate(name, raw):
                from .registry import RegistryConfig
                if name == "models":
                    RegistryConfig.model_validate(raw)
                return raw
            reloader = HotReloader(_reload_paths, _validate)
            errs = reloader.load_all()
            if errs:
                raise SystemExit(f"config load errors: {errs}")
    hm = None
    if args.health_interval > 0:
        targets = {alias: (cfg.base_url, cfg.kind)
                   for cfg in configs for alias in cfg.models}
        hm = HealthMonitor(targets, interval=args.health_interval)
    gate = AdmissionGate(args.concurrency, args.queue_mode,
                         queue_timeout=args.queue_timeout,
                         aging_rate=args.aging_rate) if args.concurrency > 0 else None
    ledger = TokenLedger(args.ledger_db) if args.ledger_db else None
    counter = TokenCounter(args.tokenizer_dir) if args.ledger_db else None
    pricing = PricingEngine(args.prices_yaml) if args.prices_yaml else None
    budgets = BudgetLedger(RealClock()) if args.prices_yaml else None
    ledger = TokenLedger(args.ledger_db) if args.ledger_db else None
    counter = TokenCounter(args.tokenizer_dir) if args.ledger_db else None
    cache = ExactCache(args.cache_ttl) if args.cache_exact else None
    sem_cache = SemanticCache(threshold=args.semantic_threshold) \
        if args.semantic_cache and args.cache_exact else None
    pii_guard = PIISanitizer() if args.pii_guard else None
    injection_guard = InjectionGuard() if args.injection_guard else None
    usage_log = UsageLogger(args.usage_log, pii_sanitizer=pii_guard) \
        if args.usage_log else None
    decorator = PromptDecorator(TemplateRegistry(args.templates_yaml)) \
        if args.templates_yaml else None
    transform_enabled = args.transform
    redis_limiter = RedisRateLimiter(args.redis_url) if args.redis_url else None
    redis_cache = RedisCache(args.redis_url) if args.redis_url else None
    uvicorn.run(create_app(configs, registry, args.keys_db, args.lb, policy, br, hm,
                           args.rate_limit, gate, canary_mgr, pii_guard,
                           injection_guard, decorator, transform_enabled,
                           admin_store, reloader, ledger, counter,
                           args.max_ctx, pricing, budgets, cache, sem_cache,
                           usage_log, redis_limiter, redis_cache),
                host=args.host, port=args.port,
                log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
