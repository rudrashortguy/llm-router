from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from llm_router.caching.cache_manager import CacheManager
from llm_router.config import RouterConfig
from llm_router.exceptions import (
    NoProviderAvailableError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
)
from llm_router.monitoring.logger import Logger
from llm_router.monitoring.metrics import MetricsCollector
from llm_router.provider import LLMRequest, ProviderResponse, ProviderStatus, ProviderStats, TokenUsage
from llm_router.providers import PROVIDER_REGISTRY, get_provider_class
from llm_router.providers.base import BaseProvider
from llm_router.strategies import RoutingStrategyType, get_strategy


class RateLimiter:
    """Token-bucket rate limiter for requests and tokens."""

    def __init__(self, max_requests: int, max_tokens: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.window_seconds = window_seconds
        self._requests: list[float] = []
        self._tokens_used: list[tuple[float, int]] = []

    def is_allowed(self, tokens: int = 0) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        self._requests = [t for t in self._requests if t > cutoff]
        self._tokens_used = [(t, c) for t, c in self._tokens_used if t > cutoff]
        if len(self._requests) >= self.max_requests:
            return False
        total_tokens = sum(c for _, c in self._tokens_used)
        if total_tokens + tokens > self.max_tokens:
            return False
        return True

    def record(self, tokens: int = 0) -> None:
        now = time.monotonic()
        self._requests.append(now)
        if tokens > 0:
            self._tokens_used.append((now, tokens))

    @property
    def remaining_requests(self) -> int:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        self._requests = [t for t in self._requests if t > cutoff]
        return max(0, self.max_requests - len(self._requests))

    @property
    def remaining_tokens(self) -> int:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        self._tokens_used = [(t, c) for t, c in self._tokens_used if t > cutoff]
        used = sum(c for _, c in self._tokens_used)
        return max(0, self.max_tokens - used)


class BudgetTracker:
    """Tracks and enforces cost budgets."""

    def __init__(self, daily_budget: float | None = None, monthly_budget: float | None = None) -> None:
        self.daily_budget = daily_budget
        self.monthly_budget = monthly_budget
        self._daily_cost: float = 0.0
        self._monthly_cost: float = 0.0
        self._last_reset_day: int = datetime.now(timezone.utc).day
        self._last_reset_month: int = datetime.now(timezone.utc).month

    def record_cost(self, cost_usd: float) -> None:
        now = datetime.now(timezone.utc)
        if now.day != self._last_reset_day:
            self._daily_cost = 0.0
            self._last_reset_day = now.day
        if now.month != self._last_reset_month:
            self._monthly_cost = 0.0
            self._last_reset_month = now.month
        self._daily_cost += cost_usd
        self._monthly_cost += cost_usd

    def is_within_budget(self) -> bool:
        if self.daily_budget is not None and self._daily_cost >= self.daily_budget:
            return False
        if self.monthly_budget is not None and self._monthly_cost >= self.monthly_budget:
            return False
        return True

    @property
    def daily_cost(self) -> float:
        return self._daily_cost

    @property
    def monthly_cost(self) -> float:
        return self._monthly_cost


class LLMRouter:
    """Main router class for multi-provider LLM gateway."""

    def __init__(
        self,
        config: RouterConfig | None = None,
        config_path: str | None = None,
    ) -> None:
        if config is None and config_path is not None:
            config = RouterConfig.from_yaml(config_path)
        self.config = config or RouterConfig()
        self._logger = Logger(
            level=self.config.monitoring.log_level,
            log_format=self.config.monitoring.log_format,
        )
        self._metrics = MetricsCollector(
            port=self.config.monitoring.prometheus_port,
            enabled=self.config.monitoring.enable_prometheus,
        )
        self._cache = CacheManager(self.config.cache)
        self._budget = BudgetTracker(
            daily_budget=self.config.budget.daily_budget_usd,
            monthly_budget=self.config.budget.monthly_budget_usd,
        )
        self._providers: dict[str, BaseProvider] = {}
        self._stats: dict[str, ProviderStats] = {}
        self._rate_limiters: dict[str, RateLimiter] = {}
        self._strategy = get_strategy(self.config.strategy)
        self._closed = False

        self._initialize()

    def _initialize(self) -> None:
        self._metrics.start()
        for provider_config in self.config.providers:
            provider_cls = get_provider_class(provider_config.name)
            self._providers[provider_config.name] = provider_cls(provider_config)
            self._stats[provider_config.name] = ProviderStats()
            self._rate_limiters[provider_config.name] = RateLimiter(
                max_requests=provider_config.max_requests_per_minute,
                max_tokens=provider_config.max_tokens_per_minute,
            )
            self._metrics.set_provider_available(provider_config.name, True)

    def _get_provider(self, name: str) -> BaseProvider:
        provider = self._providers.get(name)
        if provider is None:
            raise ProviderError(provider=name, message=f"Provider '{name}' is not configured")
        return provider

    def _check_rate_limit(self, provider_name: str, tokens: int = 0) -> None:
        limiter = self._rate_limiters.get(provider_name)
        if limiter and not limiter.is_allowed(tokens):
            raise RateLimitError(provider=provider_name)

    def _check_budget(self) -> None:
        if not self._budget.is_within_budget():
            raise QuotaExceededError(
                provider="all",
                limit_type="budget",
            )

    async def _route(
        self,
        request: LLMRequest,
        attempt: int = 0,
    ) -> tuple[BaseProvider, ProviderStats]:
        self._check_budget()
        provider_config = await self._strategy.select(
            providers=self.config.get_enabled_providers(),
            stats=self._stats,
            request_model=request.model,
        )
        stats = self._stats[provider_config.name]
        if stats.rate_limited_until > time.monotonic():
            raise RateLimitError(provider=provider_config.name)
        provider = self._get_provider(provider_config.name)
        self._check_rate_limit(provider_config.name)
        return provider, stats

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        stream: bool = False,
        provider_hint: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        request = LLMRequest(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            stream=stream,
            provider_hint=provider_hint,
            metadata=metadata or {},
        )
        return await self._execute(request)

    async def _execute(self, request: LLMRequest) -> ProviderResponse:
        self._logger.set_request_id(request.request_id)
        self._logger.info("request_started", model=request.model, messages=len(request.messages))
        self._metrics.track_request(request.request_id)

        cached = await self._cache.get(request)
        if cached is not None:
            self._metrics.record_cache_hit()
            self._logger.info("cache_hit", request_id=request.request_id)
            return cached
        self._metrics.record_cache_miss()

        if request.provider_hint:
            try:
                return await self._execute_with_provider(request, request.provider_hint)
            except ProviderError:
                self._logger.warning("provider_hint_failed, falling back", hint=request.provider_hint)

        last_error: Exception | None = None
        for attempt in range(self._get_max_retries()):
            try:
                provider, stats = await self._route(request, attempt)
                response = await self._execute_with_provider(request, provider.config.name)
                await self._cache.set(request, response)
                return response
            except RateLimitError as e:
                last_error = e
                self._metrics.record_error(e.provider, "rate_limit")
                self._stats[e.provider].rate_limited_until = time.monotonic() + (e.retry_after or 5.0)
                self._logger.warning("rate_limit", provider=e.provider, retry_after=e.retry_after)
                await asyncio.sleep(min(e.retry_after or 1.0, 5.0))
            except ProviderError as e:
                last_error = e
                self._metrics.record_error(e.provider, "provider_error")
                self._mark_provider_error(e.provider)
                self._logger.error("provider_error", provider=e.provider, status=e.status_code)
                await asyncio.sleep(0.5 * (attempt + 1))
            except QuotaExceededError as e:
                self._metrics.record_error("all", "budget_exceeded")
                self._logger.error("budget_exceeded")
                raise

        self._metrics.release_request(request.request_id)
        if last_error:
            raise last_error
        raise NoProviderAvailableError("All providers failed")

    async def _execute_with_provider(
        self,
        request: LLMRequest,
        provider_name: str,
    ) -> ProviderResponse:
        provider = self._get_provider(provider_name)
        start = time.monotonic()
        response = await provider.complete(request)
        latency_ms = (time.monotonic() - start) * 1000
        response.latency_ms = latency_ms

        stats = self._stats[provider_name]
        stats.request_count += 1
        stats.total_latency_ms += latency_ms
        cost = response.cost_usd
        stats.total_cost_usd += cost
        self._budget.record_cost(cost)

        total_tokens = response.usage.prompt_tokens + response.usage.completion_tokens
        self._rate_limiters[provider_name].record(tokens=total_tokens)

        self._metrics.observe_request(
            provider=provider_name,
            model=response.model,
            status="success",
            latency_ms=latency_ms,
            cost_usd=cost,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )
        self._logger.info(
            "request_completed",
            provider=provider_name,
            model=response.model,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost, 6),
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )
        self._metrics.release_request(request.request_id)
        return response

    def _mark_provider_error(self, provider_name: str) -> None:
        stats = self._stats[provider_name]
        stats.error_count += 1
        stats.last_error_time = time.monotonic()
        if stats.error_rate > 0.5:
            stats.available = False
            self._metrics.set_provider_available(provider_name, False)

    def _get_max_retries(self) -> int:
        configs = self.config.get_enabled_providers()
        return max((c.max_retries for c in configs), default=3)

    def get_provider_status(self, name: str) -> ProviderStatus | None:
        config = self.config.get_provider(name)
        stats = self._stats.get(name)
        if config is None or stats is None:
            return None
        return ProviderStatus(
            name=name,
            available=stats.available,
            request_count=stats.request_count,
            error_count=stats.error_count,
            total_latency_ms=stats.total_latency_ms,
            total_cost_usd=stats.total_cost_usd,
            last_error=str(stats.last_error_time) if stats.last_error_time else None,
        )

    def get_all_statuses(self) -> list[ProviderStatus]:
        return [
            s for name in self._providers
            if (s := self.get_provider_status(name)) is not None
        ]

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for provider in self._providers.values():
            await provider.close()
        await self._cache.close()
        self._logger.info("router_closed")

    async def __aenter__(self) -> LLMRouter:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()
