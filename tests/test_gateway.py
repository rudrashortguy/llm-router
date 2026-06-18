from __future__ import annotations

import pytest

from llm_router.config import ProviderConfig
from llm_router.exceptions import ConfigurationError, ProviderError
from llm_router.gateway import BudgetTracker, RateLimiter
from llm_router.provider import LLMRequest


class TestRateLimiter:
    def test_allows_requests_within_limit(self) -> None:
        limiter = RateLimiter(max_requests=5, max_tokens=1000)
        for _ in range(5):
            assert limiter.is_allowed() is True
            limiter.record()

    def test_blocks_requests_exceeding_limit(self) -> None:
        limiter = RateLimiter(max_requests=2, max_tokens=1000)
        limiter.record()
        limiter.record()
        assert limiter.is_allowed() is False

    def test_tokens_rate_limiting(self) -> None:
        limiter = RateLimiter(max_requests=100, max_tokens=100)
        assert limiter.is_allowed(tokens=30) is True
        limiter.record(tokens=30)
        assert limiter.is_allowed(tokens=40) is True
        limiter.record(tokens=40)
        assert limiter.is_allowed(tokens=30) is True
        limiter.record(tokens=30)
        assert limiter.is_allowed(tokens=20) is False

    def test_remaining_requests(self) -> None:
        limiter = RateLimiter(max_requests=10, max_tokens=1000)
        assert limiter.remaining_requests == 10
        limiter.record()
        assert limiter.remaining_requests == 9

    def test_remaining_tokens(self) -> None:
        limiter = RateLimiter(max_requests=100, max_tokens=500)
        assert limiter.remaining_tokens == 500
        limiter.record(tokens=200)
        assert limiter.remaining_tokens == 300


class TestBudgetTracker:
    def test_no_budget_always_allowed(self) -> None:
        tracker = BudgetTracker()
        assert tracker.is_within_budget() is True
        tracker.record_cost(100.0)
        assert tracker.is_within_budget() is True

    def test_daily_budget(self) -> None:
        tracker = BudgetTracker(daily_budget=10.0)
        assert tracker.is_within_budget() is True
        tracker.record_cost(5.0)
        assert tracker.is_within_budget() is True
        tracker.record_cost(6.0)
        assert tracker.is_within_budget() is False

    def test_monthly_budget(self) -> None:
        tracker = BudgetTracker(monthly_budget=50.0)
        tracker.record_cost(30.0)
        assert tracker.is_within_budget() is True
        tracker.record_cost(25.0)
        assert tracker.is_within_budget() is False

    def test_daily_and_monthly_tracking(self) -> None:
        tracker = BudgetTracker(daily_budget=100.0, monthly_budget=500.0)
        assert tracker.daily_cost == 0.0
        assert tracker.monthly_cost == 0.0
        tracker.record_cost(50.0)
        assert tracker.daily_cost == 50.0
        assert tracker.monthly_cost == 50.0


class TestLLMRouter:
    async def test_router_initialization(self, router_config):
        from llm_router.gateway import LLMRouter
        router = LLMRouter(config=router_config)
        assert len(router._providers) == 3
        assert "openai" in router._providers
        assert "anthropic" in router._providers
        assert "gemini" in router._providers
        await router.close()

    async def test_router_context_manager(self, router_config):
        from llm_router.gateway import LLMRouter
        async with LLMRouter(config=router_config) as router:
            assert router is not None

    async def test_get_provider_status(self, router_config):
        from llm_router.gateway import LLMRouter
        async with LLMRouter(config=router_config) as router:
            status = router.get_provider_status("openai")
            assert status is not None
            assert status.name == "openai"
            assert status.available is True
            assert status.request_count == 0

    async def test_get_provider_status_nonexistent(self, router_config):
        from llm_router.gateway import LLMRouter
        async with LLMRouter(config=router_config) as router:
            status = router.get_provider_status("nonexistent")
            assert status is None

    async def test_get_all_statuses(self, router_config):
        from llm_router.gateway import LLMRouter
        async with LLMRouter(config=router_config) as router:
            statuses = router.get_all_statuses()
            assert len(statuses) == 3

    async def test_mark_provider_error(self, router_config):
        from llm_router.gateway import LLMRouter
        router = LLMRouter(config=router_config)
        stats = router._stats["openai"]
        router._mark_provider_error("openai")
        assert stats.error_count == 1

        for _ in range(3):
            stats.request_count += 1

        for _ in range(10):
            router._mark_provider_error("openai")

        assert stats.available is False
        await router.close()

    async def test_execute_with_provider_raises_on_unknown(self, router_config):
        from llm_router.gateway import LLMRouter
        async with LLMRouter(config=router_config) as router:
            request = LLMRequest(model="gpt-4", messages=[{"role": "user", "content": "hi"}])
            with pytest.raises(ProviderError):
                await router._execute_with_provider(request, "nonexistent")

    async def test_configuration_error_no_providers(self):
        from llm_router.config import CacheConfig, RouterConfig, MonitoringConfig
        from llm_router.gateway import LLMRouter
        config = RouterConfig(
            cache=CacheConfig(enabled=False),
            monitoring=MonitoringConfig(enable_prometheus=False),
        )
        router = LLMRouter(config=config)
        assert len(router._providers) == 0
        await router.close()
