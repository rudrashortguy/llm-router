from __future__ import annotations

import pytest

from llm_router.config import ProviderConfig
from llm_router.exceptions import NoProviderAvailableError
from llm_router.gateway import ProviderStats
from llm_router.strategies import (
    CostStrategy,
    LatencyStrategy,
    PriorityFailoverStrategy,
    RoundRobinStrategy,
    WeightedRandomStrategy,
    get_strategy,
    RoutingStrategyType,
)


@pytest.fixture
def providers() -> list[ProviderConfig]:
    return [
        ProviderConfig(name="openai", api_key="k1", cost_per_input_token=0.01, cost_per_output_token=0.03, priority=1, weight=3.0),
        ProviderConfig(name="anthropic", api_key="k2", cost_per_input_token=0.005, cost_per_output_token=0.015, priority=2, weight=1.0),
        ProviderConfig(name="gemini", api_key="k3", cost_per_input_token=0.001, cost_per_output_token=0.002, priority=3, weight=2.0),
    ]


@pytest.fixture
def stats() -> dict[str, ProviderStats]:
    return {
        "openai": ProviderStats(available=True, total_latency_ms=300, request_count=3),
        "anthropic": ProviderStats(available=True, total_latency_ms=150, request_count=3),
        "gemini": ProviderStats(available=True, total_latency_ms=600, request_count=3),
    }


class TestLatencyStrategy:
    async def test_select_lowest_latency(self, providers, stats):
        strategy = LatencyStrategy()
        result = await strategy.select(providers, stats, "gpt-4")
        assert result.name == "anthropic"

    async def test_no_available_providers(self, providers):
        strategy = LatencyStrategy()
        s = {p.name: ProviderStats(available=False, request_count=10, error_count=10) for p in providers}
        with pytest.raises(NoProviderAvailableError):
            await strategy.select(providers, s, "gpt-4")

    async def test_skips_unavailable(self, providers, stats):
        strategy = LatencyStrategy()
        stats["anthropic"] = ProviderStats(available=False)
        result = await strategy.select(providers, stats, "gpt-4")
        assert result.name == "openai"


class TestCostStrategy:
    async def test_select_cheapest(self, providers, stats):
        strategy = CostStrategy()
        result = await strategy.select(providers, stats, "gpt-4")
        assert result.name == "gemini"

    async def test_no_available_providers(self, providers):
        strategy = CostStrategy()
        s = {p.name: ProviderStats(available=False, request_count=10, error_count=10) for p in providers}
        with pytest.raises(NoProviderAvailableError):
            await strategy.select(providers, s, "gpt-4")


class TestPriorityFailoverStrategy:
    async def test_select_highest_priority(self, providers, stats):
        strategy = PriorityFailoverStrategy()
        result = await strategy.select(providers, stats, "gpt-4")
        assert result.name == "openai"

    async def test_failover_on_unavailable(self, providers, stats):
        strategy = PriorityFailoverStrategy()
        stats["openai"] = ProviderStats(available=False)
        result = await strategy.select(providers, stats, "gpt-4")
        assert result.name == "anthropic"

    async def test_all_unavailable(self, providers):
        strategy = PriorityFailoverStrategy()
        s = {p.name: ProviderStats(available=False, request_count=5, error_count=5) for p in providers}
        with pytest.raises(NoProviderAvailableError):
            await strategy.select(providers, s, "gpt-4")


class TestRoundRobinStrategy:
    async def test_round_robin_rotation(self, providers, stats):
        strategy = RoundRobinStrategy()
        first = await strategy.select(providers, stats, "gpt-4")
        second = await strategy.select(providers, stats, "gpt-4")
        third = await strategy.select(providers, stats, "gpt-4")
        names = [first.name, second.name, third.name]
        assert len(set(names)) == 3

    async def test_no_available(self, providers):
        strategy = RoundRobinStrategy()
        s = {p.name: ProviderStats(available=False, request_count=5, error_count=5) for p in providers}
        with pytest.raises(NoProviderAvailableError):
            await strategy.select(providers, s, "gpt-4")


class TestWeightedRandomStrategy:
    async def test_selects_from_available(self, providers, stats):
        strategy = WeightedRandomStrategy()
        result = await strategy.select(providers, stats, "gpt-4")
        assert result.name in ("openai", "anthropic", "gemini")

    async def test_no_available(self, providers):
        strategy = WeightedRandomStrategy()
        s = {p.name: ProviderStats(available=False, request_count=5, error_count=5) for p in providers}
        with pytest.raises(NoProviderAvailableError):
            await strategy.select(providers, s, "gpt-4")


class TestGetStrategy:
    def test_get_strategy_by_name(self):
        assert isinstance(get_strategy("latency"), LatencyStrategy)
        assert isinstance(get_strategy("cost"), CostStrategy)
        assert isinstance(get_strategy("priority_failover"), PriorityFailoverStrategy)
        assert isinstance(get_strategy("round_robin"), RoundRobinStrategy)
        assert isinstance(get_strategy("weighted_random"), WeightedRandomStrategy)

    def test_get_strategy_invalid_fallsback(self):
        result = get_strategy("invalid_name")
        assert isinstance(result, LatencyStrategy)

    def test_routing_strategy_type_values(self):
        assert RoutingStrategyType.LATENCY.value == "latency"
        assert RoutingStrategyType.COST.value == "cost"
        assert RoutingStrategyType.PRIORITY_FAILOVER.value == "priority_failover"
        assert RoutingStrategyType.ROUND_ROBIN.value == "round_robin"
        assert RoutingStrategyType.WEIGHTED_RANDOM.value == "weighted_random"
