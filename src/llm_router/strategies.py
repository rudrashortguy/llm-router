from __future__ import annotations

import random
from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING

from llm_router.exceptions import NoProviderAvailableError
from llm_router.provider import ProviderStats

if TYPE_CHECKING:
    from llm_router.config import ProviderConfig


class RoutingStrategyType(str, Enum):
    LATENCY = "latency"
    COST = "cost"
    PRIORITY_FAILOVER = "priority_failover"
    ROUND_ROBIN = "round_robin"
    WEIGHTED_RANDOM = "weighted_random"


class RoutingStrategy(ABC):
    """Abstract base class for routing strategies."""

    @abstractmethod
    async def select(
        self,
        providers: list[ProviderConfig],
        stats: dict[str, ProviderStats],
        request_model: str,
    ) -> ProviderConfig:
        ...


class LatencyStrategy(RoutingStrategy):
    """Routes to the provider with the lowest historical latency."""

    async def select(
        self,
        providers: list[ProviderConfig],
        stats: dict[str, ProviderStats],
        request_model: str,
    ) -> ProviderConfig:
        available = [p for p in providers if self._is_available(p.name, stats)]
        if not available:
            raise NoProviderAvailableError("No providers available for latency-based routing")
        scored = sorted(
            available,
            key=lambda p: stats.get(p.name, ProviderStats()).avg_latency_ms,
        )
        return scored[0]

    @staticmethod
    def _is_available(name: str, stats: dict[str, ProviderStats]) -> bool:
        s = stats.get(name)
        if s is None:
            return True
        return s.available and s.error_rate < 0.5


class CostStrategy(RoutingStrategy):
    """Routes to the cheapest provider."""

    async def select(
        self,
        providers: list[ProviderConfig],
        stats: dict[str, ProviderStats],
        request_model: str,
    ) -> ProviderConfig:
        available = [p for p in providers if self._is_available(p.name, stats)]
        if not available:
            raise NoProviderAvailableError("No providers available for cost-based routing")
        scored = sorted(
            available,
            key=lambda p: p.cost_per_input_token + p.cost_per_output_token,
        )
        return scored[0]

    @staticmethod
    def _is_available(name: str, stats: dict[str, ProviderStats]) -> bool:
        s = stats.get(name)
        if s is None:
            return True
        return s.available and s.error_rate < 0.5


class PriorityFailoverStrategy(RoutingStrategy):
    """Routes to the highest-priority provider, failing over to lower-priority providers."""

    async def select(
        self,
        providers: list[ProviderConfig],
        stats: dict[str, ProviderStats],
        request_model: str,
    ) -> ProviderConfig:
        sorted_providers = sorted(providers, key=lambda p: p.priority)
        for provider in sorted_providers:
            s = stats.get(provider.name)
            if s is None or (s.available and s.error_rate < 0.5):
                return provider
        raise NoProviderAvailableError("No providers available for priority failover routing")


class RoundRobinStrategy(RoutingStrategy):
    """Routes requests in a round-robin fashion across available providers."""

    def __init__(self) -> None:
        self._counter: dict[str, int] = {}

    async def select(
        self,
        providers: list[ProviderConfig],
        stats: dict[str, ProviderStats],
        request_model: str,
    ) -> ProviderConfig:
        available = [p for p in providers if self._is_available(p.name, stats)]
        if not available:
            raise NoProviderAvailableError("No providers available for round-robin routing")
        key = request_model
        idx = self._counter.get(key, 0) % len(available)
        self._counter[key] = idx + 1
        return available[idx]

    @staticmethod
    def _is_available(name: str, stats: dict[str, ProviderStats]) -> bool:
        s = stats.get(name)
        if s is None:
            return True
        return s.available and s.error_rate < 0.5


class WeightedRandomStrategy(RoutingStrategy):
    """Routes to providers based on configured weights (random selection)."""

    async def select(
        self,
        providers: list[ProviderConfig],
        stats: dict[str, ProviderStats],
        request_model: str,
    ) -> ProviderConfig:
        available = [p for p in providers if self._is_available(p.name, stats)]
        if not available:
            raise NoProviderAvailableError("No providers available for weighted random routing")
        weights = [p.weight for p in available]
        total = sum(weights)
        if total == 0:
            return random.choice(available)
        normalized = [w / total for w in weights]
        return random.choices(available, weights=normalized, k=1)[0]

    @staticmethod
    def _is_available(name: str, stats: dict[str, ProviderStats]) -> bool:
        s = stats.get(name)
        if s is None:
            return True
        return s.available and s.error_rate < 0.5


STRATEGY_MAP: dict[RoutingStrategyType, RoutingStrategy] = {
    RoutingStrategyType.LATENCY: LatencyStrategy(),
    RoutingStrategyType.COST: CostStrategy(),
    RoutingStrategyType.PRIORITY_FAILOVER: PriorityFailoverStrategy(),
    RoutingStrategyType.ROUND_ROBIN: RoundRobinStrategy(),
    RoutingStrategyType.WEIGHTED_RANDOM: WeightedRandomStrategy(),
}


def get_strategy(strategy_name: str) -> RoutingStrategy:
    try:
        strategy_type = RoutingStrategyType(strategy_name.lower())
        return STRATEGY_MAP[strategy_type]
    except ValueError:
        return STRATEGY_MAP[RoutingStrategyType.LATENCY]
