from __future__ import annotations

from typing import AsyncGenerator

import pytest

from llm_router.caching.memory_cache import MemoryCache
from llm_router.config import CacheConfig, ProviderConfig, RouterConfig
from llm_router.gateway import LLMRouter


@pytest.fixture
def provider_config_openai() -> ProviderConfig:
    return ProviderConfig(
        name="openai",
        api_key="test-key-openai",
        models=["gpt-3.5-turbo"],
        cost_per_input_token=0.001,
        cost_per_output_token=0.002,
        priority=1,
        weight=2.0,
    )


@pytest.fixture
def provider_config_anthropic() -> ProviderConfig:
    return ProviderConfig(
        name="anthropic",
        api_key="test-key-anthropic",
        models=["claude-3-haiku"],
        cost_per_input_token=0.00025,
        cost_per_output_token=0.00125,
        priority=2,
        weight=1.0,
    )


@pytest.fixture
def provider_config_gemini() -> ProviderConfig:
    return ProviderConfig(
        name="gemini",
        api_key="test-key-gemini",
        models=["gemini-pro"],
        enabled=False,
        priority=3,
    )


@pytest.fixture
def router_config(
    provider_config_openai: ProviderConfig,
    provider_config_anthropic: ProviderConfig,
    provider_config_gemini: ProviderConfig,
) -> RouterConfig:
    from llm_router.config import MonitoringConfig
    return RouterConfig(
        providers=[provider_config_openai, provider_config_anthropic, provider_config_gemini],
        strategy="priority_failover",
        cache=CacheConfig(enabled=False),
        monitoring=MonitoringConfig(enable_prometheus=False),
    )


@pytest.fixture
async def router(router_config: RouterConfig) -> AsyncGenerator[LLMRouter, None]:
    r = LLMRouter(config=router_config)
    yield r
    await r.close()


@pytest.fixture
def memory_cache() -> MemoryCache:
    return MemoryCache(max_size=100, default_ttl=60)
