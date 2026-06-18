from __future__ import annotations

import time

import pytest

from llm_router.caching.cache_manager import CacheManager
from llm_router.caching.memory_cache import MemoryCache
from llm_router.config import CacheConfig
from llm_router.provider import LLMRequest, ProviderResponse, TokenUsage


class TestMemoryCache:
    def test_set_and_get(self, memory_cache: MemoryCache):
        memory_cache.set("key1", "value1")
        assert memory_cache.get("key1") == "value1"

    def test_get_nonexistent(self, memory_cache: MemoryCache):
        assert memory_cache.get("nonexistent") is None

    def test_ttl_expiry(self, memory_cache: MemoryCache):
        memory_cache.set("key1", "value1", ttl=1)
        assert memory_cache.get("key1") == "value1"
        time.sleep(1.1)
        assert memory_cache.get("key1") is None

    def test_delete(self, memory_cache: MemoryCache):
        memory_cache.set("key1", "value1")
        memory_cache.delete("key1")
        assert memory_cache.get("key1") is None

    def test_clear(self, memory_cache: MemoryCache):
        memory_cache.set("key1", "value1")
        memory_cache.set("key2", "value2")
        memory_cache.clear()
        assert memory_cache.get("key1") is None
        assert memory_cache.get("key2") is None

    def test_eviction_lru(self):
        cache = MemoryCache(max_size=3, default_ttl=60)
        cache.set("a", "1")
        cache.set("b", "2")
        cache.set("c", "3")
        # Access 'a' to make it recently used
        cache.get("a")
        # This should evict 'b' (least recently used after 'a' access)
        cache.set("d", "4")
        assert cache.get("b") is None
        assert cache.get("a") == "1"
        assert cache.get("d") == "4"

    def test_size_property(self, memory_cache: MemoryCache):
        assert memory_cache.size == 0
        memory_cache.set("a", "1")
        assert memory_cache.size == 1

    def test_get_or_set_with_factory(self, memory_cache: MemoryCache):
        result = memory_cache.get_or_set("key", lambda: "computed_value")
        assert result == "computed_value"
        # Second call should return cached value
        result2 = memory_cache.get_or_set("key", lambda: "new_value")
        assert result2 == "computed_value"

    def test_get_or_set_direct_value(self, memory_cache: MemoryCache):
        result = memory_cache.get_or_set("key", "direct_value")
        assert result == "direct_value"


class TestCacheManager:
    @pytest.fixture
    def cache_manager(self):
        config = CacheConfig(enabled=True, backend="memory", default_ttl_seconds=60, max_size=100)
        return CacheManager(config)

    @pytest.mark.asyncio
    async def test_cache_hit(self, cache_manager: CacheManager):
        request = LLMRequest(model="gpt-4", messages=[{"role": "user", "content": "hello"}])
        response = ProviderResponse(
            content="world",
            model="gpt-4",
            provider="openai",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            request_id="test123",
        )
        await cache_manager.set(request, response)
        cached = await cache_manager.get(request)
        assert cached is not None
        assert cached.content == "world"
        assert cached.request_id == "test123"

    @pytest.mark.asyncio
    async def test_cache_miss(self, cache_manager: CacheManager):
        request = LLMRequest(model="gpt-4", messages=[{"role": "user", "content": "hello"}])
        cached = await cache_manager.get(request)
        assert cached is None

    @pytest.mark.asyncio
    async def test_cache_disabled(self):
        config = CacheConfig(enabled=False)
        cm = CacheManager(config)
        request = LLMRequest(model="gpt-4", messages=[{"role": "user", "content": "hello"}])
        await cm.set(request, ProviderResponse(
            content="x", model="gpt-4", provider="openai",
            usage=TokenUsage(), request_id="r1",
        ))
        cached = await cm.get(request)
        assert cached is None

    @pytest.mark.asyncio
    async def test_invalidate(self, cache_manager: CacheManager):
        request = LLMRequest(model="gpt-4", messages=[{"role": "user", "content": "hello"}])
        response = ProviderResponse(
            content="world", model="gpt-4", provider="openai",
            usage=TokenUsage(), request_id="r1",
        )
        await cache_manager.set(request, response)
        await cache_manager.invalidate(request)
        cached = await cache_manager.get(request)
        assert cached is None

    @pytest.mark.asyncio
    async def test_clear(self, cache_manager: CacheManager):
        r1 = LLMRequest(model="gpt-4", messages=[{"role": "user", "content": "a"}])
        r2 = LLMRequest(model="gpt-4", messages=[{"role": "user", "content": "b"}])
        resp = ProviderResponse(content="x", model="gpt-4", provider="openai", usage=TokenUsage(), request_id="r1")
        await cache_manager.set(r1, resp)
        await cache_manager.set(r2, resp)
        await cache_manager.clear()
        assert await cache_manager.get(r1) is None
        assert await cache_manager.get(r2) is None
