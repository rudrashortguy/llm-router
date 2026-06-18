from __future__ import annotations

import hashlib
import json
from typing import Any

from llm_router.caching.memory_cache import MemoryCache
from llm_router.config import CacheConfig
from llm_router.exceptions import CacheError
from llm_router.provider import LLMRequest, ProviderResponse


class CacheManager:
    """Manages caching of LLM responses with pluggable backends."""

    def __init__(self, config: CacheConfig) -> None:
        self.config = config
        self._backend: MemoryCache | None = None

    def _get_backend(self) -> MemoryCache:
        if self._backend is None:
            if self.config.backend == "redis":
                try:
                    import redis.asyncio as aioredis
                    self._redis_client = aioredis.from_url(
                        self.config.redis_url,
                        decode_responses=True,
                    )
                    self._backend = MemoryCache(
                        max_size=self.config.max_size,
                        default_ttl=self.config.default_ttl_seconds,
                    )
                except ImportError:
                    raise CacheError("Redis backend requires 'redis' package: pip install llm-router[redis]")
            else:
                self._backend = MemoryCache(
                    max_size=self.config.max_size,
                    default_ttl=self.config.default_ttl_seconds,
                )
        return self._backend

    def _build_cache_key(self, request: LLMRequest) -> str:
        data = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
            "stop": request.stop,
        }
        raw = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    async def get(self, request: LLMRequest) -> ProviderResponse | None:
        if not self.config.enabled:
            return None
        key = self._build_cache_key(request)
        cached = self._get_backend().get(key)
        if cached is not None and isinstance(cached, dict):
            return ProviderResponse(**cached)
        return None

    async def set(self, request: LLMRequest, response: ProviderResponse) -> None:
        if not self.config.enabled:
            return
        key = self._build_cache_key(request)
        self._get_backend().set(key, response.__dict__)

    async def invalidate(self, request: LLMRequest) -> None:
        if not self.config.enabled:
            return
        key = self._build_cache_key(request)
        self._get_backend().delete(key)

    async def clear(self) -> None:
        self._get_backend().clear()

    async def close(self) -> None:
        if hasattr(self, "_redis_client"):
            await self._redis_client.close()
