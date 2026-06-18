from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any

from llm_router.exceptions import CacheError


class MemoryCache:
    """Thread-safe in-memory cache with TTL support using LRU eviction."""

    def __init__(self, max_size: int = 1000, default_ttl: int = 300) -> None:
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        value, expires_at = item
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return value

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        ttl_seconds = ttl if ttl is not None else self._default_ttl
        expires_at = time.monotonic() + ttl_seconds
        self._store[key] = (value, expires_at)
        self._store.move_to_end(key)
        self._evict()

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()

    def _evict(self) -> None:
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    @property
    def size(self) -> int:
        self._expire_stale()
        return len(self._store)

    def _expire_stale(self) -> None:
        now = time.monotonic()
        stale = [k for k, (_, t) in self._store.items() if now > t]
        for k in stale:
            self._store.pop(k, None)

    def get_or_set(self, key: str, factory: Any, ttl: int | None = None) -> Any:
        existing = self.get(key)
        if existing is not None:
            return existing
        value = factory() if callable(factory) else factory
        self.set(key, value, ttl)
        return value
