from __future__ import annotations

import time
from typing import Any

from prometheus_client import Counter, Gauge, Histogram, start_http_server


class MetricsCollector:
    """Prometheus metrics collector for the LLM Router."""

    def __init__(self, port: int = 8000, enabled: bool = True) -> None:
        self.enabled = enabled
        if not enabled:
            return
        self._port = port
        self._started = False

        self.requests_total = Counter(
            "llm_router_requests_total",
            "Total number of LLM requests",
            ["provider", "model", "status"],
        )
        self.latency_seconds = Histogram(
            "llm_router_latency_seconds",
            "Request latency in seconds",
            ["provider", "model"],
            buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
        )
        self.cost_usd = Counter(
            "llm_router_cost_usd_total",
            "Total cost in USD",
            ["provider", "model"],
        )
        self.tokens_total = Counter(
            "llm_router_tokens_total",
            "Total tokens used",
            ["provider", "model", "type"],
        )
        self.errors_total = Counter(
            "llm_router_errors_total",
            "Total number of errors",
            ["provider", "error_type"],
        )
        self.provider_available = Gauge(
            "llm_router_provider_available",
            "Provider availability (1=up, 0=down)",
            ["provider"],
        )
        self.cache_hits_total = Counter(
            "llm_router_cache_hits_total",
            "Total cache hits",
        )
        self.cache_misses_total = Counter(
            "llm_router_cache_misses_total",
            "Total cache misses",
        )
        self.active_requests = Gauge(
            "llm_router_active_requests",
            "Currently active requests",
        )

    def start(self) -> None:
        if self.enabled and not self._started:
            start_http_server(self._port)
            self._started = True

    def observe_request(
        self,
        provider: str,
        model: str,
        status: str,
        latency_ms: float,
        cost_usd: float,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        if not self.enabled:
            return
        self.requests_total.labels(provider=provider, model=model, status=status).inc()
        self.latency_seconds.labels(provider=provider, model=model).observe(latency_ms / 1000.0)
        self.cost_usd.labels(provider=provider, model=model).inc(cost_usd)
        self.tokens_total.labels(provider=provider, model=model, type="prompt").inc(prompt_tokens)
        self.tokens_total.labels(provider=provider, model=model, type="completion").inc(completion_tokens)

    def record_error(self, provider: str, error_type: str) -> None:
        if not self.enabled:
            return
        self.errors_total.labels(provider=provider, error_type=error_type).inc()

    def set_provider_available(self, provider: str, available: bool) -> None:
        if not self.enabled:
            return
        self.provider_available.labels(provider=provider).set(1 if available else 0)

    def record_cache_hit(self) -> None:
        if not self.enabled:
            return
        self.cache_hits_total.inc()

    def record_cache_miss(self) -> None:
        if not self.enabled:
            return
        self.cache_misses_total.inc()

    def track_request(self, request_id: str) -> None:
        if not self.enabled:
            return
        self.active_requests.inc()

    def release_request(self, request_id: str) -> None:
        if not self.enabled:
            return
        self.active_requests.dec()
