from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4


class ProviderType(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    TOGETHER = "together"


@dataclass
class LLMRequest:
    """Represents a request to an LLM provider."""

    model: str
    messages: list[dict[str, str]]
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: float = 1.0
    stop: list[str] | None = None
    stream: bool = False
    request_id: str = field(default_factory=lambda: uuid4().hex[:12])
    provider_hint: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "stop": self.stop,
            "stream": self.stream,
            "request_id": self.request_id,
        }


@dataclass
class TokenUsage:
    """Token usage information for an LLM response."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def cost(self) -> float:
        return 0.0  # Calculated externally with provider-specific pricing


@dataclass
class ProviderResponse:
    """Standardized response from an LLM provider."""

    content: str
    model: str
    provider: str
    usage: TokenUsage
    request_id: str
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    raw_response: dict[str, Any] | None = None
    finish_reason: str = "stop"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ProviderStats:
    """Runtime statistics for a provider."""

    available: bool = True
    rate_limited_until: float = 0.0
    request_count: int = 0
    error_count: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    last_error_time: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        if self.request_count == 0:
            return float("inf")
        return self.total_latency_ms / self.request_count

    @property
    def error_rate(self) -> float:
        if self.request_count == 0:
            return 0.0
        return self.error_count / self.request_count


@dataclass
class ProviderStatus:
    """Status information for a provider."""

    name: str
    available: bool = True
    rate_limited_until: datetime | None = None
    last_error: str | None = None
    request_count: int = 0
    error_count: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
