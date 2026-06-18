from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ProviderConfig(BaseModel):
    """Configuration for a single LLM provider."""

    name: str
    api_key: str = ""
    api_base: str | None = None
    models: list[str] = Field(default_factory=lambda: ["default"])
    max_requests_per_minute: int = 60
    max_tokens_per_minute: int = 100_000
    max_retries: int = 3
    timeout_seconds: float = 60.0
    cost_per_input_token: float = 0.0
    cost_per_output_token: float = 0.0
    weight: float = 1.0
    enabled: bool = True
    priority: int = 10

    @model_validator(mode="after")
    def resolve_api_key(self) -> ProviderConfig:
        env_var = f"{self.name.upper()}_API_KEY"
        if not self.api_key:
            self.api_key = os.getenv(env_var, "")
        return self


class CacheConfig(BaseModel):
    """Configuration for response caching."""

    enabled: bool = True
    backend: Literal["memory", "redis"] = "memory"
    default_ttl_seconds: int = 300
    max_size: int = 1000
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "llm_router:"


class MonitoringConfig(BaseModel):
    """Configuration for monitoring and observability."""

    enable_prometheus: bool = True
    prometheus_port: int = 8000
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    enable_request_logging: bool = True


class BudgetConfig(BaseModel):
    """Configuration for cost budgets."""

    daily_budget_usd: float | None = None
    monthly_budget_usd: float | None = None
    alert_threshold: float = 0.8


class RouterConfig(BaseModel):
    """Top-level configuration for the LLM Router."""

    providers: list[ProviderConfig] = Field(default_factory=list)
    default_provider: str = ""
    strategy: str = "latency"
    cache: CacheConfig = Field(default_factory=CacheConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    request_id_header: str = "X-Request-ID"
    openai_compatible_endpoint: bool = False
    openai_compatible_port: int = 8080

    @classmethod
    def from_yaml(cls, path: str | Path) -> RouterConfig:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouterConfig:
        return cls(**data)

    def get_provider(self, name: str) -> ProviderConfig | None:
        for p in self.providers:
            if p.name == name:
                return p
        return None

    def get_enabled_providers(self) -> list[ProviderConfig]:
        return [p for p in self.providers if p.enabled]
