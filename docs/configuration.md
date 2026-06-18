# Configuration

## YAML Configuration

llm-router can be configured via YAML file:

```yaml
providers:
  - name: openai
    api_key: ""  # Or set OPENAI_API_KEY env var
    models:
      - gpt-4
      - gpt-3.5-turbo
    max_requests_per_minute: 100
    max_tokens_per_minute: 100000
    cost_per_input_token: 0.01
    cost_per_output_token: 0.03
    priority: 1
    weight: 3.0
    enabled: true
    max_retries: 3
    timeout_seconds: 60.0

strategy: latency
default_provider: ""

cache:
  enabled: true
  backend: memory  # or "redis"
  default_ttl_seconds: 300
  max_size: 1000
  redis_url: "redis://localhost:6379/0"

monitoring:
  enable_prometheus: true
  prometheus_port: 8000
  log_level: INFO
  log_format: json

budget:
  daily_budget_usd: 50.0
  monthly_budget_usd: 1000.0
  alert_threshold: 0.8
```

## Python Configuration

```python
from llm_router import LLMRouter, RouterConfig, ProviderConfig
from llm_router.config import CacheConfig, MonitoringConfig, BudgetConfig

config = RouterConfig(
    providers=[
        ProviderConfig(
            name="openai",
            api_key="sk-...",
            models=["gpt-4"],
            cost_per_input_token=0.01,
            cost_per_output_token=0.03,
            priority=1,
        ),
    ],
    strategy="latency",
    cache=CacheConfig(enabled=True, backend="memory"),
    monitoring=MonitoringConfig(enable_prometheus=True),
    budget=BudgetConfig(daily_budget_usd=50.0),
)

router = LLMRouter(config=config)
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `GEMINI_API_KEY` | Google Gemini API key |
| `TOGETHER_API_KEY` | Together AI API key |

## ProviderConfig Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | str | required | Provider name (openai, anthropic, gemini, together) |
| `api_key` | str | "" | API key (or set via env var) |
| `api_base` | str? | None | Custom API base URL |
| `models` | list[str] | ["default"] | Supported models |
| `max_requests_per_minute` | int | 60 | Rate limit for requests |
| `max_tokens_per_minute` | int | 100000 | Rate limit for tokens |
| `max_retries` | int | 3 | Max retry attempts |
| `timeout_seconds` | float | 60.0 | Request timeout |
| `cost_per_input_token` | float | 0.0 | Cost per 1K input tokens |
| `cost_per_output_token` | float | 0.0 | Cost per 1K output tokens |
| `weight` | float | 1.0 | Weight for weighted random strategy |
| `enabled` | bool | True | Whether provider is active |
| `priority` | int | 10 | Priority (lower = higher priority) |

## RouterConfig Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `providers` | list[ProviderConfig] | [] | List of provider configs |
| `default_provider` | str | "" | Default provider name |
| `strategy` | str | "latency" | Routing strategy |
| `cache` | CacheConfig | default | Cache configuration |
| `monitoring` | MonitoringConfig | default | Monitoring configuration |
| `budget` | BudgetConfig | default | Budget configuration |
