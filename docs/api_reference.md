# API Reference

## LLMRouter

The main router class for multi-provider LLM gateway.

### Constructor

```python
LLMRouter(config: RouterConfig | None = None, config_path: str | None = None)
```

### Methods

#### `complete`

```python
async def complete(
    messages: list[dict[str, str]],
    model: str = "gpt-3.5-turbo",
    temperature: float = 0.7,
    max_tokens: int = 1024,
    top_p: float = 1.0,
    stop: list[str] | None = None,
    stream: bool = False,
    provider_hint: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> ProviderResponse
```

Send a completion request through the router.

#### `get_provider_status`

```python
def get_provider_status(name: str) -> ProviderStatus | None
```

Get status for a specific provider.

#### `get_all_statuses`

```python
def get_all_statuses() -> list[ProviderStatus]
```

Get status for all providers.

#### `close`

```python
async def close()
```

Close all provider connections and clean up resources.

## ProviderResponse

```python
@dataclass
class ProviderResponse:
    content: str
    model: str
    provider: str
    usage: TokenUsage
    request_id: str
    latency_ms: float
    cost_usd: float
    finish_reason: str
    raw_response: dict | None
```

## TokenUsage

```python
@dataclass
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
```

## LLMRequest

```python
@dataclass
class LLMRequest:
    model: str
    messages: list[dict[str, str]]
    temperature: float
    max_tokens: int
    top_p: float
    stop: list[str] | None
    stream: bool
    request_id: str
    provider_hint: str | None
    metadata: dict[str, Any]
```

## Routing Strategies

| Strategy | Class | Description |
|----------|-------|-------------|
| `latency` | `LatencyStrategy` | Routes to lowest-latency provider |
| `cost` | `CostStrategy` | Routes to cheapest provider |
| `priority_failover` | `PriorityFailoverStrategy` | Routes by priority, falls back |
| `round_robin` | `RoundRobinStrategy` | Evenly distributes requests |
| `weighted_random` | `WeightedRandomStrategy` | Random selection by weight |

## Exceptions

| Exception | Description |
|-----------|-------------|
| `LLMRouterError` | Base exception |
| `ConfigurationError` | Invalid configuration |
| `ProviderError` | Provider returned an error |
| `RateLimitError` | Rate limit exceeded |
| `QuotaExceededError` | Budget/quota exceeded |
| `CacheError` | Cache operation failed |
| `NoProviderAvailableError` | No provider available |
