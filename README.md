# llm-router

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![CI](https://github.com/anomalyco/llm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/anomalyco/llm-router/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Coverage](https://img.shields.io/badge/coverage-90%25-brightgreen)

**llm-router** is a smart routing gateway for Large Language Models that supports multiple providers (OpenAI, Anthropic, Google Gemini, Together AI) with intelligent provider selection, automatic failover, response caching, cost tracking, and rate limiting.

---

## Features

- **Multi-Provider Support** — OpenAI, Anthropic, Google Gemini, and Together AI with a unified interface
- **Smart Routing Strategies** — Latency-based, cost-optimized, priority failover, round-robin, and weighted random
- **Automatic Failover** — Graceful degradation when providers are unavailable or rate-limited
- **Response Caching** — In-memory and Redis backends with configurable TTL
- **Cost Tracking** — Per-request cost calculation with daily/monthly budget enforcement
- **Rate Limiting** — Token-based and request-based rate limiting per provider
- **Structured Logging** — JSON-based logging with request IDs for tracing
- **Prometheus Metrics** — Requests, latency, errors, costs, and cache hit rates
- **Async Native** — Full `async`/`await` support throughout
- **OpenAI-Compatible** — Serve requests in OpenAI API format
- **Type Hints** — Fully typed with strict `mypy` compliance

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                       Client Apps                         │
└──────────────────────┬────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│                   LLMRouter (Gateway)                     │
│                                                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │ Strategy │  │  Cache   │  │  Budget  │  │ Metrics  │ │
│  │  Engine  │  │ Manager  │  │ Tracker  │  │Collector │ │
│  └─────┬────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘ │
│        │             │             │              │       │
│  ┌─────┴─────────────┴─────────────┴──────────────┴────┐ │
│  │                 Rate Limiters                        │ │
│  └──────────────────────┬──────────────────────────────┘ │
│                         │                                │
│  ┌──────────────────────┴──────────────────────────────┐ │
│  │               Provider Pool                          │ │
│  │  ┌────────┐ ┌──────────┐ ┌────────┐ ┌──────────┐   │ │
│  │  │ OpenAI │ │ Anthropic │ │ Gemini │ │ Together │   │ │
│  │  └────────┘ └──────────┘ └────────┘ └──────────┘   │ │
│  └─────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────┘
```

## Quick Start

### Installation

```bash
pip install llm-router

# With Redis support
pip install "llm-router[redis]"

# Development install
pip install -e ".[redis,dev]"
```

### Basic Usage

```python
import asyncio
from llm_router import LLMRouter, RouterConfig, ProviderConfig

async def main():
    config = RouterConfig(
        providers=[
            ProviderConfig(
                name="openai",
                api_key="sk-...",  # Or set OPENAI_API_KEY env var
                models=["gpt-3.5-turbo"],
            ),
        ],
        strategy="latency",
    )

    async with LLMRouter(config=config) as router:
        response = await router.complete(
            messages=[{"role": "user", "content": "Hello!"}],
            model="gpt-3.5-turbo",
        )
        print(f"Response: {response.content}")
        print(f"Provider: {response.provider}")
        print(f"Latency: {response.latency_ms:.2f}ms")
        print(f"Cost: ${response.cost_usd:.6f}")

asyncio.run(main())
```

### YAML Configuration

```yaml
# config.yaml
providers:
  - name: openai
    api_key: ""  # Or set OPENAI_API_KEY
    models: [gpt-4, gpt-3.5-turbo]
    cost_per_input_token: 0.01
    cost_per_output_token: 0.03
    priority: 1

strategy: latency

cache:
  enabled: true
  backend: memory
  default_ttl_seconds: 300

budget:
  daily_budget_usd: 50.0
```

```python
router = LLMRouter(config_path="config.yaml")
```

## Routing Strategies

| Strategy | Description |
|----------|-------------|
| `latency` | Routes to the provider with the lowest historical response time |
| `cost` | Routes to the cheapest provider based on per-token pricing |
| `priority_failover` | Routes to the highest-priority provider; fails over on errors |
| `round_robin` | Distributes requests evenly across available providers |
| `weighted_random` | Random selection weighted by each provider's configured weight |

### Advanced Routing

```python
from llm_router import LLMRouter, RouterConfig, ProviderConfig

config = RouterConfig(
    providers=[
        ProviderConfig(name="openai",    priority=1, weight=3.0, ...),
        ProviderConfig(name="anthropic", priority=2, weight=2.0, ...),
        ProviderConfig(name="gemini",    priority=3, weight=1.0, ...),
    ],
    strategy="priority_failover",
)

# Switch strategies at runtime
router.config.strategy = "cost"
```

## Configuration Reference

See the full [Configuration Guide](docs/configuration.md) for all options.

| Environment Variable | Description |
|---------------------|-------------|
| `OPENAI_API_KEY` | OpenAI API key |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `GEMINI_API_KEY` | Google Gemini API key |
| `TOGETHER_API_KEY` | Together AI API key |

## API Reference

See the [API Reference](docs/api_reference.md) for complete documentation.

## Contributing

Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT License — see [LICENSE](LICENSE) for details.
