# Changelog

## [1.0.0] - 2026-06-18

### Added
- Initial release of llm-router
- Multi-provider support: OpenAI, Anthropic, Google Gemini, Together AI
- Routing strategies: latency, cost, priority failover, round-robin, weighted random
- Response caching with in-memory and Redis backends
- Cost tracking with daily/monthly budget enforcement
- Token-based and request-based rate limiting
- Prometheus metrics for observability
- Structured JSON logging with request tracing
- Automatic failover and graceful degradation
- Full async/await support
- Comprehensive test suite with 90%+ coverage
