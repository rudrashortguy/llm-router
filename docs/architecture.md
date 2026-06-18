# Architecture

## Overview

llm-router is a Multi-Provider LLM Gateway that provides intelligent routing, automatic failover, response caching, cost tracking, and rate limiting across multiple LLM providers.

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      Client Apps                         │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│                    LLMRouter (Gateway)                    │
│                                                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐ │
│  │ Strategy │  │  Cache   │  │  Budget  │  │ Metrics │ │
│  │  Engine  │  │ Manager  │  │ Tracker  │  │Collector│ │
│  └─────┬────┘  └────┬─────┘  └────┬─────┘  └────┬────┘ │
│        │             │             │              │      │
│  ┌─────┴─────────────┴─────────────┴──────────────┴───┐ │
│  │                 Rate Limiters                       │ │
│  └─────────────────────┬──────────────────────────────┘ │
│                        │                                │
│  ┌─────────────────────┴──────────────────────────────┐ │
│  │              Provider Pool                         │ │
│  │  ┌────────┐ ┌──────────┐ ┌────────┐ ┌──────────┐  │ │
│  │  │ OpenAI │ │ Anthropic │ │ Gemini │ │ Together │  │ │
│  │  └────────┘ └──────────┘ └────────┘ └──────────┘  │ │
│  └────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

## Core Components

### 1. LLMRouter (Gateway)
The central orchestrator that handles request routing, failover, and provider management.

### 2. Strategy Engine
Selects the optimal provider based on the configured routing strategy:
- **Latency**: Routes to the provider with the lowest historical latency
- **Cost**: Routes to the cheapest provider
- **Priority Failover**: Routes to the highest-priority provider, falls back on failure
- **Round Robin**: Distributes requests evenly across providers
- **Weighted Random**: Random selection weighted by provider configuration

### 3. Cache Manager
Stores responses to avoid redundant API calls. Supports:
- In-memory cache with LRU eviction
- Redis backend for distributed caching

### 4. Budget Tracker
Monitors and enforces cost budgets at daily and monthly intervals.

### 5. Rate Limiters
Token-bucket rate limiters per provider for both request count and token usage.

### 6. Metrics Collector
Prometheus-based metrics for observability.

### 7. Logger
Structured JSON logging with request IDs for tracing.

## Request Flow

1. Client sends a request with messages and model
2. Cache is checked for a matching response
3. Strategy engine selects the best provider
4. Rate limiter validates the request
5. Budget tracker checks cost limits
6. Provider executes the LLM request
7. Response is cached, metrics recorded, and returned to client
8. On failure, automatic failover to the next provider
