class LLMRouterError(Exception):
    """Base exception for all llm-router errors."""


class ConfigurationError(LLMRouterError):
    """Raised when there is a configuration error."""


class ProviderError(LLMRouterError):
    """Raised when a provider returns an error response."""

    def __init__(self, provider: str, status_code: int | None = None, message: str = "") -> None:
        self.provider = provider
        self.status_code = status_code
        self.message = message or f"Provider '{provider}' returned an error"
        super().__init__(self.message)


class RateLimitError(ProviderError):
    """Raised when a provider rate limit is exceeded."""

    def __init__(self, provider: str, retry_after: float | None = None) -> None:
        self.retry_after = retry_after
        message = f"Rate limit exceeded for provider '{provider}'"
        if retry_after:
            message += f", retry after {retry_after}s"
        super().__init__(provider=provider, status_code=429, message=message)


class QuotaExceededError(ProviderError):
    """Raised when a provider quota or budget is exceeded."""

    def __init__(self, provider: str, limit_type: str = "quota") -> None:
        self.limit_type = limit_type
        message = f"{limit_type.capitalize()} exceeded for provider '{provider}'"
        super().__init__(provider=provider, status_code=402, message=message)


class CacheError(LLMRouterError):
    """Raised when there is a cache operation error."""


class NoProviderAvailableError(LLMRouterError):
    """Raised when no provider is available to handle the request."""
