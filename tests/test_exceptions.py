from __future__ import annotations

import pytest

from llm_router.exceptions import (
    CacheError,
    ConfigurationError,
    LLMRouterError,
    NoProviderAvailableError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
)


class TestExceptions:
    def test_base_exception(self):
        with pytest.raises(LLMRouterError):
            raise LLMRouterError("base error")

    def test_configuration_error(self):
        with pytest.raises(ConfigurationError):
            raise ConfigurationError("bad config")

    def test_provider_error(self):
        err = ProviderError(provider="openai", status_code=500)
        assert err.provider == "openai"
        assert err.status_code == 500
        assert "openai" in str(err)

    def test_provider_error_default_message(self):
        err = ProviderError(provider="test")
        assert "test" in err.message

    def test_rate_limit_error(self):
        err = RateLimitError(provider="openai", retry_after=5.0)
        assert err.retry_after == 5.0
        assert err.status_code == 429
        assert "5.0" in str(err)

    def test_rate_limit_error_no_retry(self):
        err = RateLimitError(provider="openai")
        assert err.retry_after is None
        assert "429" in str(err) or "rate" in str(err).lower()

    def test_quota_exceeded_error(self):
        err = QuotaExceededError(provider="openai", limit_type="budget")
        assert err.limit_type == "budget"
        assert err.status_code == 402

    def test_quota_exceeded_default(self):
        err = QuotaExceededError(provider="openai")
        assert err.limit_type == "quota"

    def test_cache_error(self):
        with pytest.raises(CacheError):
            raise CacheError("cache failure")

    def test_no_provider_available(self):
        with pytest.raises(NoProviderAvailableError):
            raise NoProviderAvailableError("all providers down")
