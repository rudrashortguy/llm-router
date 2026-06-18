from __future__ import annotations

import pytest

from llm_router.config import ProviderConfig
from llm_router.provider import LLMRequest
from llm_router.providers import PROVIDER_REGISTRY, get_provider_class
from llm_router.providers.anthropic_provider import AnthropicProvider
from llm_router.providers.base import BaseProvider
from llm_router.providers.gemini_provider import GeminiProvider
from llm_router.providers.openai_provider import OpenAIProvider
from llm_router.providers.together_provider import TogetherProvider


class TestProviderRegistry:
    def test_get_provider_class_openai(self) -> None:
        cls = get_provider_class("openai")
        assert cls is OpenAIProvider

    def test_get_provider_class_anthropic(self) -> None:
        cls = get_provider_class("anthropic")
        assert cls is AnthropicProvider

    def test_get_provider_class_gemini(self) -> None:
        cls = get_provider_class("gemini")
        assert cls is GeminiProvider

    def test_get_provider_class_together(self) -> None:
        cls = get_provider_class("together")
        assert cls is TogetherProvider

    def test_get_provider_class_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider_class("nonexistent")

    def test_all_providers_in_registry(self) -> None:
        assert "openai" in PROVIDER_REGISTRY
        assert "anthropic" in PROVIDER_REGISTRY
        assert "gemini" in PROVIDER_REGISTRY
        assert "together" in PROVIDER_REGISTRY
        assert len(PROVIDER_REGISTRY) == 4


class TestBaseProvider:
    def test_abstract_class_cannot_instantiate(self) -> None:
        with pytest.raises(TypeError):
            BaseProvider(ProviderConfig(name="test"))  # type: ignore[abstract]


class TestOpenAIProvider:
    @pytest.fixture
    def provider(self) -> OpenAIProvider:
        config = ProviderConfig(name="openai", api_key="test-key")
        return OpenAIProvider(config)

    def test_provider_name(self, provider: OpenAIProvider) -> None:
        assert provider.provider_name == "openai"

    def test_build_headers(self, provider: OpenAIProvider) -> None:
        headers = provider._build_headers()
        assert headers["Authorization"] == "Bearer test-key"
        assert headers["Content-Type"] == "application/json"

    def test_build_request_payload(self, provider: OpenAIProvider) -> None:
        request = LLMRequest(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.5,
            max_tokens=100,
            stop=["stop"],
        )
        payload = provider._build_request_payload(request)
        assert payload["model"] == "gpt-3.5-turbo"
        assert payload["messages"] == [{"role": "user", "content": "hello"}]
        assert payload["temperature"] == 0.5
        assert payload["max_tokens"] == 100
        assert payload["stop"] == ["stop"]

    def test_parse_response(self, provider: OpenAIProvider) -> None:
        raw = {
            "choices": [{"message": {"content": "Hello world"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "model": "gpt-3.5-turbo",
        }
        request = LLMRequest(model="gpt-3.5-turbo", messages=[{"role": "user", "content": "hi"}])
        response = provider._parse_response(raw, request)
        assert response.content == "Hello world"
        assert response.finish_reason == "stop"
        assert response.usage.prompt_tokens == 5
        assert response.usage.completion_tokens == 3
        assert response.provider == "openai"


class TestAnthropicProvider:
    @pytest.fixture
    def provider(self) -> AnthropicProvider:
        config = ProviderConfig(name="anthropic", api_key="test-key")
        return AnthropicProvider(config)

    def test_provider_name(self, provider: AnthropicProvider) -> None:
        assert provider.provider_name == "anthropic"

    def test_build_headers(self, provider: AnthropicProvider) -> None:
        headers = provider._build_headers()
        assert headers["x-api-key"] == "test-key"
        assert headers["anthropic-version"] == "2023-06-01"

    def test_build_request_payload_with_system(self, provider: AnthropicProvider) -> None:
        request = LLMRequest(
            model="claude-3-haiku",
            messages=[
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
            ],
        )
        payload = provider._build_request_payload(request)
        assert payload["system"] == "You are helpful"
        assert len(payload["messages"]) == 1
        assert payload["messages"][0]["role"] == "user"

    def test_build_request_payload_no_system(self, provider: AnthropicProvider) -> None:
        request = LLMRequest(
            model="claude-3-haiku",
            messages=[{"role": "user", "content": "Hello"}],
        )
        payload = provider._build_request_payload(request)
        assert "system" not in payload
        assert len(payload["messages"]) == 1

    def test_parse_response(self, provider: AnthropicProvider) -> None:
        raw = {
            "content": [{"type": "text", "text": "Hello back"}],
            "usage": {"input_tokens": 4, "output_tokens": 2},
            "model": "claude-3-haiku",
            "stop_reason": "end_turn",
        }
        request = LLMRequest(model="claude-3-haiku", messages=[{"role": "user", "content": "hi"}])
        response = provider._parse_response(raw, request)
        assert response.content == "Hello back"
        assert response.finish_reason == "end_turn"
        assert response.usage.prompt_tokens == 4
        assert response.usage.completion_tokens == 2


class TestGeminiProvider:
    @pytest.fixture
    def provider(self) -> GeminiProvider:
        config = ProviderConfig(name="gemini", api_key="test-key", models=["gemini-pro"])
        return GeminiProvider(config)

    def test_provider_name(self, provider: GeminiProvider) -> None:
        assert provider.provider_name == "gemini"

    def test_build_headers(self, provider: GeminiProvider) -> None:
        headers = provider._build_headers()
        assert headers["Content-Type"] == "application/json"
        assert "Authorization" not in headers

    def test_build_request_payload(self, provider: GeminiProvider) -> None:
        request = LLMRequest(
            model="gemini-pro",
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.3,
        )
        payload = provider._build_request_payload(request)
        assert "contents" in payload
        assert payload["contents"][0]["parts"][0]["text"] == "Hello"
        assert payload["generationConfig"]["temperature"] == 0.3

    def test_parse_response(self, provider: GeminiProvider) -> None:
        raw = {
            "candidates": [{
                "content": {"parts": [{"text": "Hello from Gemini"}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {
                "promptTokenCount": 3,
                "candidatesTokenCount": 4,
                "totalTokenCount": 7,
            },
        }
        request = LLMRequest(model="gemini-pro", messages=[{"role": "user", "content": "hi"}])
        response = provider._parse_response(raw, request)
        assert response.content == "Hello from Gemini"
        assert response.finish_reason == "stop"
        assert response.usage.prompt_tokens == 3
        assert response.usage.completion_tokens == 4


class TestTogetherProvider:
    @pytest.fixture
    def provider(self) -> TogetherProvider:
        config = ProviderConfig(name="together", api_key="test-key")
        return TogetherProvider(config)

    def test_provider_name(self, provider: TogetherProvider) -> None:
        assert provider.provider_name == "together"

    def test_build_headers(self, provider: TogetherProvider) -> None:
        headers = provider._build_headers()
        assert headers["Authorization"] == "Bearer test-key"

    def test_build_request_payload(self, provider: TogetherProvider) -> None:
        request = LLMRequest(
            model="mistral-7b",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.8,
        )
        payload = provider._build_request_payload(request)
        assert payload["model"] == "mistral-7b"
        assert payload["temperature"] == 0.8

    def test_parse_response(self, provider: TogetherProvider) -> None:
        raw = {
            "choices": [{"message": {"content": "Together response"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
            "model": "mistral-7b",
        }
        request = LLMRequest(model="mistral-7b", messages=[{"role": "user", "content": "hi"}])
        response = provider._parse_response(raw, request)
        assert response.content == "Together response"
        assert response.usage.prompt_tokens == 2
        assert response.usage.completion_tokens == 4
