from llm_router.providers.base import BaseProvider
from llm_router.providers.openai_provider import OpenAIProvider
from llm_router.providers.anthropic_provider import AnthropicProvider
from llm_router.providers.gemini_provider import GeminiProvider
from llm_router.providers.together_provider import TogetherProvider

__all__ = [
    "BaseProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "TogetherProvider",
]

PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
    "together": TogetherProvider,
}


def get_provider_class(name: str) -> type[BaseProvider]:
    cls = PROVIDER_REGISTRY.get(name.lower())
    if cls is None:
        msg = f"Unknown provider: {name}. Available: {list(PROVIDER_REGISTRY.keys())}"
        raise ValueError(msg)
    return cls
