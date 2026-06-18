from __future__ import annotations

from typing import Any

from llm_router.provider import LLMRequest, ProviderResponse
from llm_router.providers.base import BaseProvider


class TogetherProvider(BaseProvider):
    """Provider implementation for Together AI."""

    @property
    def provider_name(self) -> str:
        return "together"

    def _get_api_url(self) -> str:
        base = self.config.api_base or "https://api.together.xyz/v1"
        return f"{base}/chat/completions"

    def _build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

    def _build_request_payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
        }
        if request.stop:
            payload["stop"] = request.stop
        if request.stream:
            payload["stream"] = True
        return payload

    def _parse_response(self, raw: dict[str, Any], request: LLMRequest) -> ProviderResponse:
        choice = raw["choices"][0]
        content = choice.get("message", {}).get("content", "")
        finish_reason = choice.get("finish_reason", "stop")
        usage_data = raw.get("usage", {})
        usage = self._calculate_usage(request, content)
        usage.prompt_tokens = usage_data.get("prompt_tokens", usage.prompt_tokens)
        usage.completion_tokens = usage_data.get("completion_tokens", usage.completion_tokens)
        usage.total_tokens = usage_data.get("total_tokens", usage.total_tokens)
        cost = (
            usage.prompt_tokens * self.config.cost_per_input_token
            + usage.completion_tokens * self.config.cost_per_output_token
        ) / 1000
        return ProviderResponse(
            content=content,
            model=raw.get("model", request.model),
            provider=self.provider_name,
            usage=usage,
            request_id=request.request_id,
            cost_usd=cost,
            finish_reason=finish_reason,
            raw_response=raw,
        )
