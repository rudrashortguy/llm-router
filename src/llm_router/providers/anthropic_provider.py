from __future__ import annotations

from typing import Any

from llm_router.provider import LLMRequest, ProviderResponse
from llm_router.providers.base import BaseProvider


class AnthropicProvider(BaseProvider):
    """Provider implementation for Anthropic Claude."""

    @property
    def provider_name(self) -> str:
        return "anthropic"

    def _get_api_url(self) -> str:
        base = self.config.api_base or "https://api.anthropic.com/v1"
        return f"{base}/messages"

    def _build_headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    def _build_request_payload(self, request: LLMRequest) -> dict[str, Any]:
        system = None
        messages = []
        for m in request.messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                messages.append(m)
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        if system:
            payload["system"] = system
        if request.stop:
            payload["stop_sequences"] = request.stop
        return payload

    def _parse_response(self, raw: dict[str, Any], request: LLMRequest) -> ProviderResponse:
        content_blocks = raw.get("content", [])
        content = ""
        for block in content_blocks:
            if block.get("type") == "text":
                content += block.get("text", "")
        usage_data = raw.get("usage", {})
        usage = self._calculate_usage(request, content)
        usage.prompt_tokens = usage_data.get("input_tokens", usage.prompt_tokens)
        usage.completion_tokens = usage_data.get("output_tokens", usage.completion_tokens)
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        finish_reason = raw.get("stop_reason", "end_turn")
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
