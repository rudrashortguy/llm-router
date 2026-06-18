from __future__ import annotations

from typing import Any

from llm_router.provider import LLMRequest, ProviderResponse
from llm_router.providers.base import BaseProvider


class GeminiProvider(BaseProvider):
    """Provider implementation for Google Gemini."""

    @property
    def provider_name(self) -> str:
        return "gemini"

    def _get_api_url(self) -> str:
        base = self.config.api_base or "https://generativelanguage.googleapis.com/v1beta"
        key = self.config.api_key
        return f"{base}/models/{self._model_name()}:generateContent?key={key}"

    def _model_name(self) -> str:
        return self.config.models[0] if self.config.models else "gemini-pro"

    def _build_headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json"}

    def _build_request_payload(self, request: LLMRequest) -> dict[str, Any]:
        contents = []
        for m in request.messages:
            role = "user" if m["role"] in ("user", "system") else "model"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
                "topP": request.top_p,
            },
        }
        if request.stop:
            payload["generationConfig"]["stopSequences"] = request.stop
        return payload

    def _parse_response(self, raw: dict[str, Any], request: LLMRequest) -> ProviderResponse:
        content = ""
        candidates = raw.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            content = "".join(p.get("text", "") for p in parts)
        usage_data = raw.get("usageMetadata", {})
        usage = self._calculate_usage(request, content)
        usage.prompt_tokens = usage_data.get("promptTokenCount", usage.prompt_tokens)
        usage.completion_tokens = usage_data.get("candidatesTokenCount", usage.completion_tokens)
        usage.total_tokens = usage_data.get("totalTokenCount", usage.total_tokens)
        finish_reason = "stop"
        if candidates:
            fr = candidates[0].get("finishReason", "STOP")
            finish_reason = fr.lower() if fr else "stop"
        cost = (
            usage.prompt_tokens * self.config.cost_per_input_token
            + usage.completion_tokens * self.config.cost_per_output_token
        ) / 1000
        return ProviderResponse(
            content=content,
            model=request.model,
            provider=self.provider_name,
            usage=usage,
            request_id=request.request_id,
            cost_usd=cost,
            finish_reason=finish_reason,
            raw_response=raw,
        )
