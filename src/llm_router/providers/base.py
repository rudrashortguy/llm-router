from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx

from llm_router.config import ProviderConfig
from llm_router.provider import LLMRequest, ProviderResponse, TokenUsage


class BaseProvider(ABC):
    """Abstract base class for LLM provider implementations."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._client: httpx.AsyncClient | None = None

    @property
    @abstractmethod
    def provider_name(self) -> str:
        ...

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.config.timeout_seconds),
                headers=self._build_headers(),
            )
        return self._client

    @abstractmethod
    def _build_headers(self) -> dict[str, str]:
        ...

    @abstractmethod
    def _build_request_payload(self, request: LLMRequest) -> dict[str, Any]:
        ...

    @abstractmethod
    def _parse_response(self, raw: dict[str, Any], request: LLMRequest) -> ProviderResponse:
        ...

    async def complete(self, request: LLMRequest) -> ProviderResponse:
        payload = self._build_request_payload(request)
        resp = await self.client.post(
            self._get_api_url(),
            json=payload,
        )
        if resp.status_code >= 400:
            await self._handle_error(resp)
        data = resp.json()
        response = self._parse_response(data, request)
        response.provider = self.provider_name
        return response

    @abstractmethod
    def _get_api_url(self) -> str:
        ...

    async def _handle_error(self, response: httpx.Response) -> None:
        from llm_router.exceptions import ProviderError, RateLimitError

        body = response.text
        if response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            raise RateLimitError(
                provider=self.provider_name,
                retry_after=float(retry_after) if retry_after else None,
            )
        raise ProviderError(
            provider=self.provider_name,
            status_code=response.status_code,
            message=f"HTTP {response.status_code}: {body}",
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _count_tokens(self, text: str) -> int:
        return len(text.split())

    def _calculate_usage(self, request: LLMRequest, response_text: str) -> TokenUsage:
        prompt_tokens = sum(self._count_tokens(m["content"]) for m in request.messages)
        completion_tokens = self._count_tokens(response_text)
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
