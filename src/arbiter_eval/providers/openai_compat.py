"""Async OpenAI-compatible HTTP provider (OpenAI, OpenRouter, Groq, vLLM, etc.)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from arbiter_eval.config import ProviderConfig
from arbiter_eval.providers.base import Provider, ProviderError, ProviderResponse

_DEFAULT_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4.1": (0.002, 0.008),
    "gpt-4.1-mini": (0.0004, 0.0016),
    "llama-3.3-70b-versatile": (0.00059, 0.00079),
}


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    for prefix, (in_rate, out_rate) in _DEFAULT_PRICING_PER_1K.items():
        if prefix in model:
            return round(
                (prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate,
                6,
            )
    return round((prompt_tokens / 1000.0) * 0.001 + (completion_tokens / 1000.0) * 0.002, 6)


class OpenAICompatProvider(Provider):
    """Async httpx adapter for OpenAI-compatible /chat/completions endpoints."""

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.base_url = (
            config.base_url
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        api_key_var = config.api_key_env or "OPENAI_API_KEY"
        self.api_key = os.getenv(api_key_var, "")
        self._client = httpx.AsyncClient(timeout=config.timeout_s)

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        if not self.api_key:
            key_var = self.config.api_key_env or "OPENAI_API_KEY"
            raise ProviderError(
                f"Missing API key in environment variable {key_var!r}.",
                retryable=False,
            )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.seed is not None:
            payload["seed"] = self.config.seed

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }

        start = time.perf_counter()
        try:
            resp = await self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"HTTP transport error: {exc}", retryable=True) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code == 429 or resp.status_code >= 500:
            raise ProviderError(
                f"Provider returned HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=True,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                f"Provider returned HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=False,
            )

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("Provider response missing choices array.", retryable=False)

        text = choices[0].get("message", {}).get("content", "") or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))

        return ProviderResponse(
            text=text,
            model=data.get("model", self.config.model),
            provider_type="openai_compat",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=_estimate_cost(self.config.model, prompt_tokens, completion_tokens),
            raw=data,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
