"""Local Ollama async provider adapter."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from arbiter_eval.config import ProviderConfig
from arbiter_eval.providers.base import Provider, ProviderError, ProviderResponse


class OllamaProvider(Provider):
    """Async httpx adapter for local Ollama /api/chat endpoints."""

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.base_url = (
            config.base_url
            or os.getenv("OLLAMA_BASE_URL")
            or "http://localhost:11434"
        ).rstrip("/")
        self._client = httpx.AsyncClient(timeout=config.timeout_s)

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "num_predict": self.config.max_tokens,
        }
        if self.config.seed is not None:
            options["seed"] = self.config.seed

        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }

        start = time.perf_counter()
        try:
            resp = await self._client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama connection error: {exc}", retryable=True) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code >= 500:
            raise ProviderError(
                f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=True,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=False,
            )

        data = resp.json()
        text = data.get("message", {}).get("content", "") or ""
        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))

        return ProviderResponse(
            text=text,
            model=data.get("model", self.config.model),
            provider_type="ollama",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=0.0,
            raw=data,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
