"""Base async LLM provider interface and response models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from arbiter_eval.config import ProviderConfig


class ProviderResponse(BaseModel):
    """Standardized response returned by any LLM provider."""

    text: str
    model: str
    provider_type: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    raw: dict[str, Any] = Field(default_factory=dict)


class ProviderError(Exception):
    """Error raised when a provider request fails."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class Provider(ABC):
    """Abstract async interface for LLM providers."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        """Generate a completion for the given prompt."""

    async def aclose(self) -> None:
        """Release underlying HTTP clients or resources."""
        return None
