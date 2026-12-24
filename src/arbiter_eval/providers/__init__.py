"""LLM provider registry and factory."""

from __future__ import annotations

from arbiter_eval.config import ProviderConfig
from arbiter_eval.providers.base import Provider, ProviderError, ProviderResponse
from arbiter_eval.providers.mock import MockProvider
from arbiter_eval.providers.ollama import OllamaProvider
from arbiter_eval.providers.openai_compat import OpenAICompatProvider


def create_provider(config: ProviderConfig) -> Provider:
    """Instantiate a provider implementation from configuration."""
    if config.type == "mock":
        return MockProvider(config)
    if config.type == "openai_compat":
        return OpenAICompatProvider(config)
    if config.type == "ollama":
        return OllamaProvider(config)
    raise ValueError(f"Unsupported provider type: {config.type!r}")


__all__ = [
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatProvider",
    "Provider",
    "ProviderError",
    "ProviderResponse",
    "create_provider",
]
