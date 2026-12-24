"""Pluggable scorer registry and shared scorer result models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from arbiter_eval.config import AssertionConfig, TestCaseConfig
from arbiter_eval.providers.base import ProviderResponse


class ScorerResult(BaseModel):
    """Outcome from running a deterministic or rubric scorer."""

    name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(default=1.0, gt=0.0)
    details: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


ScorerFn = Callable[[AssertionConfig, ProviderResponse, TestCaseConfig], ScorerResult]

_SCORER_REGISTRY: dict[str, ScorerFn] = {}


def register_scorer(name: str) -> Callable[[ScorerFn], ScorerFn]:
    """Decorator registering a deterministic assertion scorer by name."""

    def decorator(fn: ScorerFn) -> ScorerFn:
        _SCORER_REGISTRY[name] = fn
        return fn

    return decorator


def get_scorer(name: str) -> ScorerFn:
    """Retrieve a registered scorer function by name."""
    if name not in _SCORER_REGISTRY:
        available = ", ".join(sorted(_SCORER_REGISTRY))
        raise KeyError(f"Unknown scorer {name!r}. Available: {available}")
    return _SCORER_REGISTRY[name]


def list_scorers() -> list[str]:
    """Return all registered deterministic scorer names."""
    return sorted(_SCORER_REGISTRY)
