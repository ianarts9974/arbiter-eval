"""Pydantic v2 schemas and YAML loaders for ArbiterEval."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ProviderConfig(BaseModel):
    """Configuration for an LLM provider endpoint."""

    type: Literal["mock", "openai_compat", "ollama"] = "mock"
    model: str = "mock-pro"
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    timeout_s: float = Field(default=60.0, gt=0.0)
    seed: int | None = 42
    extra_headers: dict[str, str] = Field(default_factory=dict)


class RubricCriterion(BaseModel):
    """A single weighted criterion in an evaluation rubric."""

    name: str
    description: str
    weight: float = Field(default=1.0, gt=0.0)
    scale: tuple[int, int] = (1, 5)

    @field_validator("scale")
    @classmethod
    def _validate_scale(cls, value: tuple[int, int]) -> tuple[int, int]:
        low, high = value
        if high <= low:
            raise ValueError(f"Rubric scale upper bound ({high}) must exceed lower bound ({low}).")
        return value


class RubricConfig(BaseModel):
    """Weighted multi-criteria evaluation rubric."""

    name: str = "default-rubric"
    description: str = ""
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    judge_provider: ProviderConfig | None = None
    criteria: list[RubricCriterion] = Field(min_length=1)


class AssertionConfig(BaseModel):
    """Deterministic assertion rule attached to a test case."""

    type: Literal[
        "exact_match",
        "contains",
        "regex",
        "json_schema",
        "max_latency_ms",
        "max_cost_usd",
    ]
    value: Any = None
    case_sensitive: bool = False
    negate: bool = False
    weight: float = Field(default=1.0, gt=0.0)


class TestCaseConfig(BaseModel):
    """Individual evaluation test case."""

    __test__ = False

    id: str
    prompt: str
    system_prompt: str | None = None
    expected: Any = None
    context: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    assertions: list[AssertionConfig] = Field(default_factory=list)
    rubric_override: RubricConfig | None = None


class RegressionThresholds(BaseModel):
    """CI/CD regression gating thresholds."""

    min_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    min_weighted_score: float = Field(default=0.0, ge=0.0, le=1.0)
    max_pass_rate_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_score_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_p95_latency_ms: float | None = Field(default=None, gt=0.0)
    max_total_cost_usd: float | None = Field(default=None, ge=0.0)


class EvalSuiteConfig(BaseModel):
    """Top-level YAML evaluation suite definition."""

    name: str
    description: str = ""
    version: str = "1.0"
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    system_prompt: str | None = None
    concurrency: int = Field(default=4, ge=1, le=64)
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_backoff_s: float = Field(default=0.5, ge=0.0)
    rubric: RubricConfig | str | None = None
    thresholds: RegressionThresholds = Field(default_factory=RegressionThresholds)
    cases: list[TestCaseConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_case_ids(self) -> EvalSuiteConfig:
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Duplicate test case id: {case.id!r}")
            seen.add(case.id)
        return self


class ArenaPromptConfig(BaseModel):
    """Prompt entry for a pairwise model tournament."""

    id: str
    prompt: str
    system_prompt: str | None = None
    category: str = "general"
    reference: str | None = None


class ArenaConfig(BaseModel):
    """Pairwise tournament specification."""

    name: str
    description: str = ""
    scheduling: Literal["round_robin", "swiss"] = "round_robin"
    swiss_rounds: int = Field(default=3, ge=1, le=20)
    bootstrap_samples: int = Field(default=1000, ge=100, le=10000)
    concurrency: int = Field(default=4, ge=1, le=64)
    seed: int = 42
    models: list[ProviderConfig] = Field(min_length=2)
    judge: ProviderConfig = Field(
        default_factory=lambda: ProviderConfig(type="mock", model="mock-pro")
    )
    rubric: RubricConfig | str | None = None
    prompts: list[ArenaPromptConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_models(self) -> ArenaConfig:
        names = [m.model for m in self.models]
        if len(set(names)) != len(names):
            raise ValueError("Arena model names must be unique.")
        return self


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}.")
    return raw


def load_rubric(path: str | Path) -> RubricConfig:
    """Load and validate a rubric YAML file."""
    file_path = Path(path)
    data = _read_yaml_mapping(file_path)
    return RubricConfig.model_validate(data)


def _resolve_rubric_ref(
    rubric_field: RubricConfig | str | None,
    base_dir: Path,
) -> RubricConfig | None:
    if rubric_field is None or isinstance(rubric_field, RubricConfig):
        return rubric_field
    candidate = Path(rubric_field)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return load_rubric(candidate)


def load_eval_suite(path: str | Path) -> EvalSuiteConfig:
    """Load and validate an evaluation suite YAML file, resolving rubric references."""
    file_path = Path(path).resolve()
    data = _read_yaml_mapping(file_path)
    suite = EvalSuiteConfig.model_validate(data)
    if isinstance(suite.rubric, str):
        suite.rubric = _resolve_rubric_ref(suite.rubric, file_path.parent)
    return suite


def load_arena_config(path: str | Path) -> ArenaConfig:
    """Load and validate an arena tournament YAML file."""
    file_path = Path(path).resolve()
    data = _read_yaml_mapping(file_path)
    arena = ArenaConfig.model_validate(data)
    if isinstance(arena.rubric, str):
        arena.rubric = _resolve_rubric_ref(arena.rubric, file_path.parent)
    return arena
