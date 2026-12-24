"""Weighted multi-criteria rubric scorer supporting LLM-as-a-Judge and offline mock judging."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from arbiter_eval.config import ProviderConfig, RubricConfig, TestCaseConfig
from arbiter_eval.providers import Provider, ProviderResponse, create_provider
from arbiter_eval.providers import ProviderConfig as PConfig
from arbiter_eval.scorers.deterministic import extract_json_payload


class CriterionScore(BaseModel):
    """Score and rationale for a single rubric criterion."""

    criterion: str
    score: float
    min_score: int
    max_score: int
    normalized_score: float
    weight: float
    rationale: str


class RubricResult(BaseModel):
    """Aggregate weighted rubric evaluation output."""

    passed: bool
    weighted_score: float
    criteria_scores: list[CriterionScore]
    judge_model: str
    summary: str


def build_rubric_judge_prompt(
    rubric: RubricConfig,
    case: TestCaseConfig,
    response: ProviderResponse,
) -> str:
    """Build a structured JSON prompt for an LLM judge."""
    criteria_spec = [
        {
            "name": c.name,
            "description": c.description,
            "weight": c.weight,
            "scale": list(c.scale),
        }
        for c in rubric.criteria
    ]
    expected_block = (
        f"\n<EXPECTED_REFERENCE>\n{case.expected}\n</EXPECTED_REFERENCE>"
        if case.expected
        else ""
    )
    return (
        "[ARBITER_RUBRIC_JUDGE]\n"
        "You are an impartial, strict AI evaluation judge. Score the candidate response "
        "on each criterion within its specified integer scale and return ONLY valid JSON.\n\n"
        f"<RUBRIC_NAME>{rubric.name}</RUBRIC_NAME>\n"
        f"<ORIGINAL_PROMPT>\n{case.prompt}\n</ORIGINAL_PROMPT>"
        f"{expected_block}\n"
        f"<CANDIDATE_RESPONSE>\n{response.text}\n</CANDIDATE_RESPONSE>\n"
        f"<CRITERIA_JSON>\n{json.dumps(criteria_spec, indent=2)}\n</CRITERIA_JSON>\n\n"
        "Return strict JSON matching:\n"
        '{"criteria": {"<criterion_name>": {"score": <int>, "rationale": "<short reason>"}}, '
        '"summary": "<one sentence verdict>"}'
    )


class RubricScorer:
    """Evaluates responses against a weighted multi-criteria rubric."""

    def __init__(
        self,
        rubric: RubricConfig,
        judge_provider: Provider | None = None,
    ) -> None:
        self.rubric = rubric
        self._owns_provider = judge_provider is None
        if judge_provider is not None:
            self.judge_provider = judge_provider
        else:
            cfg = rubric.judge_provider or PConfig(type="mock", model="mock-pro")
            self.judge_provider = create_provider(cfg)

    async def aclose(self) -> None:
        if self._owns_provider:
            await self.judge_provider.aclose()

    async def score(
        self,
        case: TestCaseConfig,
        response: ProviderResponse,
    ) -> RubricResult:
        """Score a candidate response using the configured rubric and judge provider."""
        judge_prompt = build_rubric_judge_prompt(self.rubric, case, response)
        judge_resp = await self.judge_provider.generate(
            prompt=judge_prompt,
            system_prompt="Return only valid JSON adhering to the requested schema.",
        )

        parsed = self._parse_judge_output(judge_resp.text)
        criteria_map = parsed.get("criteria", {})

        criteria_scores: list[CriterionScore] = []
        total_weight = 0.0
        weighted_sum = 0.0

        for criterion in self.rubric.criteria:
            low, high = criterion.scale
            entry: dict[str, Any] = criteria_map.get(criterion.name, {})
            raw_val = float(entry.get("score", low))
            clamped = max(float(low), min(float(high), raw_val))
            normalized = (clamped - low) / (high - low)
            rationale = str(
                entry.get("rationale") or f"Scored {clamped}/{high} for {criterion.name}."
            )

            criteria_scores.append(
                CriterionScore(
                    criterion=criterion.name,
                    score=round(clamped, 3),
                    min_score=low,
                    max_score=high,
                    normalized_score=round(normalized, 4),
                    weight=criterion.weight,
                    rationale=rationale,
                )
            )
            weighted_sum += normalized * criterion.weight
            total_weight += criterion.weight

        weighted_score = round(weighted_sum / total_weight, 4) if total_weight > 0 else 0.0
        passed = weighted_score >= self.rubric.pass_threshold
        summary = str(parsed.get("summary") or f"Weighted rubric score {weighted_score:.2f}.")

        return RubricResult(
            passed=passed,
            weighted_score=weighted_score,
            criteria_scores=criteria_scores,
            judge_model=judge_resp.model,
            summary=summary,
        )

    def _parse_judge_output(self, raw_text: str) -> dict[str, Any]:
        try:
            data = extract_json_payload(raw_text)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

        # Fallback if a real judge returned malformed JSON
        fallback_criteria = {
            c.name: {
                "score": c.scale[0],
                "rationale": "Judge returned unparseable JSON; defaulted to minimum score.",
            }
            for c in self.rubric.criteria
        }
        return {
            "criteria": fallback_criteria,
            "summary": "Judge output could not be parsed as valid JSON.",
        }


__all__ = ["CriterionScore", "ProviderConfig", "RubricResult", "RubricScorer"]
