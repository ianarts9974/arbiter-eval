"""Deterministic assertion scorers: exact_match, contains, regex, json_schema, latency, cost."""

from __future__ import annotations

import json
import re
from typing import Any

import jsonschema

from arbiter_eval.config import AssertionConfig, TestCaseConfig
from arbiter_eval.providers.base import ProviderResponse
from arbiter_eval.scorers.base import ScorerResult, get_scorer, register_scorer


def extract_json_payload(text: str) -> Any:
    """Extract and parse JSON from raw text or fenced markdown code blocks."""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if fence:
        stripped = fence.group(1).strip()
    return json.loads(stripped)


def _apply_negate(passed: bool, negate: bool) -> bool:
    return (not passed) if negate else passed


@register_scorer("exact_match")
def score_exact_match(
    assertion: AssertionConfig,
    response: ProviderResponse,
    case: TestCaseConfig,
) -> ScorerResult:
    """Check whether response matches expected text exactly."""
    target = assertion.value if assertion.value is not None else case.expected
    if target is None:
        return ScorerResult(
            name="exact_match",
            passed=False,
            score=0.0,
            weight=assertion.weight,
            details="No expected value configured for exact_match.",
        )

    actual_s = response.text.strip()
    target_s = str(target).strip()
    if not assertion.case_sensitive:
        matched = actual_s.lower() == target_s.lower()
    else:
        matched = actual_s == target_s

    passed = _apply_negate(matched, assertion.negate)
    return ScorerResult(
        name="exact_match",
        passed=passed,
        score=1.0 if passed else 0.0,
        weight=assertion.weight,
        details=(
            "Matched expected output."
            if passed
            else f"Expected {target_s!r}, got {actual_s[:120]!r}."
        ),
    )


@register_scorer("contains")
def score_contains(
    assertion: AssertionConfig,
    response: ProviderResponse,
    case: TestCaseConfig,
) -> ScorerResult:
    """Check whether response contains substring(s)."""
    target = assertion.value if assertion.value is not None else case.expected
    if target is None:
        return ScorerResult(
            name="contains",
            passed=False,
            score=0.0,
            weight=assertion.weight,
            details="No target substring configured for contains.",
        )

    needles = [str(item) for item in target] if isinstance(target, list) else [str(target)]
    haystack = response.text if assertion.case_sensitive else response.text.lower()

    matched_items = [
        n for n in needles if (n if assertion.case_sensitive else n.lower()) in haystack
    ]
    all_matched = len(matched_items) == len(needles)
    passed = _apply_negate(all_matched, assertion.negate)
    frac = len(matched_items) / len(needles) if needles else 1.0
    score = (1.0 - frac) if assertion.negate else frac

    return ScorerResult(
        name="contains",
        passed=passed,
        score=1.0 if passed else round(score, 4),
        weight=assertion.weight,
        details=(
            f"Contains {len(matched_items)}/{len(needles)} target token(s)."
            if not assertion.negate
            else f"Negated contains check ({len(matched_items)}/{len(needles)} found)."
        ),
        metadata={"matched": matched_items, "expected": needles},
    )


@register_scorer("regex")
def score_regex(
    assertion: AssertionConfig,
    response: ProviderResponse,
    case: TestCaseConfig,
) -> ScorerResult:
    """Check whether response matches a regular expression."""
    pattern = assertion.value if assertion.value is not None else case.expected
    if not pattern:
        return ScorerResult(
            name="regex",
            passed=False,
            score=0.0,
            weight=assertion.weight,
            details="No regex pattern provided.",
        )

    flags = 0 if assertion.case_sensitive else re.IGNORECASE
    found = re.search(str(pattern), response.text, flags=flags) is not None
    passed = _apply_negate(found, assertion.negate)

    return ScorerResult(
        name="regex",
        passed=passed,
        score=1.0 if passed else 0.0,
        weight=assertion.weight,
        details=(
            f"Regex /{pattern}/ satisfied."
            if passed
            else f"Regex /{pattern}/ did not match response."
        ),
    )


@register_scorer("json_schema")
def score_json_schema(
    assertion: AssertionConfig,
    response: ProviderResponse,
    case: TestCaseConfig,
) -> ScorerResult:
    """Validate that response parses as JSON and conforms to an optional JSON Schema."""
    try:
        parsed = extract_json_payload(response.text)
    except json.JSONDecodeError as exc:
        passed = _apply_negate(False, assertion.negate)
        return ScorerResult(
            name="json_schema",
            passed=passed,
            score=1.0 if passed else 0.0,
            weight=assertion.weight,
            details=f"Invalid JSON payload: {exc.msg}",
        )

    schema = assertion.value if isinstance(assertion.value, dict) else None
    if schema:
        try:
            jsonschema.validate(instance=parsed, schema=schema)
        except jsonschema.ValidationError as exc:
            passed = _apply_negate(False, assertion.negate)
            return ScorerResult(
                name="json_schema",
                passed=passed,
                score=1.0 if passed else 0.0,
                weight=assertion.weight,
                details=f"JSON schema validation failed: {exc.message}",
            )

    passed = _apply_negate(True, assertion.negate)
    return ScorerResult(
        name="json_schema",
        passed=passed,
        score=1.0 if passed else 0.0,
        weight=assertion.weight,
        details="Valid JSON matching schema." if schema else "Valid JSON payload.",
    )


@register_scorer("max_latency_ms")
def score_max_latency_ms(
    assertion: AssertionConfig,
    response: ProviderResponse,
    case: TestCaseConfig,
) -> ScorerResult:
    """Verify response latency stays below configured millisecond threshold."""
    if assertion.value is None:
        return ScorerResult(
            name="max_latency_ms",
            passed=False,
            score=0.0,
            weight=assertion.weight,
            details="No max_latency_ms limit specified.",
        )

    limit = float(assertion.value)
    passed = response.latency_ms <= limit
    if assertion.negate:
        passed = not passed

    return ScorerResult(
        name="max_latency_ms",
        passed=passed,
        score=1.0 if passed else max(0.0, round(limit / max(response.latency_ms, 1.0), 4)),
        weight=assertion.weight,
        details=f"Latency {response.latency_ms:.1f}ms vs limit {limit:.1f}ms.",
    )


@register_scorer("max_cost_usd")
def score_max_cost_usd(
    assertion: AssertionConfig,
    response: ProviderResponse,
    case: TestCaseConfig,
) -> ScorerResult:
    """Verify request cost stays below configured USD threshold."""
    if assertion.value is None:
        return ScorerResult(
            name="max_cost_usd",
            passed=False,
            score=0.0,
            weight=assertion.weight,
            details="No max_cost_usd limit specified.",
        )

    limit = float(assertion.value)
    passed = response.cost_usd <= limit
    if assertion.negate:
        passed = not passed

    return ScorerResult(
        name="max_cost_usd",
        passed=passed,
        score=1.0 if passed else 0.0,
        weight=assertion.weight,
        details=f"Cost ${response.cost_usd:.6f} vs limit ${limit:.6f}.",
    )


def run_assertion(
    assertion: AssertionConfig,
    response: ProviderResponse,
    case: TestCaseConfig,
) -> ScorerResult:
    """Execute a registered deterministic scorer for the given assertion."""
    scorer = get_scorer(assertion.type)
    return scorer(assertion, response, case)
