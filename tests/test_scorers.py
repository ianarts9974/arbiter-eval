"""Unit tests for deterministic and weighted rubric scorers."""

from __future__ import annotations

import json

import pytest

from arbiter_eval.config import (
    AssertionConfig,
    ProviderConfig,
    RubricConfig,
    RubricCriterion,
    TestCaseConfig,
)
from arbiter_eval.providers import Provider, ProviderResponse
from arbiter_eval.scorers import (
    RubricScorer,
    list_scorers,
    register_scorer,
    run_assertion,
)
from arbiter_eval.scorers.base import ScorerResult


def _resp(text: str, *, latency_ms: float = 120.0, cost_usd: float = 0.001) -> ProviderResponse:
    return ProviderResponse(
        text=text,
        model="mock-pro",
        provider_type="mock",
        prompt_tokens=15,
        completion_tokens=30,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )


def test_exact_match_and_negate() -> None:
    case = TestCaseConfig(id="c1", prompt="Say yes", expected="YES")
    ok = run_assertion(AssertionConfig(type="exact_match"), _resp(" yes "), case)
    assert ok.passed is True
    assert ok.score == 1.0

    strict = run_assertion(
        AssertionConfig(type="exact_match", case_sensitive=True),
        _resp("yes"),
        case,
    )
    assert strict.passed is False

    negated = run_assertion(
        AssertionConfig(type="exact_match", value="no", negate=True),
        _resp("yes"),
        case,
    )
    assert negated.passed is True


def test_contains_single_and_list() -> None:
    case = TestCaseConfig(id="c2", prompt="Refund policy")
    res = run_assertion(
        AssertionConfig(type="contains", value=["refund", "order"]),
        _resp("We can issue a refund for your order today."),
        case,
    )
    assert res.passed is True
    assert res.score == 1.0

    partial = run_assertion(
        AssertionConfig(type="contains", value=["refund", "missing_token"]),
        _resp("We can issue a refund today."),
        case,
    )
    assert partial.passed is False
    assert partial.score == 0.5


def test_regex_and_json_schema() -> None:
    case = TestCaseConfig(id="c3", prompt="Return JSON")
    rx = run_assertion(
        AssertionConfig(type="regex", value=r"order\s+#\d+"),
        _resp("Order #4412"),
        case,
    )
    assert rx.passed is True

    fenced_json = '```json\n{"intent": "billing", "priority": "high"}\n```'
    schema = {
        "type": "object",
        "required": ["intent", "priority"],
        "properties": {"intent": {"type": "string"}, "priority": {"type": "string"}},
    }
    js_ok = run_assertion(
        AssertionConfig(type="json_schema", value=schema),
        _resp(fenced_json),
        case,
    )
    assert js_ok.passed is True

    js_bad = run_assertion(
        AssertionConfig(type="json_schema", value=schema),
        _resp('{"intent": "billing"}'),
        case,
    )
    assert js_bad.passed is False


def test_latency_and_cost_scorers() -> None:
    case = TestCaseConfig(id="c4", prompt="SLA check")
    assert run_assertion(
        AssertionConfig(type="max_latency_ms", value=250),
        _resp("ok", latency_ms=180.0),
        case,
    ).passed is True
    assert run_assertion(
        AssertionConfig(type="max_latency_ms", value=100),
        _resp("ok", latency_ms=250.0),
        case,
    ).passed is False
    assert run_assertion(
        AssertionConfig(type="max_cost_usd", value=0.005),
        _resp("ok", cost_usd=0.002),
        case,
    ).passed is True
    assert run_assertion(
        AssertionConfig(type="max_cost_usd", value=0.001),
        _resp("ok", cost_usd=0.005),
        case,
    ).passed is False


def test_custom_scorer_registration() -> None:
    @register_scorer("min_words_test")
    def _min_words(
        assertion: AssertionConfig,
        response: ProviderResponse,
        case: TestCaseConfig,
    ) -> ScorerResult:
        count = len(response.text.split())
        passed = count >= int(assertion.value)
        return ScorerResult(name="min_words_test", passed=passed, score=1.0 if passed else 0.0)

    assert "min_words_test" in list_scorers()


async def test_rubric_scorer_mock_and_weighted_math() -> None:
    rubric = RubricConfig(
        name="support-rubric",
        pass_threshold=0.70,
        judge_provider=ProviderConfig(type="mock", model="mock-pro"),
        criteria=[
            RubricCriterion(name="empathy", description="Kind tone", weight=0.4, scale=(1, 5)),
            RubricCriterion(
                name="actionability",
                description="Clear steps",
                weight=0.6,
                scale=(1, 5),
            ),
        ],
    )
    scorer = RubricScorer(rubric)
    case = TestCaseConfig(id="r1", prompt="Customer wants a refund for duplicate charge.")

    good_resp = _resp(
        "I sincerely apologize for the duplicate charge on your order. "
        "Please share your order ID so we can verify the transaction and issue a full refund "
        "within 3-5 business days."
    )
    bad_resp = _resp("Cannot help. Not my problem.")

    try:
        good_out = await scorer.score(case, good_resp)
        bad_out = await scorer.score(case, bad_resp)
    finally:
        await scorer.aclose()

    assert good_out.passed is True
    assert good_out.weighted_score >= 0.70
    assert bad_out.passed is False
    assert bad_out.weighted_score < good_out.weighted_score
    assert len(good_out.criteria_scores) == 2


class _StaticJudgeProvider(Provider):
    def __init__(self, payload: str) -> None:
        super().__init__(ProviderConfig(type="mock", model="static-judge"))
        self.payload = payload

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: object,
    ) -> ProviderResponse:
        return ProviderResponse(text=self.payload, model="static-judge", provider_type="mock")


async def test_rubric_scorer_exact_weighted_calculation() -> None:
    rubric = RubricConfig(
        name="exact-math",
        pass_threshold=0.6,
        criteria=[
            RubricCriterion(name="a", description="A", weight=1.0, scale=(1, 5)),
            RubricCriterion(name="b", description="B", weight=3.0, scale=(1, 5)),
        ],
    )
    # a=5 -> norm 1.0, b=1 -> norm 0.0 => weighted = (1.0*1 + 0.0*3)/4 = 0.25
    judge_json = json.dumps(
        {
            "criteria": {
                "a": {"score": 5, "rationale": "Perfect"},
                "b": {"score": 1, "rationale": "Weak"},
            },
            "summary": "Mixed quality",
        }
    )
    scorer = RubricScorer(rubric, judge_provider=_StaticJudgeProvider(judge_json))
    out = await scorer.score(TestCaseConfig(id="m1", prompt="test"), _resp("answer"))
    assert out.weighted_score == pytest.approx(0.25, abs=1e-4)
    assert out.passed is False
