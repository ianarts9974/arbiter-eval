"""Integration tests for SQLite WAL storage, SHA-256 caching, retries, and runners."""

from __future__ import annotations

from pathlib import Path

from arbiter_eval.config import (
    ArenaConfig,
    ArenaPromptConfig,
    AssertionConfig,
    EvalSuiteConfig,
    ProviderConfig,
    RegressionThresholds,
    RubricConfig,
    RubricCriterion,
    TestCaseConfig,
)
from arbiter_eval.providers import Provider, ProviderError, ProviderResponse
from arbiter_eval.runner import ArenaRunner, EvalRunner, _generate_with_cache_and_retry
from arbiter_eval.storage import Storage


def _sample_suite(model: str = "mock-pro") -> EvalSuiteConfig:
    return EvalSuiteConfig(
        name="cache-and-gate-suite",
        provider=ProviderConfig(type="mock", model=model, seed=42),
        concurrency=2,
        thresholds=RegressionThresholds(
            min_pass_rate=0.8,
            min_weighted_score=0.7,
            max_pass_rate_drop=0.05,
            max_score_drop=0.05,
        ),
        rubric=RubricConfig(
            name="test-rubric",
            pass_threshold=0.65,
            criteria=[
                RubricCriterion(name="helpfulness", description="Helpful", weight=1.0, scale=(1, 5))
            ],
        ),
        cases=[
            TestCaseConfig(
                id="refund",
                prompt="I was charged twice for order #112. Please issue a refund.",
                assertions=[AssertionConfig(type="contains", value=["refund", "order"])],
            ),
            TestCaseConfig(
                id="json-triage",
                prompt="Return strict JSON classifying this ticket: Urgent outage 500 error.",
                assertions=[
                    AssertionConfig(
                        type="json_schema",
                        value={"type": "object", "required": ["intent", "priority"]},
                    )
                ],
            ),
        ],
    )


async def test_sqlite_wal_and_response_cache_hits(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    storage = Storage(db_path)
    assert storage.get_journal_mode() == "wal"

    runner = EvalRunner(storage)
    suite = _sample_suite("mock-pro")

    first = await runner.run_suite(suite, use_cache=True)
    assert first["cache_hits"] == 0
    assert first["cache_hit_ratio"] == 0.0
    assert first["passed_cases"] == 2
    assert first["regression_detected"] is False

    second = await runner.run_suite(suite, use_cache=True)
    assert second["cache_hits"] == 2
    assert second["cache_hit_ratio"] == 1.0

    uncached = await runner.run_suite(suite, use_cache=False)
    assert uncached["cache_hits"] == 0


async def test_regression_detection_and_compare_runs(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "reg.db")
    runner = EvalRunner(storage)

    good_run = await runner.run_suite(_sample_suite("mock-pro"), use_cache=False)
    bad_run = await runner.run_suite(
        _sample_suite("mock-regressed"),
        use_cache=False,
        baseline_run_id=good_run["id"],
    )

    assert good_run["regression_detected"] is False
    assert bad_run["regression_detected"] is True
    assert bad_run["status"] == "regressed"
    assert len(bad_run["regression_reasons"]) >= 1

    diff = storage.compare_runs(good_run["id"], bad_run["id"])
    assert diff["deltas"]["pass_rate_delta"] < 0
    assert diff["regressed_count"] >= 1


class _FlakyProvider(Provider):
    def __init__(self) -> None:
        super().__init__(ProviderConfig(type="mock", model="flaky"))
        self.calls = 0

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: object,
    ) -> ProviderResponse:
        self.calls += 1
        if self.calls < 3:
            raise ProviderError("Temporary 429 rate limit", retryable=True)
        return ProviderResponse(text="Recovered ok", model="flaky", provider_type="mock")


async def test_exponential_backoff_retry(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "retry.db")
    provider = _FlakyProvider()
    resp, hit = await _generate_with_cache_and_retry(
        provider=provider,
        config=provider.config,
        storage=storage,
        prompt="hello",
        system_prompt=None,
        use_cache=False,
        max_retries=3,
        retry_backoff_s=0.01,
    )
    assert provider.calls == 3
    assert resp.text == "Recovered ok"
    assert hit is False


async def test_arena_runner_swiss_and_round_robin(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "arena.db")
    runner = ArenaRunner(storage)

    cfg = ArenaConfig(
        name="mini-arena",
        scheduling="swiss",
        swiss_rounds=2,
        bootstrap_samples=200,
        models=[
            ProviderConfig(type="mock", model="mock-pro"),
            ProviderConfig(type="mock", model="mock-fast"),
            ProviderConfig(type="mock", model="mock-regressed"),
        ],
        judge=ProviderConfig(type="mock", model="mock-pro"),
        prompts=[
            ArenaPromptConfig(
                id="p1",
                prompt="Customer was charged twice for order #99, draft refund reply.",
            ),
            ArenaPromptConfig(id="p2", prompt="Output strict JSON for ticket triage."),
        ],
    )

    tournament = await runner.run_tournament(cfg, use_cache=True)
    assert tournament["total_matches"] == 4
    ratings = tournament["ratings"]
    assert len(ratings) == 3
    assert ratings[-1]["model"] == "mock-regressed"
    assert ratings[0]["bradley_terry"] > ratings[-1]["bradley_terry"]
