"""Async execution engine for evaluation suites and pairwise arena tournaments."""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from arbiter_eval.config import (
    ArenaConfig,
    ArenaPromptConfig,
    EvalSuiteConfig,
    ProviderConfig,
    RubricConfig,
    TestCaseConfig,
)
from arbiter_eval.providers import Provider, ProviderError, ProviderResponse, create_provider
from arbiter_eval.scorers import RubricScorer, ScorerResult, extract_json_payload, run_assertion
from arbiter_eval.stats import (
    PairwiseOutcome,
    compute_leaderboard,
    generate_round_robin_matchups,
    generate_swiss_matchups,
)
from arbiter_eval.storage import Storage, compute_cache_key, generate_id


@dataclass(slots=True)
class EvalEvent:
    """Real-time lifecycle event emitted during eval runs and arena tournaments."""

    event_type: str
    run_id: str
    payload: dict[str, Any] = field(default_factory=dict)


EventCallback = Callable[[EvalEvent], Awaitable[None] | None]


async def _emit(callback: EventCallback | None, event: EvalEvent) -> None:
    if callback is None:
        return
    maybe = callback(event)
    if asyncio.iscoroutine(maybe):
        await maybe


def _percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil(0.95 * len(ordered)) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return round(ordered[idx], 2)


async def _generate_with_cache_and_retry(
    *,
    provider: Provider,
    config: ProviderConfig,
    storage: Storage,
    prompt: str,
    system_prompt: str | None,
    use_cache: bool,
    max_retries: int,
    retry_backoff_s: float,
) -> tuple[ProviderResponse, bool]:
    cache_key = compute_cache_key(
        provider_type=config.type,
        model=config.model,
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        seed=config.seed,
    )

    if use_cache:
        cached = storage.get_cached_response(cache_key)
        if cached is not None:
            return (
                ProviderResponse(
                    text=cached["text"],
                    model=cached["model"],
                    provider_type=cached["provider_type"],
                    prompt_tokens=cached["prompt_tokens"],
                    completion_tokens=cached["completion_tokens"],
                    latency_ms=cached["latency_ms"],
                    cost_usd=cached["cost_usd"],
                    raw=cached["raw"],
                ),
                True,
            )

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await provider.generate(prompt=prompt, system_prompt=system_prompt)
            if use_cache:
                storage.set_cached_response(
                    cache_key=cache_key,
                    provider_type=resp.provider_type,
                    model=resp.model,
                    text=resp.text,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    latency_ms=resp.latency_ms,
                    cost_usd=resp.cost_usd,
                    raw=resp.raw,
                )
            return resp, False
        except ProviderError as exc:
            last_error = exc
            if not exc.retryable or attempt >= max_retries:
                raise
            await asyncio.sleep(retry_backoff_s * (2**attempt))

    raise ProviderError(f"Exhausted retries: {last_error}", retryable=False)


class EvalRunner:
    """Async evaluation runner with concurrency control, caching, and regression gating."""

    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    async def run_suite(
        self,
        suite: EvalSuiteConfig,
        *,
        use_cache: bool = True,
        baseline_run_id: str | None = None,
        on_event: EventCallback | None = None,
    ) -> dict[str, Any]:
        """Execute an evaluation suite and return the persisted run summary."""
        run_id = generate_id("run")

        resolved_baseline_id = baseline_run_id
        baseline_run: dict[str, Any] | None = None
        if baseline_run_id == "latest":
            baseline_run = self.storage.get_latest_run_for_suite(suite.name)
            resolved_baseline_id = baseline_run["id"] if baseline_run else None
        elif baseline_run_id:
            baseline_run = self.storage.get_run(baseline_run_id)
            if baseline_run is None:
                raise KeyError(f"Baseline run not found: {baseline_run_id}")

        self.storage.create_run(
            run_id=run_id,
            suite_name=suite.name,
            suite_version=suite.version,
            provider_type=suite.provider.type,
            model=suite.provider.model,
            total_cases=len(suite.cases),
            baseline_run_id=resolved_baseline_id,
            suite_config=suite.model_dump(mode="json"),
        )

        await _emit(
            on_event,
            EvalEvent(
                event_type="run_started",
                run_id=run_id,
                payload={
                    "suite_name": suite.name,
                    "model": suite.provider.model,
                    "total_cases": len(suite.cases),
                    "baseline_run_id": resolved_baseline_id,
                },
            ),
        )

        provider = create_provider(suite.provider)
        suite_rubric = suite.rubric if isinstance(suite.rubric, RubricConfig) else None
        suite_scorer = RubricScorer(suite_rubric) if suite_rubric else None
        semaphore = asyncio.Semaphore(suite.concurrency)

        async def _eval_case(case: TestCaseConfig) -> dict[str, Any]:
            async with semaphore:
                await _emit(
                    on_event,
                    EvalEvent(
                        event_type="case_started",
                        run_id=run_id,
                        payload={"case_id": case.id},
                    ),
                )
                sys_prompt = (
                    case.system_prompt
                    if case.system_prompt is not None
                    else suite.system_prompt
                )
                error_msg: str | None = None
                cache_hit = False

                try:
                    response, cache_hit = await _generate_with_cache_and_retry(
                        provider=provider,
                        config=suite.provider,
                        storage=self.storage,
                        prompt=case.prompt,
                        system_prompt=sys_prompt,
                        use_cache=use_cache,
                        max_retries=suite.max_retries,
                        retry_backoff_s=suite.retry_backoff_s,
                    )
                except Exception as exc:
                    error_msg = str(exc)
                    response = ProviderResponse(
                        text="",
                        model=suite.provider.model,
                        provider_type=suite.provider.type,
                    )

                assertion_results: list[ScorerResult] = []
                if error_msg is None:
                    for assertion in case.assertions:
                        assertion_results.append(run_assertion(assertion, response, case))

                if assertion_results:
                    det_weight = sum(a.weight for a in assertion_results)
                    det_score = sum(a.score * a.weight for a in assertion_results) / det_weight
                    det_passed = all(a.passed for a in assertion_results)
                else:
                    det_score = 1.0 if error_msg is None else 0.0
                    det_passed = error_msg is None

                rubric_details: dict[str, Any] | None = None
                rubric_score: float | None = None
                rubric_passed = True

                active_rubric = case.rubric_override or suite_rubric
                if active_rubric is not None and error_msg is None:
                    if case.rubric_override is not None:
                        override_scorer = RubricScorer(case.rubric_override)
                        try:
                            rubric_out = await override_scorer.score(case, response)
                        finally:
                            await override_scorer.aclose()
                    else:
                        assert suite_scorer is not None
                        rubric_out = await suite_scorer.score(case, response)

                    rubric_score = rubric_out.weighted_score
                    rubric_passed = rubric_out.passed
                    rubric_details = rubric_out.model_dump(mode="json")

                if error_msg is not None:
                    case_passed = False
                    weighted_score = 0.0
                elif assertion_results and rubric_score is not None:
                    weighted_score = round(0.4 * det_score + 0.6 * rubric_score, 4)
                    case_passed = det_passed and rubric_passed
                elif rubric_score is not None:
                    weighted_score = round(rubric_score, 4)
                    case_passed = rubric_passed
                else:
                    weighted_score = round(det_score, 4)
                    case_passed = det_passed

                case_payload = {
                    "case_id": case.id,
                    "prompt": case.prompt,
                    "system_prompt": sys_prompt,
                    "expected": case.expected,
                    "response_text": response.text,
                    "passed": case_passed,
                    "weighted_score": weighted_score,
                    "deterministic_score": round(det_score, 4),
                    "rubric_score": rubric_score,
                    "latency_ms": response.latency_ms,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "cost_usd": response.cost_usd,
                    "cache_hit": cache_hit,
                    "error": error_msg,
                    "assertions": [a.model_dump(mode="json") for a in assertion_results],
                    "rubric_details": rubric_details,
                    "tags": case.tags,
                }

                self.storage.add_case_result(run_id=run_id, **case_payload)
                await _emit(
                    on_event,
                    EvalEvent(
                        event_type="case_completed",
                        run_id=run_id,
                        payload={
                            "case_id": case.id,
                            "passed": case_passed,
                            "weighted_score": weighted_score,
                            "latency_ms": response.latency_ms,
                            "cost_usd": response.cost_usd,
                            "cache_hit": cache_hit,
                            "error": error_msg,
                        },
                    ),
                )
                return case_payload

        try:
            results = await asyncio.gather(*(_eval_case(c) for c in suite.cases))
        finally:
            await provider.aclose()
            if suite_scorer is not None:
                await suite_scorer.aclose()

        total = len(results)
        passed_count = sum(1 for r in results if r["passed"])
        pass_rate = round(passed_count / total, 4) if total else 0.0
        weighted_score = (
            round(sum(r["weighted_score"] for r in results) / total, 4) if total else 0.0
        )
        latencies = [float(r["latency_ms"]) for r in results]
        avg_latency_ms = round(sum(latencies) / total, 2) if total else 0.0
        p95_latency_ms = _percentile_95(latencies)
        total_cost_usd = round(sum(float(r["cost_usd"]) for r in results), 6)
        cache_hits = sum(1 for r in results if r["cache_hit"])
        cache_hit_ratio = round(cache_hits / total, 4) if total else 0.0

        regression_reasons = self._evaluate_regressions(
            suite=suite,
            pass_rate=pass_rate,
            weighted_score=weighted_score,
            p95_latency_ms=p95_latency_ms,
            total_cost_usd=total_cost_usd,
            baseline_run=baseline_run,
        )
        regression_detected = len(regression_reasons) > 0
        status = "regressed" if regression_detected else "completed"

        self.storage.finalize_run(
            run_id=run_id,
            status=status,
            passed_cases=passed_count,
            pass_rate=pass_rate,
            weighted_score=weighted_score,
            p95_latency_ms=p95_latency_ms,
            avg_latency_ms=avg_latency_ms,
            total_cost_usd=total_cost_usd,
            cache_hits=cache_hits,
            cache_hit_ratio=cache_hit_ratio,
            regression_detected=regression_detected,
            regression_reasons=regression_reasons,
        )

        final_run = self.storage.get_run(run_id)
        assert final_run is not None

        await _emit(
            on_event,
            EvalEvent(
                event_type="run_completed",
                run_id=run_id,
                payload={
                    "status": status,
                    "pass_rate": pass_rate,
                    "weighted_score": weighted_score,
                    "p95_latency_ms": p95_latency_ms,
                    "total_cost_usd": total_cost_usd,
                    "cache_hit_ratio": cache_hit_ratio,
                    "regression_detected": regression_detected,
                    "regression_reasons": regression_reasons,
                },
            ),
        )
        return final_run

    @staticmethod
    def _evaluate_regressions(
        *,
        suite: EvalSuiteConfig,
        pass_rate: float,
        weighted_score: float,
        p95_latency_ms: float,
        total_cost_usd: float,
        baseline_run: dict[str, Any] | None,
    ) -> list[str]:
        reasons: list[str] = []
        t = suite.thresholds

        if pass_rate < t.min_pass_rate:
            reasons.append(
                f"Pass rate {pass_rate:.1%} below minimum threshold {t.min_pass_rate:.1%}."
            )
        if weighted_score < t.min_weighted_score:
            reasons.append(
                f"Weighted score {weighted_score:.3f} below minimum {t.min_weighted_score:.3f}."
            )
        if t.max_p95_latency_ms is not None and p95_latency_ms > t.max_p95_latency_ms:
            reasons.append(
                f"p95 latency {p95_latency_ms:.1f}ms exceeded limit {t.max_p95_latency_ms:.1f}ms."
            )
        if t.max_total_cost_usd is not None and total_cost_usd > t.max_total_cost_usd:
            reasons.append(
                f"Total cost ${total_cost_usd:.4f} exceeded limit ${t.max_total_cost_usd:.4f}."
            )

        if baseline_run is not None:
            pr_drop = baseline_run["pass_rate"] - pass_rate
            if pr_drop > t.max_pass_rate_drop:
                reasons.append(
                    f"Pass rate dropped by {pr_drop:.1%} vs baseline {baseline_run['id']} "
                    f"(max allowed drop: {t.max_pass_rate_drop:.1%})."
                )
            sc_drop = baseline_run["weighted_score"] - weighted_score
            if sc_drop > t.max_score_drop:
                reasons.append(
                    f"Weighted score dropped by {sc_drop:.3f} vs baseline {baseline_run['id']} "
                    f"(max allowed drop: {t.max_score_drop:.3f})."
                )

        return reasons


def _build_pairwise_judge_prompt(
    prompt: ArenaPromptConfig,
    resp_a: ProviderResponse,
    resp_b: ProviderResponse,
    rubric: RubricConfig | None,
) -> str:
    rubric_text = ""
    if rubric is not None:
        criteria_lines = "\n".join(
            f"- {c.name} (weight {c.weight}): {c.description}" for c in rubric.criteria
        )
        rubric_text = f"\n<EVALUATION_CRITERIA>\n{criteria_lines}\n</EVALUATION_CRITERIA>"

    return (
        "[ARBITER_PAIRWISE_JUDGE]\n"
        "Compare Response A and Response B fairly without positional bias. "
        "Decide whether A, B, or TIE is better and return ONLY valid JSON.\n\n"
        f"<PROMPT>\n{prompt.prompt}\n</PROMPT>"
        f"{rubric_text}\n"
        f"<RESPONSE_A>\n{resp_a.text}\n</RESPONSE_A>\n"
        f"<RESPONSE_B>\n{resp_b.text}\n</RESPONSE_B>\n\n"
        'Return strict JSON: {"winner": "A"|"B"|"TIE", "score_a": <float>, '
        '"score_b": <float>, "rationale": "<concise explanation>"}'
    )


class ArenaRunner:
    """Async pairwise tournament runner with round-robin/Swiss scheduling and Bradley-Terry."""

    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    async def run_tournament(
        self,
        config: ArenaConfig,
        *,
        use_cache: bool = True,
        on_event: EventCallback | None = None,
    ) -> dict[str, Any]:
        """Run a head-to-head model tournament and persist leaderboard + votes."""
        tournament_id = generate_id("arena")
        model_names = [m.model for m in config.models]
        model_configs = {m.model: m for m in config.models}
        providers = {m.model: create_provider(m) for m in config.models}
        judge_provider = create_provider(config.judge)
        semaphore = asyncio.Semaphore(config.concurrency)
        rng = random.Random(config.seed)

        await _emit(
            on_event,
            EvalEvent(
                event_type="arena_started",
                run_id=tournament_id,
                payload={"name": config.name, "models": model_names},
            ),
        )

        # 1. Generate all model responses per prompt
        responses: dict[tuple[str, str], ProviderResponse] = {}

        async def _gen(model_name: str, prompt_cfg: ArenaPromptConfig) -> None:
            async with semaphore:
                resp, _ = await _generate_with_cache_and_retry(
                    provider=providers[model_name],
                    config=model_configs[model_name],
                    storage=self.storage,
                    prompt=prompt_cfg.prompt,
                    system_prompt=prompt_cfg.system_prompt,
                    use_cache=use_cache,
                    max_retries=2,
                    retry_backoff_s=0.4,
                )
                responses[(model_name, prompt_cfg.id)] = resp

        try:
            await asyncio.gather(
                *(_gen(m, p) for m in model_names for p in config.prompts)
            )

            # 2. Schedule & judge pairwise matchups
            rubric = config.rubric if isinstance(config.rubric, RubricConfig) else None
            votes: list[dict[str, Any]] = []
            outcomes: list[PairwiseOutcome] = []

            async def _judge_pair(
                round_num: int,
                model_a: str,
                model_b: str,
                prompt_cfg: ArenaPromptConfig,
            ) -> tuple[dict[str, Any], PairwiseOutcome]:
                async with semaphore:
                    ra = responses[(model_a, prompt_cfg.id)]
                    rb = responses[(model_b, prompt_cfg.id)]
                    # Randomize presentation order to prevent position bias
                    swapped = rng.random() < 0.5
                    first_resp, second_resp = (rb, ra) if swapped else (ra, rb)

                    judge_prompt = _build_pairwise_judge_prompt(
                        prompt_cfg,
                        first_resp,
                        second_resp,
                        rubric,
                    )
                    j_resp = await judge_provider.generate(
                        prompt=judge_prompt,
                        system_prompt="Return only valid JSON matching the requested schema.",
                    )

                    try:
                        parsed = extract_json_payload(j_resp.text)
                    except (json.JSONDecodeError, ValueError):
                        parsed = {"winner": "TIE", "rationale": "Fallback tie on parse error."}

                    raw_winner = str(parsed.get("winner", "TIE")).upper()
                    if raw_winner not in {"A", "B", "TIE"}:
                        raw_winner = "TIE"

                    if swapped:
                        canonical_winner = (
                            "B" if raw_winner == "A" else ("A" if raw_winner == "B" else "TIE")
                        )
                        score_a = parsed.get("score_b")
                        score_b = parsed.get("score_a")
                    else:
                        canonical_winner = raw_winner
                        score_a = parsed.get("score_a")
                        score_b = parsed.get("score_b")

                    vote = {
                        "round_num": round_num,
                        "prompt_id": prompt_cfg.id,
                        "prompt": prompt_cfg.prompt,
                        "model_a": model_a,
                        "model_b": model_b,
                        "response_a": ra.text,
                        "response_b": rb.text,
                        "winner": canonical_winner,
                        "rationale": str(parsed.get("rationale", "")),
                        "score_a": float(score_a) if score_a is not None else None,
                        "score_b": float(score_b) if score_b is not None else None,
                        "latency_a_ms": ra.latency_ms,
                        "latency_b_ms": rb.latency_ms,
                    }
                    outcome = PairwiseOutcome(
                        model_a=model_a,
                        model_b=model_b,
                        winner=canonical_winner,  # type: ignore[arg-type]
                    )
                    await _emit(
                        on_event,
                        EvalEvent(
                            event_type="match_completed",
                            run_id=tournament_id,
                            payload={
                                "round_num": round_num,
                                "prompt_id": prompt_cfg.id,
                                "model_a": model_a,
                                "model_b": model_b,
                                "winner": canonical_winner,
                            },
                        ),
                    )
                    return vote, outcome

            if config.scheduling == "round_robin":
                pairings = generate_round_robin_matchups(model_names)
                tasks = [
                    _judge_pair(1, ma, mb, prompt_cfg)
                    for prompt_cfg in config.prompts
                    for (ma, mb) in pairings
                ]
                results = await asyncio.gather(*tasks)
                for vote, outcome in results:
                    votes.append(vote)
                    outcomes.append(outcome)
            else:
                # Swiss rounds
                swiss_scores = {m: 0.0 for m in model_names}
                played_pairs: set[frozenset[str]] = set()
                for round_num in range(1, config.swiss_rounds + 1):
                    round_pairs = generate_swiss_matchups(model_names, swiss_scores, played_pairs)
                    for ma, mb in round_pairs:
                        played_pairs.add(frozenset({ma, mb}))
                    round_tasks = [
                        _judge_pair(round_num, ma, mb, prompt_cfg)
                        for prompt_cfg in config.prompts
                        for (ma, mb) in round_pairs
                    ]
                    round_results = await asyncio.gather(*round_tasks)
                    for vote, outcome in round_results:
                        votes.append(vote)
                        outcomes.append(outcome)
                        if outcome.winner == "A":
                            swiss_scores[outcome.model_a] += 1.0
                        elif outcome.winner == "B":
                            swiss_scores[outcome.model_b] += 1.0
                        else:
                            swiss_scores[outcome.model_a] += 0.5
                            swiss_scores[outcome.model_b] += 0.5
        finally:
            await asyncio.gather(
                *(p.aclose() for p in providers.values()),
                judge_provider.aclose(),
            )

        leaderboard, win_matrix = compute_leaderboard(
            model_names,
            outcomes,
            n_bootstrap=config.bootstrap_samples,
            seed=config.seed,
        )
        ratings_payload = [r.model_dump(mode="json") for r in leaderboard]

        self.storage.save_arena_tournament(
            tournament_id=tournament_id,
            name=config.name,
            scheduling=config.scheduling,
            judge_model=config.judge.model,
            total_matches=len(votes),
            ratings=ratings_payload,
            win_matrix=win_matrix,
            config=config.model_dump(mode="json"),
            votes=votes,
        )

        tournament = self.storage.get_tournament(tournament_id)
        assert tournament is not None

        await _emit(
            on_event,
            EvalEvent(
                event_type="arena_completed",
                run_id=tournament_id,
                payload={"ratings": ratings_payload},
            ),
        )
        return tournament
