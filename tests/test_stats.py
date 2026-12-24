"""Unit tests for Bradley-Terry MLE, Elo, scheduling, and 1,000-resample bootstrap CIs."""

from __future__ import annotations

import math

import pytest

from arbiter_eval.stats import (
    PairwiseOutcome,
    bootstrap_bradley_terry_ci,
    compute_elo_ratings,
    compute_leaderboard,
    fit_bradley_terry,
    generate_round_robin_matchups,
    generate_swiss_matchups,
)


def test_round_robin_and_swiss_matchups() -> None:
    models = ["m1", "m2", "m3", "m4"]
    rr = generate_round_robin_matchups(models)
    assert len(rr) == 6
    assert len({frozenset(p) for p in rr}) == 6

    played = {frozenset({"m1", "m2"}), frozenset({"m3", "m4"})}
    scores = {"m1": 1.0, "m2": 0.0, "m3": 1.0, "m4": 0.0}
    swiss = generate_swiss_matchups(models, scores, played)
    assert len(swiss) == 2
    # m1 and m3 both have 1.0 and haven't played each other yet
    assert frozenset(swiss[0]) == frozenset({"m1", "m3"})


def test_bradley_terry_known_odds_ratio() -> None:
    # A beats B 3 out of 4 times => p_A / p_B ~= 3 => delta ~= 400 * log10(3) ~= 190.85
    models = ["A", "B"]
    outcomes = [
        PairwiseOutcome(model_a="A", model_b="B", winner="A"),
        PairwiseOutcome(model_a="A", model_b="B", winner="A"),
        PairwiseOutcome(model_a="A", model_b="B", winner="A"),
        PairwiseOutcome(model_a="A", model_b="B", winner="B"),
    ]
    bt = fit_bradley_terry(models, outcomes, prior_strength=1e-6)
    expected_diff = 400.0 * math.log10(3.0)
    assert (bt["A"] - bt["B"]) == pytest.approx(expected_diff, abs=0.5)
    assert (bt["A"] + bt["B"]) / 2.0 == pytest.approx(1000.0, abs=0.1)


def test_bradley_terry_transitivity_and_bootstrap_ci() -> None:
    models = ["pro", "fast", "regressed"]
    outcomes = (
        [PairwiseOutcome(model_a="pro", model_b="fast", winner="A")] * 7
        + [PairwiseOutcome(model_a="pro", model_b="fast", winner="B")] * 2
        + [PairwiseOutcome(model_a="pro", model_b="fast", winner="TIE")] * 1
        + [PairwiseOutcome(model_a="pro", model_b="regressed", winner="A")] * 10
        + [PairwiseOutcome(model_a="fast", model_b="regressed", winner="A")] * 9
        + [PairwiseOutcome(model_a="fast", model_b="regressed", winner="B")] * 1
    )

    bt = fit_bradley_terry(models, outcomes)
    assert bt["pro"] > bt["fast"] > bt["regressed"]

    cis = bootstrap_bradley_terry_ci(models, outcomes, n_bootstrap=1000, seed=42)
    for m in models:
        lo, hi = cis[m]
        assert lo <= bt[m] <= hi
        assert hi > lo

    elo = compute_elo_ratings(models, outcomes)
    assert elo["pro"] > elo["fast"] > elo["regressed"]

    leaderboard, matrix = compute_leaderboard(models, outcomes, n_bootstrap=1000, seed=42)
    assert [r.model for r in leaderboard] == ["pro", "fast", "regressed"]
    assert [r.rank for r in leaderboard] == [1, 2, 3]
    assert matrix["pro"]["regressed"]["win_rate"] == 1.0
    assert matrix["regressed"]["pro"]["win_rate"] == 0.0
