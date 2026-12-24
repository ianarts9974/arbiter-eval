"""Pairwise tournament engine: scheduling, Elo, Bradley-Terry MLE, and bootstrap 95% CIs."""

from __future__ import annotations

import math
import random
from itertools import combinations
from typing import Any, Literal

from pydantic import BaseModel


class PairwiseOutcome(BaseModel):
    """Single judged pairwise comparison between two models."""

    model_a: str
    model_b: str
    winner: Literal["A", "B", "TIE"]


class ModelRating(BaseModel):
    """Ranked leaderboard entry for a model in an arena tournament."""

    model: str
    rank: int
    bradley_terry: float
    ci_low: float
    ci_high: float
    elo: float
    wins: int
    losses: int
    ties: int
    matches: int
    win_rate: float


def generate_round_robin_matchups(models: list[str]) -> list[tuple[str, str]]:
    """Generate all unique unordered model pairings."""
    return list(combinations(models, 2))


def generate_swiss_matchups(
    models: list[str],
    current_scores: dict[str, float],
    played_pairs: set[frozenset[str]],
) -> list[tuple[str, str]]:
    """Pair models with similar current scores while avoiding prior rematches."""
    ordered = sorted(models, key=lambda m: (-current_scores.get(m, 0.0), m))
    unpaired = list(ordered)
    pairs: list[tuple[str, str]] = []

    while len(unpaired) >= 2:
        first = unpaired.pop(0)
        partner_idx = 0
        for idx, candidate in enumerate(unpaired):
            if frozenset({first, candidate}) not in played_pairs:
                partner_idx = idx
                break
        second = unpaired.pop(partner_idx)
        pairs.append((first, second))

    return pairs


def compute_elo_ratings(
    models: list[str],
    outcomes: list[PairwiseOutcome],
    *,
    initial_rating: float = 1000.0,
    k_factor: float = 32.0,
) -> dict[str, float]:
    """Compute sequential Elo ratings across pairwise outcomes."""
    ratings = {model: initial_rating for model in models}
    for outcome in outcomes:
        ra = ratings.get(outcome.model_a, initial_rating)
        rb = ratings.get(outcome.model_b, initial_rating)
        expected_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        expected_b = 1.0 - expected_a

        if outcome.winner == "A":
            sa, sb = 1.0, 0.0
        elif outcome.winner == "B":
            sa, sb = 0.0, 1.0
        else:
            sa, sb = 0.5, 0.5

        ratings[outcome.model_a] = ra + k_factor * (sa - expected_a)
        ratings[outcome.model_b] = rb + k_factor * (sb - expected_b)

    return {m: round(v, 2) for m, v in ratings.items()}


def fit_bradley_terry(
    models: list[str],
    outcomes: list[PairwiseOutcome],
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
    prior_strength: float = 0.25,
    base: float = 1000.0,
) -> dict[str, float]:
    """Estimate Bradley-Terry ratings via iterative MM algorithm on an Elo-centered scale."""
    n = len(models)
    if n == 0:
        return {}
    if not outcomes:
        return {m: base for m in models}

    idx_of = {m: i for i, m in enumerate(models)}
    wins = [0.0] * n
    comparisons = [[0.0] * n for _ in range(n)]

    for outcome in outcomes:
        i = idx_of[outcome.model_a]
        j = idx_of[outcome.model_b]
        if i == j:
            continue
        comparisons[i][j] += 1.0
        comparisons[j][i] += 1.0
        if outcome.winner == "A":
            wins[i] += 1.0
        elif outcome.winner == "B":
            wins[j] += 1.0
        else:
            wins[i] += 0.5
            wins[j] += 0.5

    # Small symmetric Laplace regularization ensures convergence even on 100% win graphs
    for i in range(n):
        for j in range(i + 1, n):
            comparisons[i][j] += 2.0 * prior_strength
            comparisons[j][i] += 2.0 * prior_strength
            wins[i] += prior_strength
            wins[j] += prior_strength

    p = [1.0] * n
    for _ in range(max_iter):
        next_p = [0.0] * n
        for i in range(n):
            denom = 0.0
            for j in range(n):
                if i != j and comparisons[i][j] > 0.0:
                    denom += comparisons[i][j] / (p[i] + p[j])
            next_p[i] = (wins[i] / denom) if denom > 0.0 else p[i]

        # Normalize geometric mean to 1.0
        log_mean = sum(math.log(max(val, 1e-12)) for val in next_p) / n
        scale_factor = math.exp(log_mean)
        next_p = [val / scale_factor for val in next_p]

        max_diff = max(abs(next_p[i] - p[i]) for i in range(n))
        p = next_p
        if max_diff < tol:
            break

    elo_scale = 400.0 / math.log(10.0)
    return {
        models[i]: round(base + elo_scale * math.log(max(p[i], 1e-12)), 2)
        for i in range(n)
    }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * pct
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def bootstrap_bradley_terry_ci(
    models: list[str],
    outcomes: list[PairwiseOutcome],
    *,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute bootstrap confidence intervals around Bradley-Terry ratings."""
    if not outcomes:
        return {m: (1000.0, 1000.0) for m in models}

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {m: [] for m in models}
    m_count = len(outcomes)

    for _ in range(n_bootstrap):
        resampled = [outcomes[rng.randrange(m_count)] for _ in range(m_count)]
        ratings = fit_bradley_terry(models, resampled)
        for model, val in ratings.items():
            samples[model].append(val)

    alpha = (1.0 - confidence) / 2.0
    cis: dict[str, tuple[float, float]] = {}
    for model, vals in samples.items():
        vals.sort()
        cis[model] = (
            round(_percentile(vals, alpha), 2),
            round(_percentile(vals, 1.0 - alpha), 2),
        )
    return cis


def compute_win_matrix(
    models: list[str],
    outcomes: list[PairwiseOutcome],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute pairwise win/loss/tie counts and win rates for all model pairs."""
    matrix: dict[str, dict[str, dict[str, Any]]] = {
        a: {
            b: {"wins": 0, "losses": 0, "ties": 0, "matches": 0, "win_rate": None}
            for b in models
        }
        for a in models
    }

    for outcome in outcomes:
        a, b, w = outcome.model_a, outcome.model_b, outcome.winner
        if a not in matrix or b not in matrix:
            continue
        matrix[a][b]["matches"] += 1
        matrix[b][a]["matches"] += 1
        if w == "A":
            matrix[a][b]["wins"] += 1
            matrix[b][a]["losses"] += 1
        elif w == "B":
            matrix[b][a]["wins"] += 1
            matrix[a][b]["losses"] += 1
        else:
            matrix[a][b]["ties"] += 1
            matrix[b][a]["ties"] += 1

    for a in models:
        for b in models:
            if a == b:
                continue
            cell = matrix[a][b]
            if cell["matches"] > 0:
                effective_wins = cell["wins"] + 0.5 * cell["ties"]
                cell["win_rate"] = round(effective_wins / cell["matches"], 4)

    return matrix


def compute_leaderboard(
    models: list[str],
    outcomes: list[PairwiseOutcome],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[list[ModelRating], dict[str, dict[str, dict[str, Any]]]]:
    """Compute full ranked leaderboard (BT, 95% CI, Elo, W/L/T) and win-rate matrix."""
    bt_scores = fit_bradley_terry(models, outcomes)
    cis = bootstrap_bradley_terry_ci(
        models,
        outcomes,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    elo_scores = compute_elo_ratings(models, outcomes)
    matrix = compute_win_matrix(models, outcomes)

    stats: dict[str, dict[str, int]] = {
        m: {"wins": 0, "losses": 0, "ties": 0, "matches": 0} for m in models
    }
    for outcome in outcomes:
        stats[outcome.model_a]["matches"] += 1
        stats[outcome.model_b]["matches"] += 1
        if outcome.winner == "A":
            stats[outcome.model_a]["wins"] += 1
            stats[outcome.model_b]["losses"] += 1
        elif outcome.winner == "B":
            stats[outcome.model_b]["wins"] += 1
            stats[outcome.model_a]["losses"] += 1
        else:
            stats[outcome.model_a]["ties"] += 1
            stats[outcome.model_b]["ties"] += 1

    unsorted: list[ModelRating] = []
    for model in models:
        s = stats[model]
        matches = s["matches"]
        win_rate = round((s["wins"] + 0.5 * s["ties"]) / matches, 4) if matches > 0 else 0.0
        ci_low, ci_high = cis[model]
        unsorted.append(
            ModelRating(
                model=model,
                rank=0,
                bradley_terry=bt_scores[model],
                ci_low=ci_low,
                ci_high=ci_high,
                elo=elo_scores[model],
                wins=s["wins"],
                losses=s["losses"],
                ties=s["ties"],
                matches=matches,
                win_rate=win_rate,
            )
        )

    unsorted.sort(key=lambda r: (-r.bradley_terry, -r.win_rate, r.model))
    ranked = [entry.model_copy(update={"rank": idx + 1}) for idx, entry in enumerate(unsorted)]
    return ranked, matrix
