"""Scorer package exposing deterministic assertions and weighted rubric scoring."""

from arbiter_eval.scorers.base import ScorerResult, get_scorer, list_scorers, register_scorer
from arbiter_eval.scorers.deterministic import extract_json_payload, run_assertion
from arbiter_eval.scorers.rubric import CriterionScore, RubricResult, RubricScorer

__all__ = [
    "CriterionScore",
    "RubricResult",
    "RubricScorer",
    "ScorerResult",
    "extract_json_payload",
    "get_scorer",
    "list_scorers",
    "register_scorer",
    "run_assertion",
]
