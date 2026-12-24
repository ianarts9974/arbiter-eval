"""SQLite persistence layer (WAL mode) for runs, case results, arena votes, and cache."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def default_db_path() -> Path:
    """Return the configured SQLite database path."""
    env_path = os.getenv("ARBITER_DB_PATH")
    if env_path:
        return Path(env_path)
    return Path.cwd() / ".arbiter" / "arbiter.db"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def generate_id(prefix: str) -> str:
    """Generate a compact readable unique identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{prefix}_{stamp}_{suffix}"


def compute_cache_key(
    *,
    provider_type: str,
    model: str,
    prompt: str,
    system_prompt: str | None,
    temperature: float,
    max_tokens: int,
    seed: int | None,
) -> str:
    """Compute a deterministic SHA-256 cache key for a generation request."""
    payload = json.dumps(
        {
            "provider_type": provider_type,
            "model": model,
            "prompt": prompt,
            "system_prompt": system_prompt or "",
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS response_cache (
    cache_key TEXT PRIMARY KEY,
    provider_type TEXT NOT NULL,
    model TEXT NOT NULL,
    response_text TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    cost_usd REAL NOT NULL,
    raw_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    suite_version TEXT NOT NULL,
    provider_type TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    passed_cases INTEGER NOT NULL DEFAULT 0,
    pass_rate REAL NOT NULL DEFAULT 0.0,
    weighted_score REAL NOT NULL DEFAULT 0.0,
    p95_latency_ms REAL NOT NULL DEFAULT 0.0,
    avg_latency_ms REAL NOT NULL DEFAULT 0.0,
    total_cost_usd REAL NOT NULL DEFAULT 0.0,
    cache_hits INTEGER NOT NULL DEFAULT 0,
    cache_hit_ratio REAL NOT NULL DEFAULT 0.0,
    baseline_run_id TEXT,
    regression_detected INTEGER NOT NULL DEFAULT 0,
    regression_reasons_json TEXT NOT NULL DEFAULT '[]',
    suite_config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS case_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    case_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    system_prompt TEXT,
    expected_json TEXT,
    response_text TEXT NOT NULL,
    passed INTEGER NOT NULL,
    weighted_score REAL NOT NULL,
    deterministic_score REAL NOT NULL,
    rubric_score REAL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    assertions_json TEXT NOT NULL DEFAULT '[]',
    rubric_details_json TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_case_results_run_id ON case_results(run_id);

CREATE TABLE IF NOT EXISTS arena_tournaments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    scheduling TEXT NOT NULL,
    judge_model TEXT NOT NULL,
    total_matches INTEGER NOT NULL,
    ratings_json TEXT NOT NULL DEFAULT '[]',
    win_matrix_json TEXT NOT NULL DEFAULT '{}',
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pairwise_votes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tournament_id TEXT NOT NULL REFERENCES arena_tournaments(id) ON DELETE CASCADE,
    round_num INTEGER NOT NULL,
    prompt_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    model_a TEXT NOT NULL,
    model_b TEXT NOT NULL,
    response_a TEXT NOT NULL,
    response_b TEXT NOT NULL,
    winner TEXT NOT NULL,
    rationale TEXT NOT NULL,
    score_a REAL,
    score_b REAL,
    latency_a_ms REAL NOT NULL,
    latency_b_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pairwise_votes_tournament_id
    ON pairwise_votes(tournament_id);
"""


class Storage:
    """Thread-safe SQLite WAL storage manager for ArbiterEval."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def get_journal_mode(self) -> str:
        """Return active SQLite journal mode (expected: 'wal')."""
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    # ── Response Cache ────────────────────────────────────────────────────────

    def get_cached_response(self, cache_key: str) -> dict[str, Any] | None:
        """Fetch a cached LLM response by SHA-256 key."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM response_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            return {
                "cache_key": row["cache_key"],
                "provider_type": row["provider_type"],
                "model": row["model"],
                "text": row["response_text"],
                "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"],
                "latency_ms": row["latency_ms"],
                "cost_usd": row["cost_usd"],
                "raw": json.loads(row["raw_json"] or "{}"),
                "created_at": row["created_at"],
            }

    def set_cached_response(
        self,
        *,
        cache_key: str,
        provider_type: str,
        model: str,
        text: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        cost_usd: float,
        raw: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update a response cache entry."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO response_cache (
                    cache_key, provider_type, model, response_text,
                    prompt_tokens, completion_tokens, latency_ms, cost_usd,
                    raw_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    response_text = excluded.response_text,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    latency_ms = excluded.latency_ms,
                    cost_usd = excluded.cost_usd,
                    raw_json = excluded.raw_json,
                    created_at = excluded.created_at
                """,
                (
                    cache_key,
                    provider_type,
                    model,
                    text,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    cost_usd,
                    json.dumps(raw or {}),
                    utc_now_iso(),
                ),
            )

    def clear_cache(self) -> int:
        """Delete all cached responses and return count removed."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM response_cache")
            return cur.rowcount

    # ── Evaluation Runs ───────────────────────────────────────────────────────

    def create_run(
        self,
        *,
        run_id: str,
        suite_name: str,
        suite_version: str,
        provider_type: str,
        model: str,
        total_cases: int,
        baseline_run_id: str | None = None,
        suite_config: dict[str, Any] | None = None,
    ) -> None:
        """Create an initial evaluation run record in running state."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    id, suite_name, suite_version, provider_type, model,
                    status, total_cases, baseline_run_id, suite_config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?, ?)
                """,
                (
                    run_id,
                    suite_name,
                    suite_version,
                    provider_type,
                    model,
                    total_cases,
                    baseline_run_id,
                    json.dumps(suite_config or {}),
                    utc_now_iso(),
                ),
            )

    def finalize_run(
        self,
        *,
        run_id: str,
        status: str,
        passed_cases: int,
        pass_rate: float,
        weighted_score: float,
        p95_latency_ms: float,
        avg_latency_ms: float,
        total_cost_usd: float,
        cache_hits: int,
        cache_hit_ratio: float,
        regression_detected: bool,
        regression_reasons: list[str],
    ) -> None:
        """Update an evaluation run with final aggregate metrics."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE eval_runs SET
                    status = ?,
                    passed_cases = ?,
                    pass_rate = ?,
                    weighted_score = ?,
                    p95_latency_ms = ?,
                    avg_latency_ms = ?,
                    total_cost_usd = ?,
                    cache_hits = ?,
                    cache_hit_ratio = ?,
                    regression_detected = ?,
                    regression_reasons_json = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    passed_cases,
                    pass_rate,
                    weighted_score,
                    p95_latency_ms,
                    avg_latency_ms,
                    total_cost_usd,
                    cache_hits,
                    cache_hit_ratio,
                    1 if regression_detected else 0,
                    json.dumps(regression_reasons),
                    utc_now_iso(),
                    run_id,
                ),
            )

    def add_case_result(
        self,
        *,
        run_id: str,
        case_id: str,
        prompt: str,
        system_prompt: str | None,
        expected: Any,
        response_text: str,
        passed: bool,
        weighted_score: float,
        deterministic_score: float,
        rubric_score: float | None,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        cache_hit: bool,
        error: str | None,
        assertions: list[dict[str, Any]],
        rubric_details: dict[str, Any] | None,
        tags: list[str],
    ) -> None:
        """Persist an individual test case evaluation result."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO case_results (
                    run_id, case_id, prompt, system_prompt, expected_json,
                    response_text, passed, weighted_score, deterministic_score,
                    rubric_score, latency_ms, prompt_tokens, completion_tokens,
                    cost_usd, cache_hit, error, assertions_json,
                    rubric_details_json, tags_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    case_id,
                    prompt,
                    system_prompt,
                    json.dumps(expected) if expected is not None else None,
                    response_text,
                    1 if passed else 0,
                    weighted_score,
                    deterministic_score,
                    rubric_score,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    1 if cache_hit else 0,
                    error,
                    json.dumps(assertions),
                    json.dumps(rubric_details) if rubric_details is not None else None,
                    json.dumps(tags),
                    utc_now_iso(),
                ),
            )

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "suite_name": row["suite_name"],
            "suite_version": row["suite_version"],
            "provider_type": row["provider_type"],
            "model": row["model"],
            "status": row["status"],
            "total_cases": row["total_cases"],
            "passed_cases": row["passed_cases"],
            "pass_rate": row["pass_rate"],
            "weighted_score": row["weighted_score"],
            "p95_latency_ms": row["p95_latency_ms"],
            "avg_latency_ms": row["avg_latency_ms"],
            "total_cost_usd": row["total_cost_usd"],
            "cache_hits": row["cache_hits"],
            "cache_hit_ratio": row["cache_hit_ratio"],
            "baseline_run_id": row["baseline_run_id"],
            "regression_detected": bool(row["regression_detected"]),
            "regression_reasons": json.loads(row["regression_reasons_json"] or "[]"),
            "suite_config": json.loads(row["suite_config_json"] or "{}"),
            "created_at": row["created_at"],
            "completed_at": row["completed_at"],
        }

    @staticmethod
    def _row_to_case(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "run_id": row["run_id"],
            "case_id": row["case_id"],
            "prompt": row["prompt"],
            "system_prompt": row["system_prompt"],
            "expected": json.loads(row["expected_json"]) if row["expected_json"] else None,
            "response_text": row["response_text"],
            "passed": bool(row["passed"]),
            "weighted_score": row["weighted_score"],
            "deterministic_score": row["deterministic_score"],
            "rubric_score": row["rubric_score"],
            "latency_ms": row["latency_ms"],
            "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"],
            "cost_usd": row["cost_usd"],
            "cache_hit": bool(row["cache_hit"]),
            "error": row["error"],
            "assertions": json.loads(row["assertions_json"] or "[]"),
            "rubric_details": (
                json.loads(row["rubric_details_json"]) if row["rubric_details_json"] else None
            ),
            "tags": json.loads(row["tags_json"] or "[]"),
            "created_at": row["created_at"],
        }

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent evaluation runs ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_run(r) for r in rows]

    def get_latest_run_for_suite(
        self,
        suite_name: str,
        *,
        exclude_run_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the most recent finished run for a given suite."""
        with self._connect() as conn:
            if exclude_run_id:
                row = conn.execute(
                    """
                    SELECT * FROM eval_runs
                    WHERE suite_name = ? AND id != ? AND status != 'running'
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (suite_name, exclude_run_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM eval_runs
                    WHERE suite_name = ? AND status != 'running'
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (suite_name,),
                ).fetchone()
            return self._row_to_run(row) if row else None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Return full run details and all case results for a run ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            cases = conn.execute(
                "SELECT * FROM case_results WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            run_data = self._row_to_run(row)
            run_data["cases"] = [self._row_to_case(c) for c in cases]
            return run_data

    def compare_runs(self, run_a_id: str, run_b_id: str) -> dict[str, Any]:
        """Compare baseline run A against candidate run B and highlight regressions."""
        run_a = self.get_run(run_a_id)
        run_b = self.get_run(run_b_id)
        if run_a is None:
            raise KeyError(f"Run not found: {run_a_id}")
        if run_b is None:
            raise KeyError(f"Run not found: {run_b_id}")

        cases_a = {c["case_id"]: c for c in run_a["cases"]}
        cases_b = {c["case_id"]: c for c in run_b["cases"]}
        all_case_ids = list(dict.fromkeys([*cases_a.keys(), *cases_b.keys()]))

        case_diffs: list[dict[str, Any]] = []
        regressed_cases: list[dict[str, Any]] = []
        improved_cases: list[dict[str, Any]] = []

        for cid in all_case_ids:
            ca = cases_a.get(cid)
            cb = cases_b.get(cid)
            score_a = ca["weighted_score"] if ca else None
            score_b = cb["weighted_score"] if cb else None
            pass_a = ca["passed"] if ca else None
            pass_b = cb["passed"] if cb else None
            score_delta = (
                round(score_b - score_a, 4)
                if score_a is not None and score_b is not None
                else None
            )

            status = "unchanged"
            if ca and cb:
                if (ca["passed"] and not cb["passed"]) or (
                    score_delta is not None and score_delta < -0.05
                ):
                    status = "regressed"
                elif (not ca["passed"] and cb["passed"]) or (
                    score_delta is not None and score_delta > 0.05
                ):
                    status = "improved"
            elif cb and not ca:
                status = "added"
            elif ca and not cb:
                status = "removed"

            diff_entry = {
                "case_id": cid,
                "status": status,
                "prompt": (cb or ca)["prompt"],
                "pass_a": pass_a,
                "pass_b": pass_b,
                "score_a": score_a,
                "score_b": score_b,
                "score_delta": score_delta,
                "latency_a_ms": ca["latency_ms"] if ca else None,
                "latency_b_ms": cb["latency_ms"] if cb else None,
                "response_a": ca["response_text"] if ca else None,
                "response_b": cb["response_text"] if cb else None,
                "rubric_a": ca["rubric_details"] if ca else None,
                "rubric_b": cb["rubric_details"] if cb else None,
                "assertions_a": ca["assertions"] if ca else [],
                "assertions_b": cb["assertions"] if cb else [],
            }
            case_diffs.append(diff_entry)
            if status == "regressed":
                regressed_cases.append(diff_entry)
            elif status == "improved":
                improved_cases.append(diff_entry)

        deltas = {
            "pass_rate_delta": round(run_b["pass_rate"] - run_a["pass_rate"], 4),
            "weighted_score_delta": round(run_b["weighted_score"] - run_a["weighted_score"], 4),
            "p95_latency_delta_ms": round(run_b["p95_latency_ms"] - run_a["p95_latency_ms"], 2),
            "avg_latency_delta_ms": round(run_b["avg_latency_ms"] - run_a["avg_latency_ms"], 2),
            "total_cost_delta_usd": round(run_b["total_cost_usd"] - run_a["total_cost_usd"], 6),
        }

        return {
            "run_a": {k: v for k, v in run_a.items() if k != "cases"},
            "run_b": {k: v for k, v in run_b.items() if k != "cases"},
            "deltas": deltas,
            "regressed_count": len(regressed_cases),
            "improved_count": len(improved_cases),
            "regressed_cases": regressed_cases,
            "improved_cases": improved_cases,
            "case_diffs": case_diffs,
        }

    # ── Arena Tournaments ─────────────────────────────────────────────────────

    def save_arena_tournament(
        self,
        *,
        tournament_id: str,
        name: str,
        scheduling: str,
        judge_model: str,
        total_matches: int,
        ratings: list[dict[str, Any]],
        win_matrix: dict[str, Any],
        config: dict[str, Any],
        votes: list[dict[str, Any]],
    ) -> None:
        """Persist an arena tournament leaderboard and all pairwise votes."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO arena_tournaments (
                    id, name, scheduling, judge_model, total_matches,
                    ratings_json, win_matrix_json, config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tournament_id,
                    name,
                    scheduling,
                    judge_model,
                    total_matches,
                    json.dumps(ratings),
                    json.dumps(win_matrix),
                    json.dumps(config),
                    now,
                ),
            )
            for vote in votes:
                conn.execute(
                    """
                    INSERT INTO pairwise_votes (
                        tournament_id, round_num, prompt_id, prompt,
                        model_a, model_b, response_a, response_b,
                        winner, rationale, score_a, score_b,
                        latency_a_ms, latency_b_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tournament_id,
                        vote["round_num"],
                        vote["prompt_id"],
                        vote["prompt"],
                        vote["model_a"],
                        vote["model_b"],
                        vote["response_a"],
                        vote["response_b"],
                        vote["winner"],
                        vote["rationale"],
                        vote.get("score_a"),
                        vote.get("score_b"),
                        vote["latency_a_ms"],
                        vote["latency_b_ms"],
                        now,
                    ),
                )

    def list_tournaments(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent arena tournaments ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM arena_tournaments ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "scheduling": r["scheduling"],
                    "judge_model": r["judge_model"],
                    "total_matches": r["total_matches"],
                    "ratings": json.loads(r["ratings_json"] or "[]"),
                    "win_matrix": json.loads(r["win_matrix_json"] or "{}"),
                    "config": json.loads(r["config_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def get_tournament(self, tournament_id: str) -> dict[str, Any] | None:
        """Fetch an arena tournament and its pairwise vote log."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM arena_tournaments WHERE id = ?",
                (tournament_id,),
            ).fetchone()
            if row is None:
                return None
            vote_rows = conn.execute(
                "SELECT * FROM pairwise_votes WHERE tournament_id = ? ORDER BY id ASC",
                (tournament_id,),
            ).fetchall()
            return {
                "id": row["id"],
                "name": row["name"],
                "scheduling": row["scheduling"],
                "judge_model": row["judge_model"],
                "total_matches": row["total_matches"],
                "ratings": json.loads(row["ratings_json"] or "[]"),
                "win_matrix": json.loads(row["win_matrix_json"] or "{}"),
                "config": json.loads(row["config_json"] or "{}"),
                "created_at": row["created_at"],
                "votes": [
                    {
                        "id": v["id"],
                        "round_num": v["round_num"],
                        "prompt_id": v["prompt_id"],
                        "prompt": v["prompt"],
                        "model_a": v["model_a"],
                        "model_b": v["model_b"],
                        "response_a": v["response_a"],
                        "response_b": v["response_b"],
                        "winner": v["winner"],
                        "rationale": v["rationale"],
                        "score_a": v["score_a"],
                        "score_b": v["score_b"],
                        "latency_a_ms": v["latency_a_ms"],
                        "latency_b_ms": v["latency_b_ms"],
                        "created_at": v["created_at"],
                    }
                    for v in vote_rows
                ],
            }
