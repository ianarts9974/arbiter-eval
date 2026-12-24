"""Integration tests for Typer CLI exit codes and FastAPI REST + WebSocket endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from arbiter_eval.cli import app as cli_app
from arbiter_eval.web.server import create_app

cli_runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_init_run_regression_arena_compare(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.db"
    init_dir = tmp_path / "scaffold"

    res_init = cli_runner.invoke(cli_app, ["init", "--dir", str(init_dir)])
    assert res_init.exit_code == 0
    assert (init_dir / "eval_suite.yaml").exists()
    assert (init_dir / "rubric.yaml").exists()

    # Passing baseline run
    suite_file = REPO_ROOT / "examples" / "customer_support_suite.yaml"
    res_good = cli_runner.invoke(
        cli_app,
        ["run", str(suite_file), "--db", str(db_path)],
    )
    assert res_good.exit_code == 0, res_good.output

    # Regression against latest good run must exit with code 1
    res_bad = cli_runner.invoke(
        cli_app,
        [
            "run",
            str(suite_file),
            "--model",
            "mock-regressed",
            "--baseline",
            "latest",
            "--db",
            str(db_path),
        ],
    )
    assert res_bad.exit_code == 1
    assert "REGRESSION GATE FAILED" in res_bad.output

    # Arena command
    arena_file = REPO_ROOT / "examples" / "arena_tournament.yaml"
    res_arena = cli_runner.invoke(
        cli_app,
        ["arena", str(arena_file), "--db", str(db_path)],
    )
    assert res_arena.exit_code == 0, res_arena.output
    assert "mock-pro" in res_arena.output

    # Compare the two runs stored in DB
    runs = create_app(db_path=db_path).state.storage.list_runs()
    assert len(runs) == 2
    res_cmp = cli_runner.invoke(
        cli_app,
        ["compare", runs[1]["id"], runs[0]["id"], "--db", str(db_path)],
    )
    assert res_cmp.exit_code == 0, res_cmp.output


def test_fastapi_endpoints_and_websocket(tmp_path: Path) -> None:
    db_path = tmp_path / "web.db"
    fastapi_app = create_app(db_path=db_path, examples_dir=REPO_ROOT / "examples")
    client = TestClient(fastapi_app)

    # Static UI & Health
    home = client.get("/")
    assert home.status_code == 200
    assert "ArbiterEval" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["journal_mode"] == "wal"

    # Trigger two runs synchronously via REST API
    r1 = client.post(
        "/api/trigger",
        json={
            "suite_path": "examples/customer_support_suite.yaml",
            "model": "mock-pro",
            "sync": True,
        },
    )
    assert r1.status_code == 200
    run_a_id = r1.json()["run"]["id"]

    r2 = client.post(
        "/api/trigger",
        json={
            "suite_path": "examples/customer_support_suite.yaml",
            "model": "mock-regressed",
            "baseline_run_id": run_a_id,
            "sync": True,
        },
    )
    assert r2.status_code == 200
    run_b_id = r2.json()["run"]["id"]
    assert r2.json()["run"]["regression_detected"] is True

    # Runs list & detail
    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    assert len(runs_resp.json()["runs"]) == 2

    detail_resp = client.get(f"/api/runs/{run_a_id}")
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["cases"]) >= 5

    assert client.get("/api/runs/does-not-exist").status_code == 404

    # Compare endpoint
    cmp_resp = client.get(f"/api/compare?run_a={run_a_id}&run_b={run_b_id}")
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["regressed_count"] >= 1

    # Arena trigger & fetch
    arena_trig = client.post(
        "/api/arena/trigger",
        json={"arena_path": "examples/arena_tournament.yaml", "sync": True},
    )
    assert arena_trig.status_code == 200
    arena_get = client.get("/api/arena")
    assert arena_get.status_code == 200
    assert len(arena_get.json()["tournament"]["ratings"]) == 3

    # WebSocket live stream connection & event broadcast
    with client.websocket_connect("/ws/runs") as ws:
        hello = ws.receive_json()
        assert hello["event_type"] == "connected"

        trig = client.post(
            "/api/trigger",
            json={"suite_path": "examples/coding_suite.yaml", "model": "mock-fast", "sync": True},
        )
        assert trig.status_code == 200

        seen_types = set()
        for _ in range(10):
            msg = ws.receive_json()
            seen_types.add(msg["event_type"])
            if msg["event_type"] == "run_completed":
                break
        assert "run_started" in seen_types
        assert "case_completed" in seen_types
        assert "run_completed" in seen_types
