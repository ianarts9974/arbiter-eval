"""FastAPI REST + WebSocket server for the ArbiterEval real-time dashboard."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from arbiter_eval.config import load_arena_config, load_eval_suite
from arbiter_eval.runner import ArenaRunner, EvalEvent, EvalRunner
from arbiter_eval.storage import Storage, default_db_path

STATIC_DIR = Path(__file__).resolve().parent / "static"


class TriggerRunRequest(BaseModel):
    """Payload to trigger an evaluation suite or arena tournament from the dashboard."""

    suite_path: str = "examples/customer_support_suite.yaml"
    model: str | None = None
    use_cache: bool = True
    baseline_run_id: str | None = None
    sync: bool = False


class TriggerArenaRequest(BaseModel):
    """Payload to trigger a pairwise arena tournament."""

    arena_path: str = "examples/arena_tournament.yaml"
    use_cache: bool = True
    sync: bool = False


class ConnectionManager:
    """Manages active WebSocket subscribers for live run streaming."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast_event(self, event: EvalEvent) -> None:
        message = {
            "event_type": event.event_type,
            "run_id": event.run_id,
            "payload": event.payload,
        }
        async with self._lock:
            targets = list(self._connections)

        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)

        if stale:
            async with self._lock:
                for ws in stale:
                    self._connections.discard(ws)


def _discover_examples(examples_dir: Path) -> dict[str, list[str]]:
    if not examples_dir.exists():
        return {"suites": [], "arenas": []}
    suites: list[str] = []
    arenas: list[str] = []
    for path in sorted(examples_dir.glob("*.yaml")):
        rel = str(Path("examples") / path.name).replace("\\", "/")
        if "arena" in path.name:
            arenas.append(rel)
        elif "rubric" not in path.name:
            suites.append(rel)
    return {"suites": suites, "arenas": arenas}


def _resolve_project_file(candidate: str, base_dirs: list[Path]) -> Path:
    raw = Path(candidate)
    if raw.is_absolute() and raw.exists():
        return raw
    for root in base_dirs:
        resolved = (root / raw).resolve()
        if resolved.exists():
            return resolved
    raise FileNotFoundError(f"Configuration file not found: {candidate}")


def create_app(
    db_path: str | Path | None = None,
    examples_dir: str | Path | None = None,
) -> FastAPI:
    """Create and configure the ArbiterEval FastAPI application."""
    storage = Storage(db_path or default_db_path())
    manager = ConnectionManager()
    repo_root = Path(__file__).resolve().parents[3]
    resolved_examples = Path(examples_dir) if examples_dir else (Path.cwd() / "examples")
    if not resolved_examples.exists():
        resolved_examples = repo_root / "examples"

    search_roots = [Path.cwd(), repo_root]

    app = FastAPI(
        title="ArbiterEval API",
        version="0.1.0",
        description="Self-hosted LLM Evaluation, Rubric Scoring, and Pairwise Arena Engine",
    )
    app.state.storage = storage
    app.state.ws_manager = manager
    app.state.background_tasks = set()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "db_path": str(storage.db_path),
            "journal_mode": storage.get_journal_mode(),
        }

    @app.get("/api/examples")
    async def list_examples() -> dict[str, list[str]]:
        return _discover_examples(resolved_examples)

    @app.get("/api/runs")
    async def list_runs(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        runs = storage.list_runs(limit=limit)
        return {"runs": runs}

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        run = storage.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return run

    @app.get("/api/compare")
    async def compare_runs(
        run_a: str = Query(..., description="Baseline run ID"),
        run_b: str = Query(..., description="Candidate run ID"),
    ) -> dict[str, Any]:
        try:
            return storage.compare_runs(run_a, run_b)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/arena")
    async def list_arena(
        tournament_id: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        if tournament_id:
            found = storage.get_tournament(tournament_id)
            if found is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Tournament not found: {tournament_id}",
                )
            return {"tournament": found, "tournaments": storage.list_tournaments(limit=limit)}

        tournaments = storage.list_tournaments(limit=limit)
        latest = storage.get_tournament(tournaments[0]["id"]) if tournaments else None
        return {"tournament": latest, "tournaments": tournaments}

    @app.get("/api/arena/{tournament_id}")
    async def get_arena(tournament_id: str) -> dict[str, Any]:
        found = storage.get_tournament(tournament_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"Tournament not found: {tournament_id}")
        return found

    @app.post("/api/trigger")
    async def trigger_run(req: TriggerRunRequest) -> JSONResponse:
        try:
            resolved_path = _resolve_project_file(req.suite_path, search_roots)
            suite = load_eval_suite(resolved_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid suite config: {exc}") from exc

        if req.model:
            suite.provider.model = req.model

        runner = EvalRunner(storage)

        if req.sync:
            try:
                result = await runner.run_suite(
                    suite,
                    use_cache=req.use_cache,
                    baseline_run_id=req.baseline_run_id,
                    on_event=manager.broadcast_event,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return JSONResponse(status_code=200, content={"status": "completed", "run": result})

        async def _bg() -> None:
            with contextlib.suppress(Exception):
                await runner.run_suite(
                    suite,
                    use_cache=req.use_cache,
                    baseline_run_id=req.baseline_run_id,
                    on_event=manager.broadcast_event,
                )

        task = asyncio.create_task(_bg())
        app.state.background_tasks.add(task)
        task.add_done_callback(app.state.background_tasks.discard)

        return JSONResponse(
            status_code=202,
            content={
                "status": "accepted",
                "suite_name": suite.name,
                "model": suite.provider.model,
                "total_cases": len(suite.cases),
            },
        )

    @app.post("/api/arena/trigger")
    async def trigger_arena(req: TriggerArenaRequest) -> JSONResponse:
        try:
            resolved_path = _resolve_project_file(req.arena_path, search_roots)
            arena_cfg = load_arena_config(resolved_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid arena config: {exc}") from exc

        runner = ArenaRunner(storage)
        if req.sync:
            tournament = await runner.run_tournament(
                arena_cfg,
                use_cache=req.use_cache,
                on_event=manager.broadcast_event,
            )
            return JSONResponse(
                status_code=200,
                content={"status": "completed", "tournament": tournament},
            )

        async def _bg_arena() -> None:
            with contextlib.suppress(Exception):
                await runner.run_tournament(
                    arena_cfg,
                    use_cache=req.use_cache,
                    on_event=manager.broadcast_event,
                )

        task = asyncio.create_task(_bg_arena())
        app.state.background_tasks.add(task)
        task.add_done_callback(app.state.background_tasks.discard)

        return JSONResponse(
            status_code=202,
            content={
                "status": "accepted",
                "name": arena_cfg.name,
                "models": [m.model for m in arena_cfg.models],
            },
        )

    @app.websocket("/ws/runs")
    async def ws_runs(websocket: WebSocket) -> None:
        await manager.connect(websocket)
        try:
            await websocket.send_json({"event_type": "connected", "run_id": "", "payload": {}})
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await manager.disconnect(websocket)
        except Exception:
            await manager.disconnect(websocket)

    return app
