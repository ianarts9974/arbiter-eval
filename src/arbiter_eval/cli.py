"""Typer + Rich CLI for ArbiterEval."""

from __future__ import annotations

import asyncio
import webbrowser
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from arbiter_eval.config import load_arena_config, load_eval_suite
from arbiter_eval.runner import ArenaRunner, EvalEvent, EvalRunner
from arbiter_eval.storage import Storage, default_db_path

app = typer.Typer(
    name="arbiter",
    help="ArbiterEval — Self-hosted LLM Evaluation, Rubric Scoring & Pairwise Arena Engine.",
    no_args_is_help=True,
)
console = Console()

_SAMPLE_RUBRIC = """name: sample-response-rubric
description: Balanced quality rubric for general assistant evaluations.
pass_threshold: 0.70
judge_provider:
  type: mock
  model: mock-pro
criteria:
  - name: accuracy
    description: Factually correct and directly addresses the prompt.
    weight: 0.45
    scale: [1, 5]
  - name: completeness
    description: Covers all requested constraints and next steps.
    weight: 0.35
    scale: [1, 5]
  - name: clarity
    description: Concise, well-structured, and easy to read.
    weight: 0.20
    scale: [1, 5]
"""

_SAMPLE_SUITE = """name: sample-assistant-suite
version: "1.0"
description: Starter evaluation suite scaffolded by `arbiter init`.
provider:
  type: mock
  model: mock-pro
  temperature: 0.0
  max_tokens: 512
concurrency: 4
rubric: rubric.yaml
thresholds:
  min_pass_rate: 0.75
  min_weighted_score: 0.70
  max_pass_rate_drop: 0.05
  max_score_drop: 0.05
cases:
  - id: billing-refund
    prompt: "I was charged twice for order #9821. Can you help me get a refund?"
    tags: ["billing", "support"]
    assertions:
      - type: contains
        value: ["refund", "order"]
      - type: max_latency_ms
        value: 1000
  - id: triage-json
    prompt: >-
      Classify this support ticket into JSON with keys intent, priority,
      sentiment: Urgent outage 500 error.
    tags: ["json", "triage"]
    assertions:
      - type: json_schema
        value:
          type: object
          required: ["intent", "priority", "sentiment"]
"""


@app.command()
def init(
    directory: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Directory where sample files are created."),
    ] = Path("."),
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite existing eval_suite.yaml and rubric.yaml."),
    ] = False,
) -> None:
    """Scaffold a sample eval_suite.yaml and rubric.yaml."""
    directory.mkdir(parents=True, exist_ok=True)
    rubric_path = directory / "rubric.yaml"
    suite_path = directory / "eval_suite.yaml"

    for target, content in ((rubric_path, _SAMPLE_RUBRIC), (suite_path, _SAMPLE_SUITE)):
        if target.exists() and not force:
            console.print(f"[red]File already exists:[/red] {target} (use --force to overwrite)")
            raise typer.Exit(code=1)
        target.write_text(content, encoding="utf-8")

    console.print(
        Panel.fit(
            f"[green]Initialized ArbiterEval starter files:[/green]\n"
            f"• {suite_path}\n"
            f"• {rubric_path}\n\n"
            f"Run: [bold cyan]arbiter run {suite_path}[/bold cyan]",
            title="arbiter init",
            border_style="cyan",
        )
    )


@app.command()
def run(
    suite_path: Annotated[Path, typer.Argument(help="Path to the YAML evaluation suite.")],
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass the SQLite SHA-256 response cache."),
    ] = False,
    baseline: Annotated[
        str | None,
        typer.Option("--baseline", help="Baseline run ID (or 'latest') for regression gating."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the suite provider model name."),
    ] = None,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Path to SQLite database file."),
    ] = None,
) -> None:
    """Execute an evaluation suite with live progress and CI/CD regression gating."""
    if not suite_path.exists():
        console.print(f"[red]Suite file not found:[/red] {suite_path}")
        raise typer.Exit(code=2)

    suite = load_eval_suite(suite_path)
    if model:
        suite.provider.model = model

    storage = Storage(db or default_db_path())
    runner = EvalRunner(storage)

    rows_state: dict[str, dict[str, str]] = {
        c.id: {"status": "[dim]queued[/dim]", "score": "-", "latency": "-", "cache": "-"}
        for c in suite.cases
    }

    def _build_live_table() -> Table:
        table = Table(
            title=f"ArbiterEval • {suite.name} ({suite.provider.model})",
            border_style="bright_black",
            header_style="bold cyan",
        )
        table.add_column("Case ID", style="bold white", no_wrap=True)
        table.add_column("Status", justify="center")
        table.add_column("Score", justify="right")
        table.add_column("Latency", justify="right")
        table.add_column("Cache", justify="center")

        for case in suite.cases:
            st = rows_state[case.id]
            table.add_row(case.id, st["status"], st["score"], st["latency"], st["cache"])
        return table

    async def _execute() -> dict:
        with Live(_build_live_table(), console=console, refresh_per_second=12) as live:
            def _on_event(event: EvalEvent) -> None:
                cid = event.payload.get("case_id")
                if event.event_type == "case_started" and cid in rows_state:
                    rows_state[cid]["status"] = "[yellow]running[/yellow]"
                    live.update(_build_live_table())
                elif event.event_type == "case_completed" and cid in rows_state:
                    passed = event.payload.get("passed", False)
                    rows_state[cid] = {
                        "status": "[green]PASS[/green]" if passed else "[red]FAIL[/red]",
                        "score": f"{event.payload.get('weighted_score', 0.0):.3f}",
                        "latency": f"{event.payload.get('latency_ms', 0.0):.0f} ms",
                        "cache": "HIT" if event.payload.get("cache_hit") else "MISS",
                    }
                    live.update(_build_live_table())

            return await runner.run_suite(
                suite,
                use_cache=not no_cache,
                baseline_run_id=baseline,
                on_event=_on_event,
            )

    try:
        result = asyncio.run(_execute())
    except KeyError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    summary = (
        f"[bold]Run ID:[/bold] {result['id']}\n"
        f"[bold]Pass Rate:[/bold] {result['passed_cases']}/{result['total_cases']} "
        f"({result['pass_rate']:.1%})\n"
        f"[bold]Weighted Score:[/bold] {result['weighted_score']:.4f}\n"
        f"[bold]p95 Latency:[/bold] {result['p95_latency_ms']:.1f} ms  |  "
        f"[bold]Total Cost:[/bold] ${result['total_cost_usd']:.6f}\n"
        f"[bold]Cache Hit Ratio:[/bold] {result['cache_hit_ratio']:.1%}"
    )
    border = "red" if result["regression_detected"] else "green"
    console.print(Panel.fit(summary, title="Run Summary", border_style=border))

    if result["regression_detected"]:
        reasons_text = "\n".join(f"• {r}" for r in result["regression_reasons"])
        console.print(
            Panel.fit(
                f"[bold red]REGRESSION GATE FAILED[/bold red]\n{reasons_text}",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)


@app.command()
def arena(
    arena_path: Annotated[Path, typer.Argument(help="Path to the YAML arena tournament file.")],
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass the SQLite SHA-256 response cache."),
    ] = False,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Path to SQLite database file."),
    ] = None,
) -> None:
    """Run a pairwise model tournament and print Bradley-Terry leaderboard with 95% CIs."""
    if not arena_path.exists():
        console.print(f"[red]Arena file not found:[/red] {arena_path}")
        raise typer.Exit(code=2)

    config = load_arena_config(arena_path)
    storage = Storage(db or default_db_path())
    runner = ArenaRunner(storage)

    with console.status(f"[cyan]Running pairwise tournament: {config.name}...[/cyan]"):
        tournament = asyncio.run(runner.run_tournament(config, use_cache=not no_cache))

    table = Table(
        title=f"Pairwise Arena Leaderboard • {tournament['name']} ({tournament['id']})",
        border_style="bright_black",
        header_style="bold magenta",
    )
    table.add_column("Rank", justify="center", style="bold")
    table.add_column("Model", style="bold white")
    table.add_column("Bradley-Terry", justify="right", style="cyan")
    table.add_column("95% CI", justify="center")
    table.add_column("Elo", justify="right")
    table.add_column("W-L-T", justify="center")
    table.add_column("Win Rate", justify="right")

    for row in tournament["ratings"]:
        table.add_row(
            f"#{row['rank']}",
            row["model"],
            f"{row['bradley_terry']:.1f}",
            f"[{row['ci_low']:.1f}, {row['ci_high']:.1f}]",
            f"{row['elo']:.1f}",
            f"{row['wins']}-{row['losses']}-{row['ties']}",
            f"{row['win_rate']:.1%}",
        )

    console.print(table)
    console.print(
        f"[dim]Matches judged: {tournament['total_matches']} | "
        f"Scheduling: {tournament['scheduling']} | Judge: {tournament['judge_model']}[/dim]"
    )


@app.command()
def compare(
    run_a: Annotated[str, typer.Argument(help="Baseline run ID.")],
    run_b: Annotated[str, typer.Argument(help="Candidate run ID.")],
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Path to SQLite database file."),
    ] = None,
) -> None:
    """Compare two evaluation runs side by side and highlight regressed test cases."""
    storage = Storage(db or default_db_path())
    try:
        diff = storage.compare_runs(run_a, run_b)
    except KeyError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    ra = diff["run_a"]
    rb = diff["run_b"]
    deltas = diff["deltas"]

    metrics = Table(title=f"Run Comparison: {run_a} -> {run_b}", header_style="bold cyan")
    metrics.add_column("Metric")
    metrics.add_column(f"Baseline ({ra['model']})", justify="right")
    metrics.add_column(f"Candidate ({rb['model']})", justify="right")
    metrics.add_column("Delta", justify="right")

    def _fmt_delta(val: float, suffix: str = "", invert: bool = False) -> str:
        good = val <= 0 if invert else val >= 0
        color = "green" if good else "red"
        sign = "+" if val > 0 else ""
        return f"[{color}]{sign}{val}{suffix}[/{color}]"

    metrics.add_row(
        "Pass Rate",
        f"{ra['pass_rate']:.1%}",
        f"{rb['pass_rate']:.1%}",
        _fmt_delta(round(deltas["pass_rate_delta"] * 100, 2), "%"),
    )
    metrics.add_row(
        "Weighted Score",
        f"{ra['weighted_score']:.4f}",
        f"{rb['weighted_score']:.4f}",
        _fmt_delta(deltas["weighted_score_delta"]),
    )
    metrics.add_row(
        "p95 Latency",
        f"{ra['p95_latency_ms']:.1f} ms",
        f"{rb['p95_latency_ms']:.1f} ms",
        _fmt_delta(deltas["p95_latency_delta_ms"], " ms", invert=True),
    )
    metrics.add_row(
        "Total Cost",
        f"${ra['total_cost_usd']:.6f}",
        f"${rb['total_cost_usd']:.6f}",
        _fmt_delta(deltas["total_cost_delta_usd"], " USD", invert=True),
    )
    console.print(metrics)

    cases_table = Table(title="Per-Case Deltas", header_style="bold white")
    cases_table.add_column("Case ID")
    cases_table.add_column("Status", justify="center")
    cases_table.add_column("Baseline", justify="right")
    cases_table.add_column("Candidate", justify="right")
    cases_table.add_column("Score Delta", justify="right")

    status_styles = {
        "regressed": "[bold red]REGRESSED[/bold red]",
        "improved": "[bold green]IMPROVED[/bold green]",
        "unchanged": "[dim]unchanged[/dim]",
        "added": "[cyan]added[/cyan]",
        "removed": "[yellow]removed[/yellow]",
    }

    for c in diff["case_diffs"]:
        sa = f"{c['score_a']:.3f}" if c["score_a"] is not None else "-"
        sb = f"{c['score_b']:.3f}" if c["score_b"] is not None else "-"
        sd = f"{c['score_delta']:+.3f}" if c["score_delta"] is not None else "-"
        cases_table.add_row(
            c["case_id"],
            status_styles.get(c["status"], c["status"]),
            sa,
            sb,
            sd,
        )
    console.print(cases_table)


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Server port.")] = 8000,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Path to SQLite database file."),
    ] = None,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Open dashboard URL in default browser."),
    ] = True,
) -> None:
    """Launch the FastAPI dark-mode dashboard and WebSocket server."""
    from arbiter_eval.web.server import create_app

    resolved_db = db or default_db_path()
    url = f"http://{host}:{port}"
    console.print(
        Panel.fit(
            f"[bold cyan]ArbiterEval Dashboard[/bold cyan]\n"
            f"URL: [underline]{url}[/underline]\n"
            f"SQLite WAL DB: {resolved_db}",
            border_style="cyan",
        )
    )
    if open_browser:
        webbrowser.open(url)

    fastapi_app = create_app(db_path=resolved_db)
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
