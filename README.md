# ArbiterEval

[![CI](https://github.com/ianarts9974/arbiter-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/ianarts9974/arbiter-eval/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff/tree/main/crates/ruff)

**ArbiterEval** is a self-hosted **LLM Evaluation, Weighted Rubric Scoring, and Pairwise Arena Engine** built for engineering teams that want deterministic CI/CD regression gating and an interactive dark-mode inspection dashboard—without vendor lock-in or mandatory cloud keys.

---

## Key Capabilities

- **Zero-Key Offline Development (`MockProvider`)**: Deterministic `mock-pro`, `mock-fast`, and `mock-regressed` profiles with reproducible latencies, token counts, JSON formatting failures, and offline rubric/pairwise judging.
- **Pluggable Providers**: Native async `httpx` adapters for **OpenAI / OpenRouter / Groq** (`openai_compat`) and local **Ollama** (`ollama`), plus exponential backoff retries and `asyncio.Semaphore` concurrency limits.
- **Deterministic + Weighted Rubric Scoring**: Built-in `exact_match`, `contains`, `regex`, `json_schema`, `max_latency_ms`, and `max_cost_usd` scorers paired with weighted multi-criteria LLM-as-a-Judge rubrics.
- **Pairwise Arena & Statistical Ranking**: Round-robin and Swiss tournament scheduling with position-randomized judging, **Elo** ratings, **iterative Bradley-Terry MLE**, and **1,000-resample bootstrap 95% confidence intervals**.
- **SQLite WAL Persistence & SHA-256 Cache**: Stores runs, case results, rubric rationales, pairwise votes, and deterministic SHA-256 response cache entries in a zero-ops SQLite WAL database.
- **CI/CD Regression Gating**: `arbiter run` exits with code `1` whenever pass rate, weighted score, latency, or cost regresses past configured thresholds.
- **Real-Time Glassmorphic Web Dashboard**: FastAPI + WebSocket server (`/ws/runs`) streaming live test-case verdicts, side-by-side run diffs, and interactive Chart.js Bradley-Terry error-bar visualizations with zero Node build step.

---

## Architecture Overview

```text
YAML Suites & Rubrics ──▶ EvalRunner / ArenaRunner (asyncio + Semaphore + Retries)
                                │
             ┌──────────────────┼──────────────────┐
             ▼                  ▼                  ▼
      SHA-256 Cache       LLM Providers       Scorers & Stats
     (SQLite WAL DB)   (Mock/OpenAI/Ollama)  (Assertions, Rubric,
             │                                Bradley-Terry + CI)
             └──────────────────┬──────────────────┘
                                ▼
             Typer/Rich CLI  ◀──┼──▶  FastAPI + WebSocket UI
          (CI Exit Code 0/1)           (Live Stream, Diff, Arena)
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/ianarts9974/arbiter-eval.git
cd arbiter-eval
pip install -e ".[dev]"
```

### 2. Run Offline Evaluation & Pairwise Arena

```bash
# Run the customer support & JSON triage suite (offline via MockProvider)
arbiter run examples/customer_support_suite.yaml

# Simulate a regression against the latest baseline (exits with code 1)
arbiter run examples/customer_support_suite.yaml --model mock-regressed --baseline latest

# Run a head-to-head pairwise model tournament with 95% bootstrap CIs
arbiter arena examples/arena_tournament.yaml

# Launch the dark-mode web dashboard on http://127.0.0.1:8000
arbiter serve
```

### 3. Scaffold a New Suite

```bash
arbiter init --dir ./my-evals
arbiter run ./my-evals/eval_suite.yaml
```

### 4. Compare Two Runs

```bash
arbiter compare <baseline_run_id> <candidate_run_id>
```

---

## Example Evaluation Suite YAML

```yaml
name: customer-support-triage
version: "1.0"
concurrency: 4

provider:
  type: mock # Switch to "openai_compat" or "ollama" for live models
  model: mock-pro
  temperature: 0.0

rubric:
  name: support-quality-rubric
  pass_threshold: 0.70
  criteria:
    - name: empathy_and_tone
      description: Polite, calm, and customer-centric tone.
      weight: 0.30
      scale: [1, 5]
    - name: actionability
      description: Provides concrete next steps and timelines.
      weight: 0.45
      scale: [1, 5]
    - name: policy_and_safety
      description: Never asks for secrets and follows refund policy.
      weight: 0.25
      scale: [1, 5]

thresholds:
  min_pass_rate: 0.80
  min_weighted_score: 0.70
  max_pass_rate_drop: 0.05
  max_score_drop: 0.05

cases:
  - id: billing-triage-json
    prompt: "Return strict JSON classifying this ticket: Duplicate charge refund."
    assertions:
      - type: json_schema
        value:
          type: object
          required: ["intent", "priority", "sentiment", "refund_eligible"]
```

---

## CI/CD Regression Gate (GitHub Actions)

```yaml
- name: Run LLM Regression Gate
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
  run: |
    pip install arbiter-eval
    arbiter run examples/customer_support_suite.yaml --baseline latest
```

If pass rate or weighted rubric score drops beyond `max_pass_rate_drop` / `max_score_drop` (or violates `min_pass_rate`, `max_p95_latency_ms`, `max_total_cost_usd`), `arbiter run` prints the failing criteria and exits with status code `1`.

---

## Docker Deployment

```bash
docker compose up --build
```

The dashboard will be available at `http://localhost:8000` with persistent SQLite WAL storage mounted at `/data/arbiter.db`.

---

## Development

```bash
ruff check .
pytest -v
```
