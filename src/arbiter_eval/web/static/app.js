/* ArbiterEval Real-Time Dashboard Frontend */

const state = {
  runs: [],
  selectedRunId: null,
  liveCases: new Map(),
  liveRunMeta: null,
  diffData: null,
  selectedDiffCaseId: null,
  tournaments: [],
  activeTournament: null,
  btChart: null,
  ws: null,
};

function escapeHtml(raw) {
  if (raw === null || raw === undefined) return "";
  return String(raw)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtPct(v) {
  if (v === null || v === undefined) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

function fmtScore(v) {
  if (v === null || v === undefined) return "—";
  return Number(v).toFixed(3);
}

function fmtMs(v) {
  if (v === null || v === undefined) return "—";
  return `${Number(v).toFixed(1)} ms`;
}

function fmtUsd(v) {
  if (v === null || v === undefined) return "—";
  return `$${Number(v).toFixed(5)}`;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`HTTP ${res.status}: ${body}`);
  }
  return res.json();
}

// ── Tabs ─────────────────────────────────────────────────────────────────────
function setupTabs() {
  const buttons = document.querySelectorAll(".nav-tab");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      panels.forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      if (target === "arena" && state.activeTournament) {
        renderArenaChart(state.activeTournament);
      }
    });
  });
}

// ── WebSocket Live Stream ────────────────────────────────────────────────────
function connectWebSocket() {
  const pill = document.getElementById("ws-pill");
  const label = document.getElementById("ws-label");
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/ws/runs`;

  const ws = new WebSocket(wsUrl);
  state.ws = ws;

  ws.onopen = () => {
    pill.className = "status-pill status-live";
    label.textContent = "WS Live";
  };

  ws.onclose = () => {
    pill.className = "status-pill status-offline";
    label.textContent = "WS Reconnecting";
    setTimeout(connectWebSocket, 2000);
  };

  ws.onerror = () => {
    pill.className = "status-pill status-offline";
    label.textContent = "WS Error";
  };

  ws.onmessage = async (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }
    await handleLiveEvent(msg);
  };
}

async function handleLiveEvent(msg) {
  const { event_type: type, run_id: runId, payload } = msg;
  const badge = document.getElementById("live-run-badge");
  const subtitle = document.getElementById("stream-subtitle");

  if (type === "run_started") {
    state.liveCases.clear();
    state.liveRunMeta = { runId, ...payload };
    badge.className = "badge badge-info";
    badge.textContent = `Running ${payload.model}`;
    subtitle.textContent = `${payload.suite_name} • ${runId} (${payload.total_cases} cases)`;
    renderLiveStreamTable();
  } else if (type === "case_started") {
    state.liveCases.set(payload.case_id, {
      case_id: payload.case_id,
      status: "running",
      weighted_score: null,
      latency_ms: null,
      cache_hit: false,
    });
    renderLiveStreamTable();
  } else if (type === "case_completed") {
    state.liveCases.set(payload.case_id, {
      case_id: payload.case_id,
      status: payload.passed ? "pass" : "fail",
      weighted_score: payload.weighted_score,
      latency_ms: payload.latency_ms,
      cache_hit: payload.cache_hit,
    });
    renderLiveStreamTable();
  } else if (type === "run_completed") {
    badge.className = payload.regression_detected ? "badge badge-fail" : "badge badge-pass";
    badge.textContent = payload.regression_detected ? "Regressed" : "Completed";
    subtitle.textContent = `Finished ${runId} • Pass ${fmtPct(payload.pass_rate)} • Score ${fmtScore(payload.weighted_score)}`;
    await loadRuns();
    await inspectRun(runId);
  } else if (type === "arena_completed") {
    await loadArena();
  }
}

function renderLiveStreamTable() {
  const tbody = document.getElementById("live-stream-body");
  if (state.liveCases.size === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">Waiting for cases…</td></tr>`;
    return;
  }

  const rows = [];
  for (const item of state.liveCases.values()) {
    let badge = `<span class="badge badge-warn">Running</span>`;
    if (item.status === "pass") badge = `<span class="badge badge-pass">Pass</span>`;
    if (item.status === "fail") badge = `<span class="badge badge-fail">Fail</span>`;

    const cacheTag =
      item.status === "running"
        ? "—"
        : item.cache_hit
          ? `<span class="badge badge-info">HIT</span>`
          : `<span class="badge badge-muted">MISS</span>`;

    rows.push(`
      <tr>
        <td class="mono">${escapeHtml(item.case_id)}</td>
        <td>${badge}</td>
        <td class="num">${fmtScore(item.weighted_score)}</td>
        <td class="num">${fmtMs(item.latency_ms)}</td>
        <td>${cacheTag}</td>
      </tr>
    `);
  }
  tbody.innerHTML = rows.join("");
}

// ── KPI Overview Bar ─────────────────────────────────────────────────────────
function updateOverviewBar(run) {
  if (!run) return;
  document.getElementById("kpi-pass-rate").textContent = fmtPct(run.pass_rate);
  document.getElementById("kpi-pass-meta").textContent =
    `${run.passed_cases}/${run.total_cases} cases • ${run.model}`;

  document.getElementById("kpi-weighted-score").textContent = fmtScore(run.weighted_score);
  document.getElementById("kpi-score-meta").textContent = `${run.suite_name} v${run.suite_version}`;

  document.getElementById("kpi-p95-latency").textContent = fmtMs(run.p95_latency_ms);
  document.getElementById("kpi-latency-meta").textContent = `Avg ${fmtMs(run.avg_latency_ms)}`;

  document.getElementById("kpi-total-cost").textContent = fmtUsd(run.total_cost_usd);
  document.getElementById("kpi-cost-meta").textContent = `Provider: ${run.provider_type}`;

  document.getElementById("kpi-cache-ratio").textContent = fmtPct(run.cache_hit_ratio);
  document.getElementById("kpi-cache-meta").textContent =
    `${run.cache_hits}/${run.total_cases} cache hits`;
}

// ── Examples & Trigger Form ──────────────────────────────────────────────────
async function loadExamples() {
  const data = await fetchJson("/api/examples");
  const select = document.getElementById("suite-select");
  const suites = data.suites && data.suites.length ? data.suites : ["examples/customer_support_suite.yaml"];
  select.innerHTML = suites
    .map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`)
    .join("");
}

function setupTriggerForm() {
  const form = document.getElementById("trigger-form");
  const btn = document.getElementById("trigger-btn");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const suitePath = document.getElementById("suite-select").value;
    const model = document.getElementById("model-select").value || null;
    const baseline = document.getElementById("baseline-select").value || null;
    const useCache = document.getElementById("use-cache-toggle").checked;

    btn.disabled = true;
    btn.textContent = "Launching…";
    try {
      await fetchJson("/api/trigger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          suite_path: suitePath,
          model,
          baseline_run_id: baseline,
          use_cache: useCache,
          sync: false,
        }),
      });
    } catch (err) {
      alert(`Failed to trigger run: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Launch Evaluation";
    }
  });
}

// ── Run History & Inspector ──────────────────────────────────────────────────
async function loadRuns() {
  const data = await fetchJson("/api/runs?limit=50");
  state.runs = data.runs || [];
  renderRunHistory();
  populateRunSelectors();

  if (state.runs.length > 0) {
    const active = state.runs.find((r) => r.id === state.selectedRunId) || state.runs[0];
    updateOverviewBar(active);
    if (!state.selectedRunId) {
      await inspectRun(active.id);
    }
  }
}

function renderRunHistory() {
  const tbody = document.getElementById("runs-history-body");
  if (!state.runs.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No runs recorded yet.</td></tr>`;
    return;
  }

  tbody.innerHTML = state.runs
    .map((r) => {
      const selected = r.id === state.selectedRunId ? "selected-row" : "";
      let badge = `<span class="badge badge-pass">Pass</span>`;
      if (r.status === "regressed" || r.regression_detected) {
        badge = `<span class="badge badge-fail">Regressed</span>`;
      } else if (r.status === "running") {
        badge = `<span class="badge badge-warn">Running</span>`;
      }

      return `
        <tr class="${selected}" data-run-id="${escapeHtml(r.id)}">
          <td>
            <div class="mono" style="font-size:12px">${escapeHtml(r.id)}</div>
            <div style="font-size:11.5px;color:var(--text-muted)">${escapeHtml(r.suite_name)}</div>
          </td>
          <td class="mono">${escapeHtml(r.model)}</td>
          <td>${badge}</td>
          <td class="num">${fmtPct(r.pass_rate)}</td>
          <td class="num">${fmtScore(r.weighted_score)}</td>
          <td class="num">${fmtMs(r.p95_latency_ms)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-run-id]").forEach((row) => {
    row.addEventListener("click", async () => {
      await inspectRun(row.dataset.runId);
    });
  });
}

async function inspectRun(runId) {
  state.selectedRunId = runId;
  renderRunHistory();

  const run = await fetchJson(`/api/runs/${encodeURIComponent(runId)}`);
  updateOverviewBar(run);

  document.getElementById("inspector-run-id").textContent = run.id;
  document.getElementById("inspector-subtitle").textContent =
    `${run.suite_name} • Model: ${run.model} • ${run.passed_cases}/${run.total_cases} passed`;

  const regPill = document.getElementById("inspector-regression-pill");
  if (run.regression_detected) {
    regPill.innerHTML = `<span class="badge badge-fail" title="${escapeHtml(run.regression_reasons.join(" | "))}">Regression Gate Failed</span>`;
  } else {
    regPill.innerHTML = `<span class="badge badge-pass">Gate Clean</span>`;
  }

  const list = document.getElementById("inspector-cases-list");
  if (!run.cases || !run.cases.length) {
    list.innerHTML = `<div class="empty-hint">No case results found for this run.</div>`;
    return;
  }

  list.innerHTML = run.cases
    .map((c) => {
      const verdictBadge = c.passed
        ? `<span class="badge badge-pass">Pass</span>`
        : `<span class="badge badge-fail">Fail</span>`;
      const cacheBadge = c.cache_hit
        ? `<span class="badge badge-info">Cache Hit</span>`
        : "";
      const assertionsHtml = (c.assertions || [])
        .map(
          (a) => `
          <div class="criterion-card">
            <div class="criterion-top">
              <span class="mono">${escapeHtml(a.name)}</span>
              <span class="badge ${a.passed ? "badge-pass" : "badge-fail"}">${a.passed ? "PASS" : "FAIL"}</span>
            </div>
            <div class="criterion-rationale">${escapeHtml(a.details)}</div>
          </div>`
        )
        .join("");

      const rubricHtml =
        c.rubric_details && c.rubric_details.criteria_scores
          ? c.rubric_details.criteria_scores
              .map(
                (cr) => `
                <div class="criterion-card">
                  <div class="criterion-top">
                    <span>${escapeHtml(cr.criterion)} <span class="muted-tag">w=${cr.weight}</span></span>
                    <span class="mono">${cr.score}/${cr.max_score}</span>
                  </div>
                  <div class="criterion-rationale">${escapeHtml(cr.rationale)}</div>
                </div>`
              )
              .join("")
          : "";

      return `
        <details class="case-item">
          <summary>
            <div class="case-item-left">
              ${verdictBadge}
              <span class="mono" style="font-weight:600">${escapeHtml(c.case_id)}</span>
              ${cacheBadge}
            </div>
            <div class="case-item-right mono">
              <span>Score ${fmtScore(c.weighted_score)}</span>
              <span>${fmtMs(c.latency_ms)}</span>
              <span>${fmtUsd(c.cost_usd)}</span>
            </div>
          </summary>
          <div class="case-body">
            <div>
              <div class="block-label">Prompt</div>
              <pre class="code-block">${escapeHtml(c.prompt)}</pre>
            </div>
            <div>
              <div class="block-label">Model Response</div>
              <pre class="code-block">${escapeHtml(c.error ? `ERROR: ${c.error}` : c.response_text)}</pre>
            </div>
            ${
              assertionsHtml
                ? `<div><div class="block-label">Deterministic Assertions</div><div class="criteria-grid">${assertionsHtml}</div></div>`
                : ""
            }
            ${
              rubricHtml
                ? `<div><div class="block-label">Rubric Criteria (${escapeHtml(c.rubric_details.judge_model)})</div><div class="criteria-grid">${rubricHtml}</div></div>`
                : ""
            }
          </div>
        </details>
      `;
    })
    .join("");
}

// ── Run Diff & Inspector ─────────────────────────────────────────────────────
function populateRunSelectors() {
  const baselineSelect = document.getElementById("baseline-select");
  const currentBase = baselineSelect.value;
  baselineSelect.innerHTML = [
    `<option value="">None</option>`,
    `<option value="latest">Latest run for suite</option>`,
    ...state.runs.map(
      (r) =>
        `<option value="${escapeHtml(r.id)}">${escapeHtml(r.id)} (${escapeHtml(r.model)} • ${fmtPct(r.pass_rate)})</option>`
    ),
  ].join("");
  if (currentBase) baselineSelect.value = currentBase;

  const selA = document.getElementById("diff-run-a");
  const selB = document.getElementById("diff-run-b");
  const prevA = selA.value;
  const prevB = selB.value;

  const opts = state.runs
    .map(
      (r) =>
        `<option value="${escapeHtml(r.id)}">${escapeHtml(r.id)} — ${escapeHtml(r.model)} (${fmtPct(r.pass_rate)})</option>`
    )
    .join("");

  selA.innerHTML = opts;
  selB.innerHTML = opts;

  if (state.runs.length >= 2) {
    selA.value = prevA && state.runs.some((r) => r.id === prevA) ? prevA : state.runs[1].id;
    selB.value = prevB && state.runs.some((r) => r.id === prevB) ? prevB : state.runs[0].id;
  } else if (state.runs.length === 1) {
    selA.value = state.runs[0].id;
    selB.value = state.runs[0].id;
  }
}

async function compareSelectedRuns() {
  const runA = document.getElementById("diff-run-a").value;
  const runB = document.getElementById("diff-run-b").value;
  if (!runA || !runB) return;

  const diff = await fetchJson(
    `/api/compare?run_a=${encodeURIComponent(runA)}&run_b=${encodeURIComponent(runB)}`
  );
  state.diffData = diff;
  renderDiffDeltas(diff);
  renderDiffCases(diff);

  if (diff.case_diffs && diff.case_diffs.length > 0) {
    const first = diff.regressed_cases[0] || diff.case_diffs[0];
    renderDiffDetail(first);
  }
}

function renderDiffDeltas(diff) {
  const d = diff.deltas;
  const grid = document.getElementById("diff-deltas-grid");

  const tile = (label, val, suffix, invert = false) => {
    const good = invert ? val <= 0 : val >= 0;
    const cls = val === 0 ? "" : good ? "text-emerald" : "text-rose";
    const sign = val > 0 ? "+" : "";
    return `
      <div class="delta-tile">
        <div class="metric-label">${label}</div>
        <div class="delta-val ${cls}">${sign}${val}${suffix}</div>
      </div>
    `;
  };

  grid.innerHTML = [
    tile("Pass Rate Delta", Number((d.pass_rate_delta * 100).toFixed(2)), "%"),
    tile("Weighted Score Delta", d.weighted_score_delta, ""),
    tile("p95 Latency Delta", d.p95_latency_delta_ms, " ms", true),
    tile("Total Cost Delta", d.total_cost_delta_usd, " USD", true),
  ].join("");
}

function renderDiffCases(diff) {
  const tbody = document.getElementById("diff-cases-body");
  if (!diff.case_diffs.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No cases to compare.</td></tr>`;
    return;
  }

  tbody.innerHTML = diff.case_diffs
    .map((c) => {
      let badge = `<span class="badge badge-muted">Unchanged</span>`;
      if (c.status === "regressed") badge = `<span class="badge badge-fail">Regressed</span>`;
      if (c.status === "improved") badge = `<span class="badge badge-pass">Improved</span>`;
      if (c.status === "added") badge = `<span class="badge badge-info">Added</span>`;
      if (c.status === "removed") badge = `<span class="badge badge-warn">Removed</span>`;

      const deltaVal = c.score_delta !== null ? `${c.score_delta >= 0 ? "+" : ""}${c.score_delta.toFixed(3)}` : "—";
      const deltaClass =
        c.score_delta === null ? "" : c.score_delta < -0.02 ? "text-rose" : c.score_delta > 0.02 ? "text-emerald" : "";

      return `
        <tr data-case-id="${escapeHtml(c.case_id)}" class="${c.case_id === state.selectedDiffCaseId ? "selected-row" : ""}">
          <td class="mono">${escapeHtml(c.case_id)}</td>
          <td>${badge}</td>
          <td class="num">${fmtScore(c.score_a)}</td>
          <td class="num">${fmtScore(c.score_b)}</td>
          <td class="num ${deltaClass}">${deltaVal}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-case-id]").forEach((row) => {
    row.addEventListener("click", () => {
      const target = diff.case_diffs.find((item) => item.case_id === row.dataset.caseId);
      if (target) renderDiffDetail(target);
    });
  });
}

function renderDiffDetail(c) {
  state.selectedDiffCaseId = c.case_id;
  if (state.diffData) renderDiffCases(state.diffData);

  document.getElementById("diff-detail-title").textContent =
    `Case: ${c.case_id} (${c.status.toUpperCase()})`;

  const renderRubricList = (rubric) => {
    if (!rubric || !rubric.criteria_scores) {
      return `<div class="empty-hint" style="padding:10px">No rubric details.</div>`;
    }
    return rubric.criteria_scores
      .map(
        (cr) => `
        <div class="criterion-card">
          <div class="criterion-top">
            <span>${escapeHtml(cr.criterion)}</span>
            <span class="mono">${cr.score}/${cr.max_score}</span>
          </div>
          <div class="criterion-rationale">${escapeHtml(cr.rationale)}</div>
        </div>`
      )
      .join("");
  };

  document.getElementById("diff-detail-content").innerHTML = `
    <div>
      <div class="block-label">Prompt</div>
      <pre class="code-block">${escapeHtml(c.prompt)}</pre>
    </div>
    <div class="response-compare-grid">
      <div>
        <div class="block-label">Baseline Output (Score ${fmtScore(c.score_a)})</div>
        <pre class="code-block">${escapeHtml(c.response_a || "—")}</pre>
      </div>
      <div>
        <div class="block-label">Candidate Output (Score ${fmtScore(c.score_b)})</div>
        <pre class="code-block">${escapeHtml(c.response_b || "—")}</pre>
      </div>
    </div>
    <div class="response-compare-grid">
      <div>
        <div class="block-label">Baseline Rubric Rationales</div>
        <div style="display:flex;flex-direction:column;gap:8px">${renderRubricList(c.rubric_a)}</div>
      </div>
      <div>
        <div class="block-label">Candidate Rubric Rationales</div>
        <div style="display:flex;flex-direction:column;gap:8px">${renderRubricList(c.rubric_b)}</div>
      </div>
    </div>
  `;
}

// ── Pairwise Arena ───────────────────────────────────────────────────────────
async function loadArena(tournamentId = null) {
  const qs = tournamentId ? `?tournament_id=${encodeURIComponent(tournamentId)}` : "";
  const data = await fetchJson(`/api/arena${qs}`);
  state.tournaments = data.tournaments || [];
  state.activeTournament = data.tournament || null;

  const select = document.getElementById("tournament-select");
  select.innerHTML = state.tournaments.length
    ? state.tournaments
        .map(
          (t) =>
            `<option value="${escapeHtml(t.id)}">${escapeHtml(t.name)} (${escapeHtml(t.id)})</option>`
        )
        .join("")
    : `<option value="">No tournaments yet</option>`;

  if (state.activeTournament) {
    select.value = state.activeTournament.id;
    renderArena(state.activeTournament);
  }
}

function renderArena(tournament) {
  document.getElementById("arena-meta-tag").textContent =
    `${tournament.total_matches} matches • judge: ${tournament.judge_model}`;

  const tbody = document.getElementById("arena-leaderboard-body");
  tbody.innerHTML = tournament.ratings
    .map(
      (r) => `
      <tr>
        <td class="mono" style="font-weight:700">#${r.rank}</td>
        <td class="mono" style="font-weight:600">${escapeHtml(r.model)}</td>
        <td class="num" style="color:var(--sky);font-weight:600">${r.bradley_terry.toFixed(1)}</td>
        <td class="mono" style="color:var(--text-secondary)">[${r.ci_low.toFixed(1)}, ${r.ci_high.toFixed(1)}]</td>
        <td class="num">${r.elo.toFixed(1)}</td>
        <td class="mono">${r.wins}-${r.losses}-${r.ties}</td>
        <td class="num">${fmtPct(r.win_rate)}</td>
      </tr>
    `
    )
    .join("");

  renderArenaChart(tournament);
  renderWinMatrix(tournament);
  renderArenaVotes(tournament);
}

function renderArenaChart(tournament) {
  if (typeof Chart === "undefined") return;
  const canvas = document.getElementById("bt-chart");
  if (!canvas) return;

  if (state.btChart) {
    state.btChart.destroy();
  }

  const ratings = tournament.ratings || [];
  const labels = ratings.map((r) => r.model);
  const scores = ratings.map((r) => r.bradley_terry);
  const ciLow = ratings.map((r) => r.ci_low);
  const ciHigh = ratings.map((r) => r.ci_high);

  const minVal = Math.min(...ciLow, 900) - 30;
  const maxVal = Math.max(...ciHigh, 1100) + 30;

  const ciWhiskerPlugin = {
    id: "ciWhiskerPlugin",
    afterDatasetsDraw(chart) {
      const { ctx, scales } = chart;
      const xScale = scales.x;
      const meta = chart.getDatasetMeta(0);
      ctx.save();
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 2;

      meta.data.forEach((bar, i) => {
        const y = bar.y;
        const x1 = xScale.getPixelForValue(ciLow[i]);
        const x2 = xScale.getPixelForValue(ciHigh[i]);

        ctx.beginPath();
        ctx.moveTo(x1, y);
        ctx.lineTo(x2, y);
        ctx.moveTo(x1, y - 6);
        ctx.lineTo(x1, y + 6);
        ctx.moveTo(x2, y - 6);
        ctx.lineTo(x2, y + 6);
        ctx.stroke();

        ctx.fillStyle = "#38bdf8";
        ctx.beginPath();
        ctx.arc(bar.x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.restore();
    },
  };

  state.btChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Bradley-Terry Rating",
          data: scores,
          backgroundColor: ratings.map((_, idx) =>
            idx === 0
              ? "rgba(16, 185, 129, 0.45)"
              : idx === 1
                ? "rgba(56, 189, 248, 0.4)"
                : "rgba(244, 63, 94, 0.4)"
          ),
          borderColor: ratings.map((_, idx) =>
            idx === 0 ? "#10b981" : idx === 1 ? "#38bdf8" : "#f43f5e"
          ),
          borderWidth: 1.5,
          borderRadius: 6,
          barThickness: 26,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const i = ctx.dataIndex;
              return `BT: ${scores[i].toFixed(1)} (95% CI: ${ciLow[i].toFixed(1)} – ${ciHigh[i].toFixed(1)})`;
            },
          },
        },
      },
      scales: {
        x: {
          min: Math.floor(minVal / 10) * 10,
          max: Math.ceil(maxVal / 10) * 10,
          grid: { color: "rgba(255,255,255,0.06)" },
          ticks: { color: "#94a3b8", font: { family: "JetBrains Mono", size: 11 } },
        },
        y: {
          grid: { display: false },
          ticks: { color: "#f1f5f9", font: { family: "JetBrains Mono", size: 12 } },
        },
      },
    },
    plugins: [ciWhiskerPlugin],
  });
}

function renderWinMatrix(tournament) {
  const container = document.getElementById("win-matrix-container");
  const models = (tournament.ratings || []).map((r) => r.model);
  const matrix = tournament.win_matrix || {};

  if (!models.length) {
    container.innerHTML = `<div class="empty-hint">No matrix data.</div>`;
    return;
  }

  const head = `<tr><th>Model \\ vs</th>${models.map((m) => `<th>${escapeHtml(m)}</th>`).join("")}</tr>`;
  const body = models
    .map((rowModel) => {
      const cells = models
        .map((colModel) => {
          if (rowModel === colModel) {
            return `<td class="matrix-self">—</td>`;
          }
          const cell = (matrix[rowModel] && matrix[rowModel][colModel]) || {};
          const wr = cell.win_rate;
          if (wr === null || wr === undefined) {
            return `<td>—</td>`;
          }
          const pct = (wr * 100).toFixed(0);
          let bg = "rgba(245, 158, 11, 0.14)";
          if (wr >= 0.65) bg = "rgba(16, 185, 129, 0.22)";
          else if (wr <= 0.35) bg = "rgba(244, 63, 94, 0.22)";
          return `<td style="background:${bg}">${pct}%<div style="font-size:10px;color:var(--text-muted)">${cell.wins}W-${cell.losses}L-${cell.ties}T</div></td>`;
        })
        .join("");
      return `<tr><th>${escapeHtml(rowModel)}</th>${cells}</tr>`;
    })
    .join("");

  container.innerHTML = `<table class="matrix-table"><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

function renderArenaVotes(tournament) {
  const container = document.getElementById("arena-votes-list");
  const votes = tournament.votes || [];
  if (!votes.length) {
    container.innerHTML = `<div class="empty-hint">No pairwise votes recorded.</div>`;
    return;
  }

  container.innerHTML = votes
    .slice(0, 24)
    .map((v) => {
      const winnerLabel =
        v.winner === "A"
          ? `${v.model_a} wins`
          : v.winner === "B"
            ? `${v.model_b} wins`
            : "Tie";
      const badgeCls = v.winner === "TIE" ? "badge-warn" : "badge-pass";
      return `
        <div class="vote-card">
          <div class="vote-head">
            <span class="mono">${escapeHtml(v.prompt_id)}: <strong>${escapeHtml(v.model_a)}</strong> vs <strong>${escapeHtml(v.model_b)}</strong></span>
            <span class="badge ${badgeCls}">${escapeHtml(winnerLabel)}</span>
          </div>
          <div class="vote-rationale">${escapeHtml(v.rationale)}</div>
        </div>
      `;
    })
    .join("");
}

// ── Bootstrapping ────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  setupTriggerForm();
  connectWebSocket();

  document.getElementById("refresh-runs-btn").addEventListener("click", loadRuns);
  document.getElementById("compare-btn").addEventListener("click", compareSelectedRuns);
  document.getElementById("tournament-select").addEventListener("change", (e) => {
    if (e.target.value) loadArena(e.target.value);
  });

  document.getElementById("run-arena-btn").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = "Running Tournament…";
    try {
      await fetchJson("/api/arena/trigger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ arena_path: "examples/arena_tournament.yaml", sync: true }),
      });
      await loadArena();
    } catch (err) {
      alert(`Arena error: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Arena Tournament";
    }
  });

  await Promise.all([loadExamples(), loadRuns(), loadArena()]);
  if (state.runs.length >= 2) {
    await compareSelectedRuns();
  }
});
