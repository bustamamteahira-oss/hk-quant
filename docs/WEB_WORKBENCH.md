# HK Quant Integrated Research Workbench (v2.0)

`hkrocket serve` merges the research dashboard and the local Python pipeline into one zero-dependency, local-only web application (`127.0.0.1`). You can fetch data, reconcile canonical bars, build `tr_verified`, export Parquet bundles, run Phase 2A-5 studies, trigger fast daily scans, and review the automated paper-tracking ledger directly from the browser.

## Launch

### macOS (Double-Click)
Double-click `start_workbench.command` at the repository root. It starts `.venv/bin/hkrocket serve --host 127.0.0.1 --port ${HKQ_PORT:-8080} --open` and opens the workbench in your default browser.

### Command Line
```bash
.venv/bin/hkrocket serve --host 127.0.0.1 --port 8080 --open
```

Options:
- `--host` (default `127.0.0.1`): keep bound to loopback.
- `--port` (default `8080`): HTTP port.
- `--repo-root` (default `.`): repository root containing `data/`, `dist/`, and `reports/`.
- `--open`: automatically open the browser after startup.

Offline static mode still works: clicking **载入本地目录** or dragging a `reports/phase2a5_surge_study/` folder onto the window loads CSVs without a running backend.

## Tabs

| Tab | Module | Data Sources |
| --- | --- | --- |
| `01` | Research Overview | `ablation_abcd.csv`, `regime_diagnostics.csv`, `market_regime_daily.csv`, latest candidates |
| `02` | Rules & Stops | `ablation_abcd.csv`, `barrier_sensitivity.csv` (fixed 5d/10d/20d vs `rv_20_prev` adaptive stops) |
| `03` | OOS & Nested WF | `walk_forward_comparison.csv`, `yearly_stability.csv`, `nested_walk_forward_g.csv` |
| `04` | Regime & Tiers | `market_regime_daily.csv`, `regime_diagnostics.csv`, `rv_20_tier_diagnostics.csv`, `liquidity_tier_diagnostics.csv` |
| `05` | Grids & Ranker | `ignition_ranker_comparison.csv`, `parameter_grid_{vas,pvb,a2i}.csv`, `surge_score_topk.csv` |
| `06` | Data Quality | `tr_verified_status_counts.csv`, `window_coverage_diagnostics.csv`, `raw_vs_tr_attribution.csv`, `raw_vs_tr_flip_securities.csv` |
| `07` | Watchlist & Paper | `daily_scan_latest.csv`, `latest_candidates_full_market.csv`, `latest_signals_preview.csv`, `paper_track_ledger.csv`, `paper_track_summary.csv`, `web_notes.json`, `manual_observations.json` |
| `08` | Data & Jobs (Zero-CLI) | `/api/workspace`, `/api/jobs/run`, `/api/jobs/<id>`, `/api/jobs/<id>/cancel` |

## Security & Concurrency Model

- **Loopback only**: binds to `127.0.0.1` by default; no broker API, no order execution.
- **Same-origin POST guard**: `POST` requests carrying a non-local `Origin` header are rejected with HTTP `403`.
- **Allowlisted pipeline actions**: `/api/jobs/run` only executes predefined `hkrocket.cli` argv lists (`daily_sync_and_scan`, `daily_scan_only`, `paper_track_backfill`, `run_surge_study`, `export_bundle`, `backfill_bars`, `sync_universe`, `sync_factors`, `sync_hkex_quotations`) — never `shell=True`, never arbitrary CLI pass-through.
- **Path & parameter guards**: directory names, dates, horizons, and numeric bounds are validated with strict regexes and parent-directory resolution checks.
- **Single-active-job lock**: `JobManager` permits only one running subprocess at a time (HTTP `409` on conflict) to prevent DuckDB write-lock contention. Job logs persist to `reports/web_jobs/`.

## Fixes Applied Over Frontend v1.0.0

1. Moved line/bar legends out of canvas edges into wrapping HTML flex containers (`*Legend`).
2. Added auto-scaled Y-axes and explicit `33.33%` break-even / `0%` / `1.0x` dashed reference lines.
3. Fixed heatmap formatting (`signal_count` as integer) and added duplicate-cell collision warnings (`#gridCollisionWarn`).
4. Fixed watchlist filters so blank numeric thresholds never hide rows with `null` `amount`/`vr20_mean`/`persist_amt_5d`.
5. Escaped all default table cells (`esc()`) to prevent HTML/XSS injection.
6. Fixed `#watchFreshness` label to reflect the active candidate source (`daily_scan_latest.csv` vs full market vs Top 50 preview).
7. Upgraded drag-and-drop to recursively walk dropped folders (`webkitGetAsEntry()`).
8. Replaced `Math.min`/`Math.max` spreads with null-safe `finiteMin`/`finiteMax`.
9. Added bubble label collision offsets and hover tooltips (`#chartTooltip`) across canvas charts.
10. Upgraded contract to Schema `2.1.0` (`A–J` + `F_CALM_POOL`), Phase 2A-5 diagnostics (`ignition_ranker_comparison`, `market_regime_daily`, `regime_diagnostics`, `barrier_sensitivity`, `nested_walk_forward_g`), and separated RV20 vs liquidity tables.
11. Added server-backed notes and manual observation persistence with `localStorage` fallback.
12. Replaced static `http.server` launcher with `start_workbench.command` running `hkrocket serve`.

## Data Integrity Rules

- The frontend never recalculates strategy returns, Triple-Barrier labels, adjusted prices, or SurgeScore.
- `stock_code` stays a 5-digit zero-padded string; missing numeric values render as `—`.
- Research metrics report **gross returns only** (no commission, stamp duty, or slippage) and carry delisting survivorship bias.
- Live warning badges use causal `ca_prev_5s` only; `near_ca_5s_posthoc` is never used for live filtering.
