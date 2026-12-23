# Phase 2A-4 Study Schema & Methodology Changes (`study_schema_version: 2.0.0`)

This document summarizes all breaking and additive changes from Phase 2A-3 (`1.0.0`, `main @ a95ca38`) to Phase 2A-4 (`2.0.0`), addressing external audit review feedback on window definitions, causal vs post-hoc flags, missing score handling, and `raw` vs `tr_verified` attribution.

## Breaking / Renamed Fields & Files

| Phase 2A-3 | Phase 2A-4 | Reason |
|---|---|---|
| `ROWS BETWEEN k PRECEDING AND 1 PRECEDING` & `LAG(close, k)` | `RANGE BETWEEN k PRECEDING AND 1 PRECEDING` & `RANGE BETWEEN k PRECEDING AND k PRECEDING` on integer XHKG `session_index` | Fixes window stretching across suspensions/missing trading days. Partial windows now return `NULL`. |
| `near_ca_5s` | Split into **`ca_prev_5s`** (causal: `[sidx - 5, sidx]`) and **`near_ca_5s_posthoc`** (post-hoc diagnostic: `[sidx - 5, sidx + 5]`) | Prevents a post-hoc diagnostic column from being mistaken for a live executable filter. |
| `scope = "ex_ca_resume"` | `scope = "ex_ca_resume_posthoc"` (`scope_note = "posthoc_diagnostic_only"`) | Explicitly labels post-hoc robustness slices. |
| `raw_vs_tr_diff_summary.csv` | **`tr_verified_status_counts.csv`** | Honest naming: counts `tr_status` per security from `tr_verified_coverage.parquet`. |
| `SurgeScore` missing components filled with `0.0` | `score_valid_components` (0..5), `score_is_complete` (bool); incomplete rows get `NaN` and are excluded from ranking | Avoids misreading missing lookback features as low scores. |

## Additive Outputs & Columns

- **`window_coverage_diagnostics.csv`**: Full/partial/empty window row counts for `5/10/20/40` XHKG session lookbacks.
- **`raw_vs_tr_attribution.csv`** & **`raw_vs_tr_flip_securities.csv`**: Genuine `raw` vs `tr_verified` Triple-Barrier outcome comparison (`common_complete_rows`, `outcome_flip_count`, `outcome_flip_rate`, `raw_gross_return_mean` vs `tr_gross_return_mean`, sliced by `ca_window_20s_posthoc` vs `far_from_ca_posthoc`).
- **`rv_20_tier_diagnostics.csv`**: Strategy and baseline outcomes stratified by prior 20-XHKG-session realized daily return volatility (`rv_20_prev`).
- **`latest_candidates_full_market.csv`**: Uncapped full-market latest-session candidate pool (every security triggering `C`/`D`/`F`/`G`/`H`).
- **New metrics on summary tables & Walk-Forward**: `u_over_ul`, `barrier_ev_proxy`, `gross_return_mean`, `gross_return_median`, `timeout_return_mean` (plus `evaluation_scope = "exploratory_in_sample_full_period"` on `parameter_grid_*.csv` and `"fixed_rule_walk_forward_oos"` on `walk_forward_comparison.csv`).
- **New fixed challenger rules (evaluated identically on the same Walk-Forward folds)**:
  - `F_PVB_40D_CLEAN`: `PVB 40D` (`vr20_mean >= 2`, `amt >= 1M`, `active_days_20 >= 10`, `raw_close >= 0.10`, `close_pos >= 0.70`).
  - `G_HYBRID_FRESH_IGNITION`: `F_PVB_40D_CLEAN` + `persist_amt_5d >= 3` + `range_20_prev <= 0.40` + `ret_5d <= 0.35`.
  - `H_SURGE_SCORE_V2_TOP20`: Cross-sectional rank (`0.25 S_brk40 + 0.20 S_vr40 + 0.20 S_persist + 0.15 S_amt + 0.20 S_calm_fresh`) within `amt >= 1M & active_days_20 >= 10 & raw_close >= 0.10 & score_v2_is_complete`.
