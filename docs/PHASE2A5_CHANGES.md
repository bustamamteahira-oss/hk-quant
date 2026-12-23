# Phase 2A-5 Study Schema & Monitoring Additions (`study_schema_version: 2.1.0`)

Phase 2A-5 is strictly **additive** over Phase 2A-4 (`2.0.0`, `main @ ab5a065`): all 15 Phase 2A-4 CSV filenames remain intact, existing Phase 2A-4 HTML dashboards keep working without breaking changes, and new columns/tables/CLI commands implement P0-1, P0-2, P1-1, and P1-2.

## P0-1: In-Pool Ignition Ranker (`I_IGNITION_RANK_TOP5`, `J_IGNITION_RANK_TOP10`)

- Hard-triggered calm pool: **`F_CALM_POOL`** = `F_PVB_40D_CLEAN & finite(rv_20_prev) & rv_20_prev < 0.06` (added as an unranked ablation control).
- Within `F_CALM_POOL` on each `trade_date`, ranks candidates via symmetric midpoint percentile `(rank - 0.5) / count` (never cross-sectional across banks/blow-offs, never zero-filled on missing inputs):
  - `0.30 * (1 - pct(range_20_prev))` (tighter coil)
  - `0.25 * pct(persist_amt_5d)` (persistent volume)
  - `0.25 * (1 - pct(ret_5d))` (fresh / not overextended)
  - `0.20 * pct(vr40_mean)` (stronger 40-session volume expansion)
- New output: **`ignition_ranker_comparison.csv`** (full-period + Walk-Forward OOS comparison across `F_PVB_40D_CLEAN`, `F_CALM_POOL`, `G_HYBRID_FRESH_IGNITION`, `H_SURGE_SCORE_V2_TOP20`, `I_IGNITION_RANK_TOP5`, `J_IGNITION_RANK_TOP10`).
- `latest_candidates_full_market.csv` and `latest_signals_preview.csv` now include `ignition_rank_score`, `ignition_rank`, `ignition_score_is_complete`, `F_CALM_POOL`, `I_IGNITION_RANK_TOP5`, and `J_IGNITION_RANK_TOP10`.

## P0-2: Fast Daily Scan & Idempotent Paper-Track Ledger

- **`hkrocket daily-scan --bundle <dir>`** (`scripts/run_daily_monitor_local.sh`): uses `min_trade_date` predicate pushdown on Parquet (`~180` calendar days) to reuse `build_unified_surge_features` with exact bit-for-bit parity, outputting `daily_scan_latest.csv`, `daily_scan_YYYY-MM-DD.csv`, and `daily_scan_latest.md` (with causal market regime banner and 5 pre-open checks).
- **`hkrocket paper-track --bundle <dir>`**: maintains `paper_track_ledger.csv` keyed idempotently by `(signal_date, stock_code)` with `record_mode` (`live_recorded` vs `seeded_replay`), `in_cooldown_10s` flagging, and automatic forward backfill of `entry_gap_pct`, `ret_3d_fwd`, `ret_5d_fwd`, `ret_10d_fwd`, `ret_20d_fwd`, `mfe_so_far`, `mae_so_far`, and exact Triple-Barrier resolution (`complete_upper_hit` / `complete_lower_hit` with opening gap-through priority / `complete_ambiguous_same_day` / `complete_timeout` / `open`), plus `paper_track_summary.csv` and `paper_track_summary.md`.

## P1-1: Causal Market Regime Switch & Fast-Surge / Adaptive Stop-Loss

- **`market_regime_daily.csv`** & **`regime_diagnostics.csv`**: strictly causal daily liquid-universe (`active_days_20 >= 10`, `amt_med20 >= 500k`, `raw_close >= 0.10`) breadth (`mkt_breadth_above_ma20`, `mkt_breadth_pos20`) and equal-weight trend index (`mkt_ew_idx > mkt_ew_idx_ma60`), comparing `ON` vs `OFF` across full period and weak-regime years (`2022/2023/2026`).
- **`barrier_sensitivity.csv`**: evaluates fast-surge horizons (`h5 +15%/-8%`, `h5 +15%/-10%`, `h10 +20%/-10%`, `h10 +20%/-12%`), primary fixed (`h20 +30%/-15%`), and volatility-adaptive stop-loss/take-profit barriers driven strictly by causal `rv_20_prev` (`sl_vol4x_08_20`, `sl_vol5x_10_25`, `vol_sym_pt8x_sl4x`) alongside each config's exact `breakeven_u_over_ul` and `edge_vs_breakeven_pp`.

## P1-2: Nested Purged Walk-Forward & Missing Attribution Columns

- **`rv_20_tier_diagnostics.csv`** adds: `tier_baseline_lower_rate`, `tier_baseline_timeout_rate`, `tier_baseline_u_over_ul`, `tier_baseline_gross_return_mean`.
- **`walk_forward_comparison.csv`** adds: `test_baseline_upper_rate`, `test_baseline_lower_rate`, `test_baseline_u_over_ul`, `test_baseline_gross_return_mean`, `lift_vs_test_baseline`.
- **`nested_walk_forward_g.csv`**: evaluates a 54-config grid around `G` (`breakout_days in {20,40}`, `range_20_max in {0.25,0.40,0.60}`, `persist_5d_min in {1,2,3}`, `ret_5d_max in {0.20,0.35,0.60}`), selecting winners **strictly inside each fold's purged training indices** (`nested_best_u_over_ul`, `nested_best_gross_ret`) and testing untouched on `fold.test_indices` against `fixed_anchor_G_HYBRID_FRESH_IGNITION`, exposing `train_to_test_u_over_ul_gap` and `train_to_test_gross_gap`.
