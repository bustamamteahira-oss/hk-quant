from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from hkrocket.cli import _run, build_parser
from hkrocket.research.touch_study import (
    _compute_forward_mfe_matrices,
    _eval_path_quality,
    run_touch_study,
)


def _make_synthetic_panel(n_stocks: int = 12, n_days: int = 180) -> tuple[pd.DataFrame, dict[int, date]]:
    rng = np.random.default_rng(123)
    start = date(2024, 1, 2)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    sidx_to_date = {i: d for i, d in enumerate(dates)}

    rows: list[dict] = []
    for s in range(n_stocks):
        code = f"{s + 1:05d}"
        px = 2.0 + 0.1 * s
        for i, d in enumerate(dates):
            # Inject clean multi-day volume ignitions followed by real upside surges.
            surge = (i % 25 == 10)
            after_surge = (i % 25 in (11, 12, 13))
            ret = rng.normal(0.0, 0.015)
            if surge:
                o, c = px, px * 1.03
                h, low = c * 1.01, o * 0.99
                vol, amt = 4_000_000.0, 8_000_000.0
            elif after_surge:
                o = px
                c = px * 1.08
                h = c * 1.02
                low = o * 0.99
                vol, amt = 2_000_000.0, 4_000_000.0
            else:
                o = px
                c = max(0.2, px * (1.0 + ret))
                h = max(o, c) * 1.01
                low = min(o, c) * 0.99
                vol, amt = 1_000_000.0, 2_000_000.0
            px = c
            rows.append({
                "stock_code": code,
                "trade_date": d,
                "session_index": i,
                "board": "Main Board",
                "raw_open": o,
                "raw_high": h,
                "raw_low": low,
                "raw_close": c,
                "tr_open": o,
                "tr_high": h,
                "tr_low": low,
                "tr_close": c,
                "volume": vol,
                "amount": amt,
                "active_days_20": 20,
                "vr5_mean": 3.5 if surge else 1.0,
                "vr5_med": 3.5 if surge else 1.0,
                "vr10_mean": 3.5 if surge else 1.0,
                "vr10_med": 3.5 if surge else 1.0,
                "vr20_mean": 3.5 if surge else 1.0,
                "vr20_med": 3.5 if surge else 1.0,
                "vr40_mean": 3.5 if surge else 1.0,
                "vr40_med": 3.5 if surge else 1.0,
                "ar5_med": 3.5 if surge else 1.0,
                "ar10_med": 3.5 if surge else 1.0,
                "ar20_med": 3.5 if surge else 1.0,
                "ar40_med": 3.5 if surge else 1.0,
                "amount_median_20": 2_000_000.0,
                "breakout_10": bool(surge),
                "breakout_20": bool(surge),
                "breakout_40": bool(surge),
                "high_max_10_prev": o * (0.99 if surge else 1.05),
                "close_pos": 0.85 if surge else 0.50,
                "range_20_prev": 0.20,
                "persist_amt_5d": 4 if surge else 1,
                "ret_1d": 0.03 if surge else ret,
                "ret_5d": 0.05 if surge else 0.01,
                "ret_20d": 0.04,
                "above_ma20": True,
                "rv_20_prev": 0.03,
                "ca_prev_5s": False,
                "is_post_resume": False,
            })
    return pd.DataFrame(rows), sidx_to_date


def test_forward_mfe_uses_t_plus_1_open_and_excludes_t0() -> None:
    dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(6)]
    sidx_to_date = {i: d for i, d in enumerate(dates)}
    # Day 0 has huge intraday spike (high=10.0) that MUST NOT leak into T0->T+1 MFE!
    panel = pd.DataFrame([
        {"stock_code": "00001", "session_index": 0, "trade_date": dates[0], "tr_open": 1.0, "tr_high": 10.0, "tr_low": 1.0, "tr_close": 1.0, "volume": 1000.0},
        {"stock_code": "00001", "session_index": 1, "trade_date": dates[1], "tr_open": 2.0, "tr_high": 2.20, "tr_low": 1.90, "tr_close": 2.10, "volume": 1000.0},
        {"stock_code": "00001", "session_index": 2, "trade_date": dates[2], "tr_open": 2.10, "tr_high": 2.50, "tr_low": 1.60, "tr_close": 2.40, "volume": 1000.0},
        {"stock_code": "00001", "session_index": 3, "trade_date": dates[3], "tr_open": 2.40, "tr_high": 2.60, "tr_low": 2.30, "tr_close": 2.50, "volume": 1000.0},
    ])
    elig = np.array([0], dtype=np.int64)
    fwd = _compute_forward_mfe_matrices(panel, sidx_to_date, (1, 3), elig)
    assert bool(fwd["is_valid"][0, 0]) and bool(fwd["is_valid"][0, 1])
    # Day 1 only: entry=2.0, high=2.20 -> +10% (ignores Day 0's 10.0!)
    assert np.isclose(fwd["mfe_high"][0, 0], 0.10, atol=1e-6)
    assert np.isclose(fwd["mfe_close"][0, 0], 0.05, atol=1e-6)
    # Days 1..3: max high=2.60 (+30%), max close=2.50 (+25%), min low=1.60 (-20%), end=2.50 (+25%)
    assert np.isclose(fwd["mfe_high"][0, 1], 0.30, atol=1e-6)
    assert np.isclose(fwd["mfe_close"][0, 1], 0.25, atol=1e-6)
    assert np.isclose(fwd["mae_low"][0, 1], -0.20, atol=1e-6)
    assert np.isclose(fwd["end_ret"][0, 1], 0.25, atol=1e-6)

    # Path quality: Day 2 hits both +20% (2.40) and -15% (1.70), so NOT a clean hit!
    pq = _eval_path_quality(
        panel["tr_open"].to_numpy(), panel["tr_high"].to_numpy(),
        panel["tr_low"].to_numpy(), panel["tr_close"].to_numpy(),
        elig, horizon=3, target_y=0.20, clean_stop=-0.15,
    )
    assert pq["days_to_hit_med"] == 2.0
    assert pq["clean_hit_rate"] == 0.0


def test_run_touch_study_end_to_end_and_outputs(tmp_path: Path) -> None:
    panel, sidx_to_date = _make_synthetic_panel(n_stocks=10, n_days=180)
    out_dir = tmp_path / "touch_out"
    res = run_touch_study(
        tmp_path,
        output_dir=out_dir,
        n_signals=40,
        horizons=(3, 5, 10),
        targets=(0.12, 0.20, 0.30),
        min_train_signals=5,
        per_xy_top=2,
        seed=7,
        _panel_override=panel,
        _sidx_to_date_override=sidx_to_date,
    )
    assert Path(res["report_md"]).exists()
    assert (out_dir / "touch_summary.json").exists()
    assert (out_dir / "touch_xy_frontier.csv").exists()
    assert (out_dir / "touch_best_by_xy.csv").exists()
    assert (out_dir / "touch_top_strategies.csv").exists()
    assert (out_dir / "touch_feature_importance.csv").exists()

    frontier = pd.read_csv(out_dir / "touch_xy_frontier.csv")
    assert len(frontier) == 9  # 3 horizons x 3 targets
    assert set(frontier["horizon"].unique()) == {3, 5, 10}
    report_text = Path(res["report_md"]).read_text(encoding="utf-8")
    assert "测试段随机基准命中率" in report_text
    assert "ANCHOR_G_DUAL_REGIME_RV6" in report_text


def test_touch_study_cli_parser_and_help() -> None:
    parser = build_parser()
    assert "touch-study" in parser.format_help()
    args = parser.parse_args([
        "touch-study", "--bundle", "dist/demo", "--output-dir", "reports/t_demo",
        "--n-signals", "100", "--horizons", "3,5,10", "--targets", "0.12,0.20",
    ])
    assert args.command == "touch-study"
    assert args.n_signals == 100
    assert args.horizons == "3,5,10"
    assert args.targets == "0.12,0.20"
    assert callable(_run)


def test_touch_study_zero_test_leakage_and_dedup_parity(tmp_path: Path) -> None:
    import json

    panel_a, sidx_to_date = _make_synthetic_panel(n_stocks=10, n_days=180)
    panel_b = panel_a.copy()
    # Mutate all Holdout Test-period highs/lows drastically (last 20% of dates).
    uniq_dates = sorted(panel_b["trade_date"].unique().tolist())
    test_cutoff = uniq_dates[int(len(uniq_dates) * 0.80)]
    te_mask = panel_b["trade_date"] >= test_cutoff
    panel_b.loc[te_mask, "tr_high"] = panel_b.loc[te_mask, "tr_open"] * 1.90
    panel_b.loc[te_mask, "tr_low"] = panel_b.loc[te_mask, "tr_open"] * 0.50

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    run_touch_study(
        tmp_path, output_dir=out_a, n_signals=40, horizons=(3, 5), targets=(0.12, 0.20),
        min_train_signals=5, per_xy_top=2, cooldown_sessions=10, seed=11,
        _panel_override=panel_a, _sidx_to_date_override=sidx_to_date,
    )
    run_touch_study(
        tmp_path, output_dir=out_b, n_signals=40, horizons=(3, 5), targets=(0.12, 0.20),
        min_train_signals=5, per_xy_top=2, cooldown_sessions=10, seed=11,
        _panel_override=panel_b, _sidx_to_date_override=sidx_to_date,
    )

    sum_a = json.loads((out_a / "touch_summary.json").read_text(encoding="utf-8"))
    assert sum_a["selection_scope"] == "train_val_only_holdout_clean"
    assert sum_a["stage1_deduped"] is True
    assert sum_a["bonferroni_method"] == "heuristic_two_sided_bonferroni_alpha_0.05"
    assert sum_a["baseline_scope"] == "exact_z_hkd_active_days_cooldown_deduped_no_silent_fallback"
    assert sum_a["t_stat_method"] == "stage1_overlap_complement_stage2_welch_heuristic"
    assert sum_a["ci_method"] == "paired_moving_block_bootstrap_exact_length"
    assert sum_a["strict_t1_only"] is True
    assert sum_a["n_boot"] == 2000
    assert "robust_liquid_test_positive_count" in sum_a
    assert {"matched_raw", "wide_fallback", "unavailable"}.issubset(sum_a["stage1_baseline_scope_counts"])
    assert set(sum_a["stage2_baseline_scope_counts"]) == {"train", "val", "test"}

    # Mutating Test labels MUST NOT change which rules are selected or their ranking!
    top_a = pd.read_csv(out_a / "touch_top_strategies.csv")
    top_b = pd.read_csv(out_b / "touch_top_strategies.csv")
    cols_key = ["source_tag", "xy_label", "params_json"]
    assert top_a[cols_key].equals(top_b[cols_key])
    for col in (
        "stage1_baseline_scope", "baseline_scope_train", "baseline_scope_val", "baseline_scope_test",
        "train_matched_base_rate", "train_matched_base_n", "train_matched_excess_pp",
        "val_matched_base_n", "test_matched_base_rate", "test_matched_base_n",
        "test_ci_lo", "test_ci_hi", "test_ci_status",
    ):
        assert col in top_a.columns

    # Strict no-silent-fallback invariants on Stage 2 rows.
    te_unavail = top_a[top_a["baseline_scope_test"] == "unavailable"]
    if not te_unavail.empty:
        assert te_unavail["test_matched_base_rate"].isna().all()
        assert te_unavail["test_matched_excess_pp"].isna().all()
        assert (te_unavail["test_ci_status"] == "unavailable_matched_baseline").all()
    tv_unavail = top_a[(top_a["baseline_scope_train"] != "matched") | (top_a["baseline_scope_val"] != "matched")]
    if not tv_unavail.empty:
        assert (~tv_unavail["passes_mt_bar"]).all()
        assert (~tv_unavail["train_val_pos_excess"]).all()
    assert "基准来源统计" in (out_a / "touch_report.md").read_text(encoding="utf-8")

    best_a = pd.read_csv(out_a / "touch_best_by_xy.csv")
    best_b = pd.read_csv(out_b / "touch_best_by_xy.csv")
    if not best_a.empty or not best_b.empty:
        assert best_a[["xy_label", "params_json"]].equals(best_b[["xy_label", "params_json"]])
        assert (best_a["baseline_scope_train"] == "matched").all()
        assert (best_a["baseline_scope_val"] == "matched").all()
    # Verify Stage 2 cooldown dedup actually reduced repeat daily counts compared to raw eligible rows.
    assert int(top_a["train_n"].max()) < len(panel_a)


def test_touch_study_strict_t1_excludes_delayed_resume() -> None:
    dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(8)]
    sidx_to_date = {i: d for i, d in enumerate(dates)}
    # Signal bar 0 followed by 2-session halt (next traded bar is session_index=3, gap=3).
    panel = pd.DataFrame([
        {"stock_code": "00001", "session_index": 0, "trade_date": dates[0], "tr_open": 1.0, "tr_high": 1.05, "tr_low": 0.95, "tr_close": 1.0, "volume": 1000.0},
        {"stock_code": "00001", "session_index": 3, "trade_date": dates[3], "tr_open": 2.0, "tr_high": 2.4, "tr_low": 1.9, "tr_close": 2.3, "volume": 1000.0},
        {"stock_code": "00001", "session_index": 4, "trade_date": dates[4], "tr_open": 2.3, "tr_high": 2.5, "tr_low": 2.2, "tr_close": 2.4, "volume": 1000.0},
    ])
    elig = np.array([0], dtype=np.int64)
    fwd_wide = _compute_forward_mfe_matrices(panel, sidx_to_date, (1,), elig, max_entry_session_gap=5)
    assert bool(fwd_wide["delayed_resume_mask"][0]) is True
    assert bool(fwd_wide["is_valid"][0, 0]) is True
    fwd_strict = _compute_forward_mfe_matrices(panel, sidx_to_date, (1,), elig, max_entry_session_gap=1)
    assert bool(fwd_strict["is_valid"][0, 0]) is False


def test_select_stage1_baseline_and_se_atomic_fallback() -> None:
    from hkrocket.research.touch_study import _select_stage1_baseline_and_se

    hits = np.array([4.0, 2.0], dtype="float64")
    rates = hits / 10.0
    b_wide = np.array([0.15, 0.08], dtype="float64")

    # (a) nb_matched == n_h_v must switch BOTH mean AND n atomically to wide_fallback.
    b_row, nb_v, exc, z_row, scope = _select_stage1_baseline_and_se(
        hits, rates, 10, np.array([0.40, 0.20]), 10, b_wide, 200,
    )
    assert scope == "wide_fallback"
    assert nb_v == 200
    np.testing.assert_allclose(b_row, b_wide)
    np.testing.assert_allclose(exc, rates - b_wide)
    assert np.isfinite(z_row).all()

    # (b) Partial NaN in b_matched must switch ALL elements atomically (never element-wise mixing!).
    b_row2, nb_v2, _, z_row2, scope2 = _select_stage1_baseline_and_se(
        hits, rates, 10, np.array([0.35, np.nan]), 150, b_wide, 300,
    )
    assert scope2 == "wide_fallback"
    assert nb_v2 == 300
    np.testing.assert_allclose(b_row2, b_wide)
    assert np.isfinite(z_row2).all()

    # (c) Neither pool has enough complement -> unavailable and NaN z.
    b_row3, nb_v3, exc3, z_row3, scope3 = _select_stage1_baseline_and_se(
        hits, rates, 10, np.array([0.35, 0.15]), 11, np.array([0.20, 0.10]), 11,
    )
    assert scope3 == "unavailable"
    assert nb_v3 == 0
    assert np.isnan(b_row3).all() and np.isnan(exc3).all() and np.isnan(z_row3).all()


def test_touch_study_stage2_no_silent_wide_fallback_when_test_matched_missing(tmp_path: Path) -> None:
    panel, sidx_to_date = _make_synthetic_panel(n_stocks=10, n_days=180)
    # In the Test period (last 20%), reduce amount below 2M HKD so high-liquidity matched baselines are unavailable,
    # while wide baseline (300k+) remains fully populated!
    uniq_dates = sorted(panel["trade_date"].unique().tolist())
    test_cutoff = uniq_dates[int(len(uniq_dates) * 0.80)]
    te_mask = panel["trade_date"] >= test_cutoff
    panel.loc[te_mask, "amount"] = 500_000.0
    panel.loc[te_mask, "amount_median_20"] = 500_000.0

    out_dir = tmp_path / "touch_no_fb"
    run_touch_study(
        tmp_path, output_dir=out_dir, n_signals=40, horizons=(3, 5), targets=(0.12, 0.20),
        min_train_signals=5, per_xy_top=2, cooldown_sessions=10, seed=11,
        _panel_override=panel, _sidx_to_date_override=sidx_to_date,
    )
    top_df = pd.read_csv(out_dir / "touch_top_strategies.csv")
    high_z = top_df[top_df["z_hkd"] >= 1_000_000]
    assert not high_z.empty
    assert (high_z["baseline_scope_test"] == "unavailable").all()
    assert high_z["test_matched_base_rate"].isna().all()
    assert high_z["test_matched_excess_pp"].isna().all()
    assert (high_z["test_matched_base_n"] == 0).all()
    assert (high_z["test_ci_status"] == "unavailable_matched_baseline").all()
    # Wide baseline must still remain populated separately for reference.
    assert high_z["test_base_rate"].notna().all()
    # all_pos_excess_splits MUST be False when Test matched baseline is unavailable!
    assert (~high_z["all_pos_excess_splits"]).all()

