from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hkrocket.cli import build_parser
from hkrocket.research.ml_alpha import (
    _by_date_xs_zscore,
    _simulate_slot_portfolio,
    compute_ratchet_chandelier_exits,
    run_ml_alpha_study,
    validate_feature_allowlist,
)


def _weekdays(start: date, count: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_bar_df(bars: list[tuple[float, float, float, float, float]], code: str = "00517", start_sidx: int = 100) -> tuple[pd.DataFrame, dict[int, date]]:
    ds = _weekdays(date(2025, 1, 2), len(bars))
    sidx_to_date = {start_sidx + i: ds[i] for i in range(len(bars))}
    rows = []
    for i, (o, h, lo, c, v) in enumerate(bars):
        rows.append({
            "stock_code": code,
            "session_index": start_sidx + i,
            "trade_date": ds[i],
            "tr_open": o,
            "tr_high": h,
            "tr_low": lo,
            "tr_close": c,
            "volume": v,
        })
    return pd.DataFrame(rows), sidx_to_date


def test_chandelier_ratchet_and_strict_prior_peak_zero_intraday_lookahead() -> None:
    # Signal bar = 0; Entry bar = 1 (open=10.0)
    # Case A: Day 1 hits +22% (high=12.2), closes 11.0; Day 2 opens 11.0 and dips to 10.4 (below ratchet +5%=10.5)
    # -> MUST exit at ratchet_stop (+5.0%) using day 1's peak!
    bars_ratchet = [
        (9.8, 10.0, 9.7, 9.9, 1000),   # 0 signal
        (10.0, 12.2, 9.9, 11.0, 1000),  # 1 entry (peak after day 1 = 12.2 -> ratchet armed at +20%, locks +5%=10.5)
        (11.0, 11.1, 10.4, 10.6, 1000), # 2 dips below 10.5 -> ratchet_stop
        (10.6, 10.8, 10.5, 10.7, 1000), # 3
        (10.7, 10.9, 10.6, 10.8, 1000), # 4
    ]
    df_a, s2d_a = _make_bar_df(bars_ratchet)
    res_a = compute_ratchet_chandelier_exits(
        df_a, s2d_a, horizon=4, initial_sl=-0.15, ratchet_arm=0.20, ratchet_lock=0.05, trail_arm=0.30, trail_pct=0.12
    )
    assert res_a["label_status"][0] == "complete_tr_verified"
    assert res_a["exit_reason"][0] == "ratchet_stop"
    assert res_a["holding_sessions"][0] == 2.0
    assert res_a["gross_return"][0] == pytest.approx(0.05)

    # Case B: Day 1 high=13.5 (+35%, arms chandelier at 13.5*0.88 = 11.88).
    # Day 2 spikes to 16.0 (+60%) intraday and pulls back to low=12.5 (+25%).
    # STRICT ZERO INTRADAY LOOKAHEAD: Day 2's stop MUST use Day 1's peak (13.5 -> 11.88),
    # NOT Day 2's own high (16.0 -> 14.08)! So Day 2 MUST NOT stop out at 14.08!
    # Day 3 then drops to low=13.9 -> stops at chandelier using Day 2 peak (16.0 * 0.88 = 14.08).
    bars_no_la = [
        (9.8, 10.0, 9.7, 9.9, 1000),    # 0 signal
        (10.0, 13.5, 9.9, 13.0, 1000),  # 1 entry (peak=13.5)
        (13.0, 16.0, 12.5, 14.5, 1000), # 2 spike+dip: stop_2=11.88 < 12.5 -> survives! peak->16.0
        (14.5, 14.8, 13.9, 14.1, 1000), # 3 stop_3=14.08 >= 13.9 -> chandelier_stop at +40.8%!
        (14.1, 14.2, 14.0, 14.1, 1000), # 4
    ]
    df_b, s2d_b = _make_bar_df(bars_no_la)
    res_b = compute_ratchet_chandelier_exits(
        df_b, s2d_b, horizon=4, initial_sl=-0.15, ratchet_arm=0.20, ratchet_lock=0.05, trail_arm=0.30, trail_pct=0.12
    )
    assert res_b["exit_reason"][0] == "chandelier_stop"
    assert res_b["holding_sessions"][0] == 3.0
    assert res_b["gross_return"][0] == pytest.approx(0.408)

    # Case C: Open gap down below trailing stop exits at actual open price.
    bars_gap = [
        (9.8, 10.0, 9.7, 9.9, 1000),
        (10.0, 14.0, 10.0, 13.8, 1000), # peak=14.0 -> stop_2=12.32
        (11.5, 12.0, 11.2, 11.8, 1000), # opens at 11.5 < 12.32 -> chandelier_gap at +15%
        (11.8, 12.0, 11.7, 11.9, 1000),
        (11.9, 12.0, 11.8, 11.9, 1000),
    ]
    df_c, s2d_c = _make_bar_df(bars_gap)
    res_c = compute_ratchet_chandelier_exits(
        df_c, s2d_c, horizon=4, initial_sl=-0.15, ratchet_arm=0.20, ratchet_lock=0.05, trail_arm=0.30, trail_pct=0.12
    )
    assert res_c["exit_reason"][0] == "chandelier_gap"
    assert res_c["holding_sessions"][0] == 2.0
    assert res_c["gross_return"][0] == pytest.approx(0.15)

    # Case D (v3 P0 fix): Zero-volume bar AFTER Day 2 ratchet exit MUST preserve the completed trade
    # while marking full_window_status = "bad_bar_after_exit" and keeping full-horizon MFE/MAE as NaN!
    bars_zv_post = list(bars_ratchet)
    bars_zv_post[3] = (10.6, 10.8, 10.5, 10.7, 0.0)
    df_d, s2d_d = _make_bar_df(bars_zv_post)
    res_d = compute_ratchet_chandelier_exits(df_d, s2d_d, horizon=4)
    assert res_d["label_status"][0] == "complete_tr_verified"
    assert res_d["exit_reason"][0] == "ratchet_stop"
    assert res_d["gross_return"][0] == pytest.approx(0.05)
    assert bool(res_d["full_window_complete"][0]) is False
    assert res_d["full_window_status"][0] == "bad_bar_after_exit"
    assert np.isnan(res_d["mfe_full_horizon"][0])
    # Until-exit MFE uses completed Day 1 (12.2) + Day 2 exit price (10.5), NOT Day 2's intraday high (11.1) or Day 3.
    assert res_d["mfe_until_exit"][0] == pytest.approx(12.2 / 10.0 - 1.0)
    assert res_d["mae_until_exit"][0] == pytest.approx(9.9 / 10.0 - 1.0)

    # Case E: Zero-volume bar BEFORE exit (on Day 2 before stop check) invalidates trade as bad_future_bar.
    bars_zv_pre = list(bars_ratchet)
    bars_zv_pre[2] = (11.0, 11.1, 10.4, 10.6, 0.0)
    df_e, s2d_e = _make_bar_df(bars_zv_pre)
    res_e = compute_ratchet_chandelier_exits(df_e, s2d_e, horizon=4)
    assert res_e["label_status"][0] == "bad_future_bar"
    assert np.isnan(res_e["gross_return"][0])

    # Case F: Strict T+1 excludes delayed resumption (session_index gap = 2).
    df_f = df_a.copy()
    df_f.loc[df_f.index >= 1, "session_index"] = df_f.loc[df_f.index >= 1, "session_index"] + 1
    res_f = compute_ratchet_chandelier_exits(df_f, s2d_a, horizon=4, max_entry_session_gap=1)
    assert res_f["label_status"][0] == "delayed_resume_excluded"
    assert bool(res_f["delayed_resume_excluded"][0]) is True
    assert np.isnan(res_f["gross_return"][0])


def test_feature_allowlist_rejects_posthoc_and_unknown() -> None:
    assert validate_feature_allowlist(["vr20_mean", "range_20_prev", "mkt_breadth_above_ma20"]) == [
        "vr20_mean", "range_20_prev", "mkt_breadth_above_ma20"
    ]
    for bad in ("near_ca_5s_posthoc", "ca_fwd_20s_posthoc", "mfe", "gross_return", "tb_status", "unknown_col"):
        with pytest.raises(ValueError, match="Disallowed"):
            validate_feature_allowlist(["vr20_mean", bad])


def test_by_date_xs_zscore_zero_cross_date_leakage() -> None:
    d1, d2 = date(2026, 1, 2), date(2026, 1, 5)
    dates = np.array([d1, d1, d1, d2, d2, d2], dtype=object)
    vals_a = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    vals_b = np.array([1.0, 2.0, 3.0, 100.0, -50.0, 999.0])
    za = _by_date_xs_zscore(vals_a, dates)
    zb = _by_date_xs_zscore(vals_b, dates)
    np.testing.assert_allclose(za[:3], zb[:3], atol=0.0, rtol=0.0)


def test_slot_portfolio_realizes_pnl_only_at_exit() -> None:
    all_dates = _weekdays(date(2026, 1, 2), 6)
    sig = pd.DataFrame([
        {"signal_date": all_dates[0], "stock_code": "00517", "ret": 0.50, "hold": 3.0, "score": 1.0},
    ])
    stats, curve = _simulate_slot_portfolio(
        sig, ret_col="ret", hold_col="hold", all_dates=all_dates, max_slots=2, score_col="score"
    )
    # 1 slot = 0.50 of equity; +50% realized on day index 3 (NOT on entry day 0!).
    assert curve["equity"].iloc[0] == pytest.approx(1.0)
    assert curve["equity"].iloc[1] == pytest.approx(1.0)
    assert curve["equity"].iloc[2] == pytest.approx(1.0)
    assert curve["equity"].iloc[3] == pytest.approx(1.25)
    assert stats["total_gross_ret"] == pytest.approx(0.25)


def test_run_ml_alpha_study_end_to_end_and_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_stocks = 12
    n_days = 140
    ds = _weekdays(date(2024, 1, 2), n_days)
    sidx_to_date = {i: ds[i] for i in range(n_days)}
    rows = []
    for s_i in range(n_stocks):
        code = f"{s_i + 1:05d}"
        px = 2.0 + s_i * 0.4
        for t in range(n_days):
            r = float(rng.normal(0.002, 0.03))
            if t % 23 == (s_i % 5):
                r = 0.09
            o = px * (1.0 + float(rng.normal(0.0, 0.005)))
            c = max(0.2, o * (1.0 + r))
            h = max(o, c) * (1.0 + abs(float(rng.normal(0.01, 0.01))))
            lo = max(0.15, min(o, c) * (1.0 - abs(float(rng.normal(0.01, 0.01)))))
            vol = float(rng.uniform(300_000, 1_500_000))
            amt = vol * c
            rows.append({
                "stock_code": code,
                "board": "Main Board",
                "session_index": t,
                "trade_date": ds[t],
                "tr_open": o,
                "tr_high": h,
                "tr_low": lo,
                "tr_close": c,
                "raw_close": c,
                "volume": vol,
                "amount": amt,
                "amount_median_20": amt * 0.9,
                "active_days_20": 20,
                "vr5_mean": float(rng.uniform(0.5, 4.0)),
                "vr5_med": float(rng.uniform(0.5, 4.0)),
                "vr10_med": float(rng.uniform(0.5, 3.5)),
                "vr20_mean": float(rng.uniform(0.5, 3.5)),
                "vr20_med": float(rng.uniform(0.5, 3.5)),
                "vr40_mean": float(rng.uniform(0.5, 3.0)),
                "ar5_med": float(rng.uniform(0.5, 4.0)),
                "ar10_med": float(rng.uniform(0.5, 3.5)),
                "ar20_med": float(rng.uniform(0.5, 3.5)),
                "ar40_med": float(rng.uniform(0.5, 3.0)),
                "persist_amt_5d": int(rng.integers(0, 6)),
                "rv_20_prev": float(rng.uniform(0.01, 0.08)),
                "range_20_prev": float(rng.uniform(0.08, 0.50)),
                "ret_1d": r,
                "ret_5d": float(rng.normal(0.0, 0.08)),
                "ret_10d": float(rng.normal(0.0, 0.12)),
                "ret_20d": float(rng.normal(0.0, 0.18)),
                "close_pos": float(rng.uniform(0.0, 1.0)),
                "breakout_40": bool(rng.random() > 0.85),
                "above_ma20": bool(rng.random() > 0.45),
                "is_post_resume": False,
                "ca_prev_5s": False,
                "board_lot_notional": 4000.0,
            })
            px = c

    panel = pd.DataFrame(rows)
    out_dir = tmp_path / "ml_out"
    res = run_ml_alpha_study(
        tmp_path,
        output_dir=out_dir,
        backend="numpy_linear",
        horizon=15,
        n_folds=3,
        top_k_daily=3,
        max_slots=6,
        _panel_override=panel,
        _sidx_to_date_override=sidx_to_date,
    )
    assert res["summary"]["backend"] == "numpy_linear"
    assert res["summary"]["n_folds_evaluated"] >= 1
    assert res["summary"]["oos_signal_count"] > 0
    for name in (
        "ml_model_comparison.csv",
        "ml_fold_metrics.csv",
        "ml_feature_importance.csv",
        "ml_latest_signals.csv",
        "ml_equity_curve.csv",
        "ml_alpha_summary.json",
        "ml_alpha_report.md",
    ):
        fp = out_dir / name
        assert fp.exists() and fp.stat().st_size > 0, f"Missing or empty {name}"

    parser = build_parser()
    args_def = parser.parse_args(["ml-alpha", "--bundle", str(tmp_path)])
    assert args_def.command == "ml-alpha"
    assert args_def.backend == "all"
    args = parser.parse_args(["ml-alpha", "--bundle", str(tmp_path), "--backend", "ensemble", "--horizon", "20"])
    assert args.command == "ml-alpha"
    assert args.backend == "ensemble"
    assert args.horizon == 20


def test_mtm_portfolio_marks_open_positions_daily_and_returns_trades() -> None:
    all_dates = _weekdays(date(2026, 1, 2), 6)
    sig = pd.DataFrame([
        {
            "signal_date": all_dates[0],
            "entry_date": all_dates[1],
            "exit_date": all_dates[3],
            "entry_open": 10.0,
            "stock_code": "00517",
            "ret": 0.40,
            "hold": 3.0,
            "score": 2.0,
            "chandelier_reason": "chandelier_stop",
            "amount": 5_000_000.0,
        },
    ])
    mtm_closes = {
        "00517": {
            all_dates[1]: 12.0,  # +20% unrealized on entry day (half capital => equity 1.10)
            all_dates[2]: 9.0,   # -10% unrealized on day 2 (half capital => equity 0.95)
            all_dates[3]: 14.0,  # exits & settles on day 3 (+40% * 0.5 => equity 1.20)
        }
    }
    stats, curve, trades = _simulate_slot_portfolio(
        sig,
        ret_col="ret",
        hold_col="hold",
        all_dates=all_dates,
        max_slots=2,
        score_col="score",
        mtm_closes=mtm_closes,
        entry_date_col="entry_date",
        exit_date_col="exit_date",
        entry_open_col="entry_open",
        return_trades=True,
    )
    assert curve["equity"].iloc[0] == pytest.approx(1.0)
    assert curve["equity"].iloc[1] == pytest.approx(1.10)
    assert curve["equity"].iloc[2] == pytest.approx(0.95)
    assert curve["equity"].iloc[3] == pytest.approx(1.20)
    assert curve["equity"].iloc[5] == pytest.approx(1.20)
    assert stats["max_dd"] == pytest.approx((0.95 - 1.10) / 1.10)
    assert stats["total_gross_ret"] == pytest.approx(0.20)
    assert len(trades) == 1
    assert trades[0]["stock_code"] == "00517"
    assert trades[0]["exit_date"] == all_dates[3]
    assert trades[0]["portfolio_pnl_contrib"] == pytest.approx(0.20)


def test_run_ml_alpha_study_backend_all_produces_v2_audit_files(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n_stocks = 14
    n_days = 150
    ds = _weekdays(date(2024, 1, 2), n_days)
    sidx_to_date = {i: ds[i] for i in range(n_days)}
    rows = []
    for s_i in range(n_stocks):
        code = f"{s_i + 1:05d}"
        px = 1.5 + s_i * 0.5
        for t in range(n_days):
            r = float(rng.normal(0.002, 0.03))
            if t % 21 == (s_i % 4):
                r = 0.08
            o = px * (1.0 + float(rng.normal(0.0, 0.005)))
            c = max(0.2, o * (1.0 + r))
            h = max(o, c) * (1.0 + abs(float(rng.normal(0.01, 0.01))))
            lo = max(0.15, min(o, c) * (1.0 - abs(float(rng.normal(0.01, 0.01)))))
            vol = float(rng.uniform(400_000, 3_000_000))
            amt = vol * c * (1.5 if s_i % 2 == 0 else 0.6)
            rows.append({
                "stock_code": code,
                "board": "Main Board",
                "session_index": t,
                "trade_date": ds[t],
                "tr_open": o,
                "tr_high": h,
                "tr_low": lo,
                "tr_close": c,
                "raw_close": c,
                "volume": vol,
                "amount": amt,
                "amount_median_20": amt * 0.85,
                "active_days_20": 20,
                "vr5_mean": float(rng.uniform(0.5, 4.0)),
                "vr5_med": float(rng.uniform(0.5, 4.0)),
                "vr10_med": float(rng.uniform(0.5, 3.5)),
                "vr20_mean": float(rng.uniform(0.5, 3.5)),
                "vr20_med": float(rng.uniform(0.5, 3.5)),
                "vr40_mean": float(rng.uniform(0.5, 3.0)),
                "ar5_med": float(rng.uniform(0.5, 4.0)),
                "ar10_med": float(rng.uniform(0.5, 3.5)),
                "ar20_med": float(rng.uniform(0.5, 3.5)),
                "ar40_med": float(rng.uniform(0.5, 3.0)),
                "persist_amt_5d": int(rng.integers(0, 6)),
                "rv_20_prev": float(rng.uniform(0.01, 0.08)),
                "range_20_prev": float(rng.uniform(0.08, 0.50)),
                "ret_1d": r,
                "ret_5d": float(rng.normal(0.0, 0.08)),
                "ret_10d": float(rng.normal(0.0, 0.12)),
                "ret_20d": float(rng.normal(0.0, 0.18)),
                "close_pos": float(rng.uniform(0.0, 1.0)),
                "breakout_40": bool(rng.random() > 0.85),
                "above_ma20": bool(rng.random() > 0.45),
                "is_post_resume": False,
                "ca_prev_5s": False,
                "board_lot_notional": 4000.0,
            })
            px = c

    panel = pd.DataFrame(rows)
    out_dir = tmp_path / "ml_v3_all"
    res = run_ml_alpha_study(
        tmp_path,
        output_dir=out_dir,
        backend="all",
        horizon=12,
        n_folds=2,
        top_k_daily=3,
        max_slots=6,
        show_progress=False,
        _panel_override=panel,
        _sidx_to_date_override=sidx_to_date,
    )
    summary = res["summary"]
    assert summary["schema_version"] == "ml_alpha_v4_1_parity_audited"
    assert summary["mtm_mode"] == "daily_close_tr_verified"
    assert summary["importance_method"] == "within_date_xs_permutation_spearman"
    assert summary["rule_g_sort_policy"] == "vr20_mean_desc_code_asc"
    assert summary["max_entry_session_gap"] == 1
    assert "numpy_linear" in summary["models_run"]
    rb = summary["random_baseline_200seed"]
    assert rb["seeds"] == 200
    assert rb["distribution_scope"] == "historical_oos_random_selection_not_ci"
    assert rb["rep_seed_replay_exact"] is True
    assert rb["rep_seed_replay_abs_diff"] < 1e-8
    assert rb["rep_seed_replay_abs_diff_ret"] < 1e-8
    assert rb["rep_seed_replay_abs_diff_dd"] < 1e-8
    assert rb["rep_seed_replay_abs_diff_sharpe"] < 1e-8
    rb_tb = summary["random_baseline_200seed_fixed_tb"]
    assert rb_tb["seeds"] == 200
    assert rb_tb["rep_seed_replay_exact"] is True
    assert rb_tb["rep_seed_replay_abs_diff_ret"] < 1e-8
    assert rb_tb["rep_seed_replay_abs_diff_dd"] < 1e-8
    assert rb_tb["rep_seed_replay_abs_diff_sharpe"] < 1e-8
    for rb_key in (
        "random_baseline_200seed_rule_g_order_fixed_tb",
        "random_baseline_200seed_cap_matched_fixed_tb",
        "random_baseline_200seed_rule_g_topk_fixed_tb",
    ):
        rb_x = summary[rb_key]
        if rb_x:
            assert rb_x["seeds"] == 200
            assert rb_x["selection_timing"] == "rank_topk_first_then_drop_invalid"
            assert "avg_valid_entries_per_seed" in rb_x
            assert "avg_active_slots_mean" in rb_x
            assert rb_x["rep_seed_replay_exact"] is True
            assert rb_x["rep_seed_replay_abs_diff_ret"] < 1e-8
            assert rb_x["rep_seed_replay_abs_diff_dd"] < 1e-8
            assert rb_x["rep_seed_replay_abs_diff_sharpe"] < 1e-8
    assert rb_tb["selection_timing"] == "rank_topk_first_then_drop_invalid"
    assert summary["exclusion_audit_closed_all"] is True
    assert summary["exclusion_audit_arithmetic_closed_all"] is True
    assert "exclusion_audit_zero_other" in summary
    assert isinstance(summary["other_excluded_reasons"], dict)
    assert "incomplete_window_excluded_count" in summary
    assert "other_excluded_count" in summary
    assert summary["fixed_tb_selection_timing"] == "rank_topk_first_then_drop_invalid"
    assert {"ML_TopK_FixedTB", "Rule_G_FixedTB", "Rule_G_TopK_FixedTB"}.issubset(set(summary["fixed_tb_label_audit"].keys()))
    rgd = summary["rule_g_decomposed_comparison"]
    assert rgd["rule_g_queue_policy"] == "full_eligible_queue_no_daily_topk_cap"
    assert {
        "vr20_ordering_alpha_full_queue",
        "filter_alpha_pure_cap_matched",
        "combined_rule_g_alpha_cap_matched",
        "vr20_ordering_alpha_topk",
        "combined_rule_g_topk_vs_broad_topk",
    }.issubset(set(rgd.keys()))
    assert summary["nav_bridge_all_passed"] is True
    assert "portfolio_block_bootstrap" in summary
    assert "Rule_G_FixedTB" in summary["portfolio_block_bootstrap"]
    bb_g = summary["portfolio_block_bootstrap"]["Rule_G_FixedTB"]
    assert {"10", "20", "30", "60"}.issubset(set(bb_g["status_by_block"].keys()))
    if bb_g["status"] == "ok":
        assert bb_g["n_boot"] == 2000
    assert "Rule_G_FixedTB" in summary["model_minus_random_fixed_tb"]
    assert "paired_block_bootstrap_diff" in summary
    pbd = summary["paired_block_bootstrap_diff"]
    assert {
        "ML_TopK_Chandelier",
        "Rule_G_FixedTB",
        "Rule_G_FixedTB_vs_order_perm",
        "Rule_G_Filter_only_vs_cap_matched",
        "Rule_G_TopK_FixedTB",
        "Rule_G_TopK_FixedTB_vs_g_random_topk",
    }.issubset(set(pbd.keys()))
    assert pbd["Rule_G_FixedTB"]["conditional_note"] == "conditional_on_single_median_seed_path"
    assert pbd["Rule_G_FixedTB"]["benchmark_name"] == "Pool_Capacity_Matched_Random_FixedTB"
    assert pbd["Rule_G_Filter_only_vs_cap_matched"]["conditional_note"] == "conditional_on_both_single_median_seed_paths"
    assert pbd["Rule_G_TopK_FixedTB_vs_g_random_topk"]["benchmark_name"] == "Rule_G_Pool_Random_TopK_FixedTB"
    for p_entry in pbd.values():
        assert "p_diff_total_gt_0" not in p_entry
        if p_entry.get("status") == "ok":
            assert "bootstrap_fraction_diff_gt_zero" in p_entry
    assert "market_regime_comparison" in summary
    assert "ci95_by_block" in summary["daily_ic_summary"]
    assert "missing_features" in summary
    assert "tail_right_censored_excluded_count" in summary
    assert "calibration" in summary
    assert "daily_ic_summary" in summary
    assert summary["oos_audit_trade_count"] > 0
    if len(summary["models_run"]) >= 2:
        assert summary["ensemble_included"] is True
        assert summary["backend"] == "ensemble"
        assert "leave_one_out_mtm" in summary["ensemble_diagnostics"]

    comp = pd.read_csv(out_dir / "ml_model_comparison.csv")
    assert "event_gross_trim1_mean" in comp.columns
    assert "event_gross_trim5_mean" in comp.columns
    assert "mtm_applied" in comp.columns
    port_rows = comp[comp["portfolio_trades"] > 0]
    assert not port_rows.empty and bool(port_rows["mtm_applied"].all()) is True
    assert {
        "Pool_Random_TopK_Chandelier",
        "Pool_Random_TopK_FixedTB",
        "Rule_G_TopK_Chandelier",
        "Rule_G_TopK_FixedTB",
        "Rule_G_Pool_Random_Order_FixedTB",
        "Pool_Capacity_Matched_Random_FixedTB",
        "Rule_G_Pool_Random_TopK_FixedTB",
        "Pool_All_Event_Stats",
    }.issubset(set(comp["strategy"]))
    rep_tot = float(comp.loc[comp["strategy"] == "Pool_Random_TopK_Chandelier", "portfolio_total_gross_ret"].iloc[0])
    assert rep_tot == pytest.approx(float(rb["total_gross_ret_median_seed"]), abs=1e-6)

    folds = pd.read_csv(out_dir / "ml_fold_metrics.csv")
    assert {"rank_ic_daily_mean", "rank_ic_daily_median", "rank_ic_pos_rate", "rank_ic_pooled_spearman"}.issubset(folds.columns)

    imp = pd.read_csv(out_dir / "ml_feature_importance.csv")
    assert "feature_scope" in imp.columns
    assert "xs_importance" in imp.columns
    assert "importance_method" in imp.columns
    assert {"cross_sectional", "market_regime"}.issubset(set(imp["feature_scope"].unique()))

    sigs = pd.read_csv(out_dir / "ml_latest_signals.csv")
    assert "models_top20_hits" in sigs.columns
    assert "models_run_count" in sigs.columns
    assert int(sigs["models_run_count"].iloc[0]) == len(summary["models_run"])

    trades = pd.read_csv(out_dir / "ml_oos_trades.csv")
    assert len(trades) == summary["oos_audit_trade_count"]
    td_aud = summary["trade_dedup_audit"]
    assert td_aud["total_trade_rows"] == len(trades)
    assert td_aud["unique_signal_code_pairs"] <= td_aud["total_trade_rows"]
    assert "pairwise_trade_overlap" in td_aud
    assert {
        "fold", "stock_code", "signal_date", "exit_date", "exit_price", "exit_reason",
        "full_window_status", "gross_return", "mfe_until_exit", "mae_until_exit",
        "mfe_full_horizon", "mae_full_horizon", "portfolio_pnl_contrib",
    }.issubset(trades.columns)

    attr = pd.read_csv(out_dir / "ml_daily_attribution.csv")
    assert not attr.empty
    assert {"trade_date", "daily_ret", "top_contrib_code", "top_contrib_pnl", "strategy"}.issubset(attr.columns)

    # Full NAV bridge check across ALL formal strategies (value & return identities + end state!).
    pos_pnl = pd.read_csv(out_dir / "ml_daily_position_pnl.csv")
    eq_df = pd.read_csv(out_dir / "ml_equity_curve.csv")
    assert not pos_pnl.empty
    assert {
        "signal_date", "entry_date", "exit_date", "model_source", "entry_open",
        "exit_price", "exit_reason", "portfolio_cash_end", "portfolio_open_val_end",
        "portfolio_nav_end", "cost_model",
    }.issubset(pos_pnl.columns)
    assert set(pos_pnl["cost_model"].unique()) == {"gross_no_cost"}
    for st_name in port_rows["strategy"].tolist():
        st_eq = eq_df[eq_df["strategy"] == st_name].sort_values("trade_date")
        st_pos = pos_pnl[pos_pnl["strategy"] == st_name]
        assert not st_pos.empty, f"missing position PnL rows for {st_name}"
        b_ret = st_pos.groupby("trade_date")["pnl_contrib_ret"].sum()
        b_val = st_pos.groupby("trade_date")["pnl_delta_val"].sum()
        eq_vals = st_eq["equity"].to_numpy(dtype="float64")
        tds = st_eq["trade_date"].tolist()
        for j, td in enumerate(tds):
            prev_e = 1.0 if j == 0 else float(eq_vals[j - 1])
            d_val = float(eq_vals[j]) - prev_e
            d_ret = d_val / max(prev_e, 1e-12)
            assert float(b_val.get(td, 0.0)) == pytest.approx(d_val, abs=1e-8)
            assert float(b_ret.get(td, 0.0)) == pytest.approx(d_ret, abs=1e-8)

    excl = pd.read_csv(out_dir / "ml_data_exclusion_audit.csv")
    assert not excl.empty
    assert "overall" in set(excl["dimension"])
    assert {
        "pre_exit_gap_n", "incomplete_window_n", "other_excluded_n", "bucket_closure_diff",
        "total_excl_rate", "tail_right_censored_n", "strict_cond_gross_mean", "combined_sensitivity_gross_mean",
    }.issubset(excl.columns)
    assert bool((excl["bucket_closure_diff"] == 0).all()) is True

    liq = pd.read_csv(out_dir / "ml_liquidity_tiers.csv")
    assert {"liq_1m", "liq_3m", "liq_10m"}.issubset(set(liq["liquidity_tier"].unique()))
    assert {"portfolio_total_gross_ret", "portfolio_max_dd"}.issubset(liq.columns)

    report_txt = (out_dir / "ml_alpha_report.md").read_text(encoding="utf-8")
    assert "流动性分层稳健性" in report_txt
    assert "排除审计" in report_txt
    assert "单日净值跳升归因" in report_txt
    assert "概率校准诊断" in report_txt
    assert "日内横截面置换选股特征" in report_txt
    assert "精确重放误差" in report_txt
    assert "VR20 排序贡献（全量队列）" in report_txt
    assert "抽中无效总计" in report_txt
    if summary["ensemble_included"]:
        for m_run in summary["models_run"]:
            assert f"{m_run}_TopK_Chandelier" in summary["paired_block_bootstrap_diff"]
            assert f"{m_run}_TopK_FixedTB" in summary["paired_block_bootstrap_diff"]


def test_daily_rank_ic_and_progress_bar(tmp_path: Path) -> None:
    import io
    from hkrocket.progress import ProgressBar
    from hkrocket.research.ml_alpha import _compute_daily_rank_ic_stats

    d1, d2 = date(2026, 1, 2), date(2026, 1, 5)
    dates = np.array([d1] * 12 + [d2] * 12, dtype=object)
    # Perfect +1 ranking on day 1, perfect -1 ranking on day 2 -> daily mean IC == 0.0!
    preds = np.concatenate([np.arange(12, dtype=float), np.arange(12, dtype=float)])
    truths = np.concatenate([np.arange(12, dtype=float), np.arange(12, dtype=float)[::-1]])
    stats = _compute_daily_rank_ic_stats(preds, truths, dates, min_stocks_per_day=10)
    assert stats["daily_ic_days_n"] == 2.0
    assert stats["daily_ic_mean"] == pytest.approx(0.0, abs=1e-9)
    assert stats["daily_ic_pos_rate"] == pytest.approx(0.5)
    assert "ci95_by_block" in stats

    buf = io.StringIO()
    pb = ProgressBar(3, "测试进度", stream=buf, min_interval=0.0)
    pb.start()
    pb.advance(1, "第一步")
    pb.finish("完成")
    out = buf.getvalue()
    assert "0%" in out and "33%" in out and "100%" in out and "完成" in out


def test_classifier_complete_label_guard_0_1_29() -> None:
    from hkrocket.research.ml_alpha import _fit_predict_heads

    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(40, 4))
    X_ev = rng.normal(size=(5, 4))
    y_ret = rng.normal(0.01, 0.05, size=40)
    w_tr = np.ones(40, dtype="float64")
    # Set incomplete rows to 0 and complete rows to 1 so any fallback leak becomes immediately obvious!
    for n_comp in (0, 1, 29):
        cls_mask = np.zeros(40, dtype=bool)
        if n_comp > 0:
            cls_mask[:n_comp] = True
        y_s = np.zeros(40, dtype="int8")
        y_c = np.zeros(40, dtype="int8")
        y_s[cls_mask] = 1
        y_c[cls_mask] = 1
        _, p_s, p_c, _ = _fit_predict_heads(
            "numpy_linear", X_tr, y_ret, y_s, y_c, w_tr, X_ev, seed=1, cls_mask_tr=cls_mask
        )
        if n_comp == 0:
            assert np.isnan(p_s).all() and np.isnan(p_c).all()
        else:
            # Must equal 1.0 (prior strictly from complete rows), NOT polluted by incomplete 0 rows!
            assert np.allclose(p_s, 1.0) and np.allclose(p_c, 1.0)


def test_record_ml_signals_to_ledger_idempotent(tmp_path: Path) -> None:
    import hashlib
    import json
    from hkrocket.research.daily_monitor import record_ml_signals_to_ledger

    bdir = tmp_path / "v20261226_p2"
    bdir.mkdir()
    cal_df = pd.DataFrame([
        {"exchange": "XHKG", "session_index": 0, "trade_date": date(2026, 12, 23)},
        {"exchange": "XHKG", "session_index": 1, "trade_date": date(2026, 12, 24)},
    ])
    cal_df.to_parquet(bdir / "trading_calendar.parquet", index=False)
    bars_df = pd.DataFrame([{"stock_code": "00807", "trade_date": date(2026, 12, 24), "raw_close": 1.50}])
    bars_df.to_parquet(bdir / "daily_bars_tr_verified.parquet", index=False)
    bars_df.to_parquet(bdir / "daily_bars_raw.parquet", index=False)
    pd.DataFrame([{"stock_code": "00807", "board": "Main Board"}]).to_parquet(bdir / "securities.parquet", index=False)
    pd.DataFrame(columns=["stock_code", "ex_date"]).to_parquet(bdir / "corporate_actions.parquet", index=False)
    tbls = {
        t: {"file": f"{t}.parquet", "sha256": hashlib.sha256((bdir / f"{t}.parquet").read_bytes()).hexdigest()}
        for t in ("securities", "trading_calendar", "daily_bars_raw", "daily_bars_tr_verified", "corporate_actions")
    }
    (bdir / "manifest.json").write_text(json.dumps({"policy_version": "policy_v2", "ordinary_only": True, "tables": tbls}), encoding="utf-8")

    latest = pd.DataFrame([
        {
            "signal_date": date(2026, 12, 23),
            "stock_code": "00807",
            "board": "Main Board",
            "ml_rank": 1,
            "ml_backend": "ensemble",
            "ml_alpha_score": 2.5,
            "raw_close": 1.50,
            "amount": 28_000_000.0,
            "vr20_mean": 3.2,
            "ret_5d": 0.08,
            "range_20_prev": 0.18,
            "persist_amt_5d": 4,
            "entry_route": "T+1开盘+移动止盈",
            "rank_lightgbm": 1,
            "rank_sklearn": 2,
            "rank_numpy_linear": 3,
        },
        {
            "signal_date": date(2026, 12, 23),
            "stock_code": "02039",
            "board": "Main Board",
            "ml_rank": 2,
            "ml_backend": "ensemble",
            "ml_alpha_score": 2.1,
            "raw_close": 8.95,
            "amount": 32_000_000.0,
            "vr20_mean": 1.9,
            "ret_5d": 0.03,
            "range_20_prev": 0.12,
            "persist_amt_5d": 3,
            "entry_route": "T+1开盘+移动止盈",
            "rank_lightgbm": 2,
            "rank_sklearn": 1,
            "rank_numpy_linear": 9,
        },
    ])
    pdir = tmp_path / "daily_monitor"
    n1 = record_ml_signals_to_ledger(latest, bundle_dir=bdir, output_dir=pdir, top_k=1)
    assert n1 == 4  # 2 codes * 2 explicit execution products (ratchet_chandelier + fixed_tb)
    led = pd.read_csv(pdir / "paper_track_ledger.csv", dtype={"stock_code": str})
    assert set(led["record_mode"]) == {"live_recorded"}
    assert set(led["exit_mode"]) == {"ratchet_chandelier", "fixed_tb"}
    assert set(led["tb_status"]) == {"pending_entry"}
    r807_ch = led[(led["stock_code"] == "00807") & (led["exit_mode"] == "ratchet_chandelier")].iloc[0]
    assert "ML_CH_ENSEMBLE_TOP5" in str(r807_ch["rules_triggered"])
    assert "ML_CH_LGBM_TOP5" in str(r807_ch["rules_triggered"])
    r2039_tb = led[(led["stock_code"] == "02039") & (led["exit_mode"] == "fixed_tb")].iloc[0]
    assert "ML_TB_SKLEARN_TOP5" in str(r2039_tb["rules_triggered"])
    sum_df = pd.read_csv(pdir / "paper_track_summary.csv")
    assert "ML_CH_ENSEMBLE_TOP5_FRESH" in set(sum_df["slice"])
    assert "ML_TB_SKLEARN_TOP5_FRESH" in set(sum_df["slice"])
    sum_md_txt = (pdir / "paper_track_summary.md").read_text(encoding="utf-8")
    assert "行级实际评估版本分布" in sum_md_txt
    assert "行级评估数据日期分布" in sum_md_txt
    # Second identical call is completely idempotent (0 new rows/merges).
    n2 = record_ml_signals_to_ledger(latest, bundle_dir=bdir, output_dir=pdir, top_k=1)
    assert n2 == 0


def test_portfolio_block_bootstrap_max_dd_includes_initial_equity() -> None:
    from hkrocket.research.ml_alpha import _portfolio_block_bootstrap_ci

    # Constant -10% daily returns from initial equity 1.0 (24 returns):
    # With initial 1.0 included in peak, max_dd == 0.9**24 - 1 (-0.92023).
    # Without initial 1.0 in peak, it would underestimate as 0.9**23 - 1 (-0.91137).
    eq_const = np.array([0.90 ** k for k in range(25)], dtype="float64")
    res_const = _portfolio_block_bootstrap_ci(eq_const, block_len=5, n_boot=200, block_lengths=(5,), seed=123)
    expected_dd = round(float(0.90 ** 24 - 1.0), 5)
    assert res_const["status"] == "ok"
    assert res_const["max_dd_ci95"][0] == pytest.approx(expected_dd, abs=1e-5)
    assert res_const["max_dd_ci95"][1] == pytest.approx(expected_dd, abs=1e-5)

    # Exact audit example: -10%, -5% followed by flat bars.
    # Starting at initial 1.0, peak is 1.0 => single occurrence drawdown is -0.145 (NOT -0.05).
    eq_step = np.array([1.0, 0.90, 0.855] + [0.855] * 22, dtype="float64")
    res_step = _portfolio_block_bootstrap_ci(eq_step, block_len=10, n_boot=500, block_lengths=(10,), seed=7)
    assert res_step["status"] == "ok"
    assert res_step["max_dd_ci95"][0] <= -0.145 + 1e-5


def test_random_mtm_selection_timing_skips_invalid_after_draw() -> None:
    from hkrocket.research.ml_alpha import _simulate_random_mtm_distribution

    ds = _weekdays(date(2026, 1, 2), 6)
    base = pd.DataFrame([
        {"signal_date": ds[0], "entry_date": ds[1], "fixed_tb_exit_date": ds[2], "entry_open": 10.0, "stock_code": "00001", "fixed_tb_ret": 0.10, "fixed_tb_hold": 2.0},
        {"signal_date": ds[0], "entry_date": ds[1], "fixed_tb_exit_date": ds[2], "entry_open": 10.0, "stock_code": "00002", "fixed_tb_ret": 0.10, "fixed_tb_hold": 2.0},
        {"signal_date": ds[0], "entry_date": ds[1], "fixed_tb_exit_date": None, "entry_open": 10.0, "stock_code": "00003", "fixed_tb_ret": np.nan, "fixed_tb_hold": np.nan},
        {"signal_date": ds[0], "entry_date": ds[1], "fixed_tb_exit_date": None, "entry_open": 10.0, "stock_code": "00004", "fixed_tb_ret": np.nan, "fixed_tb_hold": np.nan},
    ])
    d_draw_first, _, rep_df, _ = _simulate_random_mtm_distribution(
        base, ds, {},
        ret_col="fixed_tb_ret", hold_col="fixed_tb_hold", exit_date_col="fixed_tb_exit_date",
        top_k_daily=2, max_slots=2, n_seeds=60, base_seed=99,
        selection_timing="rank_topk_first_then_drop_invalid",
    )
    assert d_draw_first["selection_timing"] == "rank_topk_first_then_drop_invalid"
    assert d_draw_first["total_skipped_invalid_drawn_mean"] > 0.0
    assert d_draw_first["avg_valid_entries_per_seed"] < 2.0
    if not rep_df.empty:
        p_st, _ = _simulate_slot_portfolio(
            rep_df, ret_col="fixed_tb_ret", hold_col="fixed_tb_hold",
            all_dates=ds, max_slots=2, score_col="_rand_sc", tie_break_col="stock_code",
            mtm_closes={}, entry_date_col="entry_date", exit_date_col="fixed_tb_exit_date",
            entry_open_col="entry_open",
        )
        assert abs(p_st["total_gross_ret"] - d_draw_first["total_gross_ret_median_seed"]) < 1e-8
        assert abs(p_st["max_dd"] - d_draw_first["max_dd_median_seed"]) < 1e-8
        assert abs(p_st["sharpe_approx"] - d_draw_first["sharpe_median_seed"]) < 1e-8

    # With max_slots=1 and top_k_daily=2, drawing [valid, invalid] breaks BEFORE visiting invalid,
    # so total_skipped_invalid_drawn_mean must exceed skipped_invalid_before_slot_cap_mean.
    d_cap1, _, _, _ = _simulate_random_mtm_distribution(
        base, ds, {},
        ret_col="fixed_tb_ret", hold_col="fixed_tb_hold", exit_date_col="fixed_tb_exit_date",
        top_k_daily=2, max_slots=1, n_seeds=60, base_seed=99,
        selection_timing="rank_topk_first_then_drop_invalid",
    )
    assert d_cap1["total_skipped_invalid_drawn_mean"] > d_cap1["skipped_invalid_before_slot_cap_mean"]

    d_drop_first, _, _, _ = _simulate_random_mtm_distribution(
        base, ds, {},
        ret_col="fixed_tb_ret", hold_col="fixed_tb_hold", exit_date_col="fixed_tb_exit_date",
        top_k_daily=2, max_slots=2, n_seeds=60, base_seed=99,
        selection_timing="drop_invalid_first",
    )
    assert d_drop_first["total_skipped_invalid_drawn_mean"] == 0.0
    assert d_drop_first["avg_valid_entries_per_seed"] == 2.0



