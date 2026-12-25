from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from hkrocket.cli import _run, build_parser
from hkrocket.research.pullback_study import (
    EntryModeSpec,
    _simulate_single_entry,
    run_pullback_study,
)


def _make_pullback_panel(n_days: int = 130) -> tuple[pd.DataFrame, dict[int, date]]:
    start = date(2024, 1, 2)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    sidx_to_date = {i: d for i, d in enumerate(dates)}
    rows = []
    for s_idx in range(3):
        code = f"{s_idx + 1:05d}"
        px = 2.0
        for i, d in enumerate(dates):
            sig = (i in (45, 70, 95))
            o, c = px, px * (1.06 if sig else 1.001)
            h, low = c * 1.01, o * 0.99
            vol, amt = (6_000_000.0 if sig else 1_000_000.0), (12_000_000.0 if sig else 2_000_000.0)
            brk_lvl = px * 1.005
            # Inject a clean dry-up retest on i=47 followed by reclaim confirmation on i=48!
            if s_idx == 0 and i == 47:
                o, h, low, c = px * 0.97, px * 0.98, px * 0.94, px * 0.955
                vol, amt = 900_000.0, 1_800_000.0
            elif s_idx == 0 and i == 48:
                o, h, low, c = px * 0.99, px * 1.06, px * 0.98, px * 1.05
                vol, amt = 1_800_000.0, 3_600_000.0
            elif s_idx == 0 and i == 49:
                o, h, low, c = px * 1.00, px * 1.25, px * 0.99, px * 1.20
                vol, amt = 2_500_000.0, 5_000_000.0
            # Inject support break failure on s_idx == 1 around i=71.
            elif s_idx == 1 and i == 71:
                o, h, low, c = px * 0.95, px * 0.96, px * 0.80, px * 0.82
                vol, amt = 4_000_000.0, 6_500_000.0
            px = c
            rows.append({
                "stock_code": code,
                "trade_date": d,
                "session_index": i,
                "raw_open": o, "raw_high": h, "raw_low": low, "raw_close": c,
                "tr_open": o, "tr_high": h, "tr_low": low, "tr_close": c,
                "volume": vol, "amount": amt,
                "amount_median_20": 2_000_000.0,
                "active_days_20": 20,
                "vr5_mean": 6.0 if sig else 1.0,
                "ar5_med": 4.0 if sig else 1.0,
                "vr10_med": 3.0 if sig else 1.0,
                "ar10_med": 2.0 if sig else 1.0,
                "vr20_mean": 6.0 if sig else 1.0,
                "high_max_10_prev": brk_lvl,
                "high_max_20_prev": brk_lvl,
                "high_max_40_prev": brk_lvl,
                "breakout_10": bool(sig),
                "breakout_40": bool(sig),
                "close_pos": 0.90 if sig else 0.50,
                "range_20_prev": 0.20,
                "persist_amt_5d": 4 if sig else 1,
                "ret_1d": 0.06 if sig else 0.001,
                "ret_5d": 0.08,
                "ret_20d": 0.12,
                "rv_20_prev": 0.03,
                "above_ma20": True,
                "ca_prev_5s": False,
                "is_post_resume": False,
            })
    return pd.DataFrame(rows), sidx_to_date


def _base_arrays():
    n = 15
    code_id = np.zeros(n, dtype="int32")
    sidx = np.arange(n, dtype="int64")
    # Signal bar 0: breakout above 10.00, closes 10.60, vol=5000 (pre20 normal=1000), ATR=0.40 -> support_floor=9.80.
    opens = np.array([10.0, 10.5, 10.2, 10.1, 10.5, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6])
    highs = np.array([10.7, 10.6, 10.3, 10.6, 12.5, 10.7, 10.7, 10.7, 10.7, 10.7, 10.7, 10.7, 10.7, 10.7, 10.7])
    lows = np.array([9.9, 10.2, 9.95, 10.0, 10.4, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5])
    closes = np.array([10.6, 10.3, 10.05, 10.5, 12.2, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6, 10.6])
    vols = np.array([5000.0, 2200.0, 900.0, 1800.0, 2500.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0])
    amts = closes * vols * 100.0
    brk_levels = np.full(n, 10.0)
    atr14 = np.full(n, 0.40)
    pre20 = np.full(n, 1000.0)
    return code_id, sidx, opens, highs, lows, closes, vols, amts, brk_levels, atr14, pre20


def test_reclaim_support_break_and_exit_truncation() -> None:
    arrs = _base_arrays()
    code_id, sidx, opens, highs, lows, closes, vols, amts, brk_levels, atr14, pre20 = arrs
    reclaim_spec = EntryModeSpec("C", "C", "dryup_reclaim", max_wait=8)

    # 1) Bar 2 dry-up retest (low=9.95<=10.2, vol=900<=3000 & <=1200, close=10.05>=9.80);
    #    Bar 3 reclaim (close=10.5>10.3 & >=10.0, vol=1800); enters Bar 4 open=10.50; hits +15% on Bar 4 (12.5)!
    st, res = _simulate_single_entry(*arrs, 0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15)
    assert st == "filled" and res is not None
    assert res["wait_sessions"] == 4.0
    assert np.isclose(res["gross_return"], 0.15, atol=1e-9)

    # 2) Without reclaim across the full wait window (valid OHLC, close below prev high), dryup_reclaim MUST NOT fill!
    opens_nr = opens.copy()
    lows_nr = lows.copy()
    closes_no_rec = closes.copy()
    opens_nr[3:] = 10.10
    lows_nr[3:] = 10.00
    closes_no_rec[3:] = 10.10
    st_nr, _ = _simulate_single_entry(
        code_id, sidx, opens_nr, highs, lows_nr, closes_no_rec, vols, amts, brk_levels, atr14, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_nr == "unfilled"

    # 3) Decisive close below support_floor (9.80) on bar 2 -> cancelled_support_break!
    closes_brk = closes.copy()
    lows_brk = lows.copy()
    lows_brk[2] = 9.0
    closes_brk[2] = 9.2
    st_cb, _ = _simulate_single_entry(
        code_id, sidx, opens, highs, lows_brk, closes_brk, vols, amts, brk_levels, atr14, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_cb == "cancelled_support_break"

    # 4) Post-confirm open gaps > +3% above confirm close (10.5 * 1.03 = 10.815) -> cancelled_chase_gap!
    opens_gap = opens.copy()
    opens_gap[4] = 11.20
    st_cg, _ = _simulate_single_entry(
        code_id, sidx, opens_gap, highs, lows, closes, vols, amts, brk_levels, atr14, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_cg == "cancelled_chase_gap"

    # 5) Post-confirm downward gap below support_floor (9.80) -> cancelled_gap_below_support!
    opens_dn = opens.copy()
    lows_dn = lows.copy()
    opens_dn[4] = 9.60
    lows_dn[4] = 9.55
    st_dn, _ = _simulate_single_entry(
        code_id, sidx, opens_dn, highs, lows_dn, closes, vols, amts, brk_levels, atr14, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_dn == "cancelled_gap_below_support"

    # 6) Post-confirm downward open below brk_lvl (10.00) while above support_floor (9.80) -> cancelled_lost_reclaim_open!
    opens_lr = opens.copy()
    lows_lr = lows.copy()
    opens_lr[4] = 9.90
    lows_lr[4] = 9.85
    st_lr, _ = _simulate_single_entry(
        code_id, sidx, opens_lr, highs, lows_lr, closes, vols, amts, brk_levels, atr14, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_lr == "cancelled_lost_reclaim_open"

    # 7) Missing pre_vol20, missing amount, or missing brk_lvl/ATR -> fail closed!
    pre20_nan = pre20.copy()
    pre20_nan[0] = np.nan
    st_nv, _ = _simulate_single_entry(
        code_id, sidx, opens, highs, lows, closes, vols, amts, brk_levels, atr14, pre20_nan,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_nv == "insufficient_volume_reference"

    amts_nan = amts.copy()
    amts_nan[2] = np.nan
    st_na, _ = _simulate_single_entry(
        code_id, sidx, opens, highs, lows, closes, vols, amts_nan, brk_levels, atr14, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_na == "insufficient_amount_data"

    atr_nan = atr14.copy()
    atr_nan[0] = np.nan
    st_ns, _ = _simulate_single_entry(
        code_id, sidx, opens, highs, lows, closes, vols, amts, brk_levels, atr_nan, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_ns == "insufficient_structure_reference"

    # 8) Structural stop < 1% away from fill_px MUST cancel (NOT silently fall back to wide -15% SL)!
    opens_ts = opens.copy()
    lows_ts = lows.copy()
    closes_ts = closes.copy()
    highs_ts = highs.copy()
    brk_ts = np.full(len(opens), 10.0)
    atr_ts = np.full(len(opens), 0.10)  # support_floor = 9.95
    lows_ts[2] = 10.00
    closes_ts[2] = 10.02
    highs_ts[2] = 10.10
    opens_ts[2] = 10.05
    # Confirm bar 3 closes 10.12 > 10.10; next open 10.02 -> struct_px = 10.00 - 0.05 = 9.95 -> struct_sl = -0.699% > -1%!
    opens_ts[3], highs_ts[3], lows_ts[3], closes_ts[3] = 10.02, 10.15, 10.00, 10.12
    opens_ts[4], highs_ts[4], lows_ts[4], closes_ts[4] = 10.02, 10.30, 10.00, 10.20
    st_ts, _ = _simulate_single_entry(
        code_id, sidx, opens_ts, highs_ts, lows_ts, closes_ts, vols, amts, brk_ts, atr_ts, pre20,
        0, EntryModeSpec("Cs", "Cs", "dryup_reclaim", structural_stop=True, max_wait=8),
        horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_ts == "cancelled_struct_stop_too_tight"

    # 9) D_dryup_no_confirm executes at NEXT session open (bar 3 open=10.1, NOT bar 2 close=10.05!).
    d_spec = EntryModeSpec("D", "D", "dryup_no_confirm", max_wait=8)
    st_d, res_d = _simulate_single_entry(*arrs, 0, d_spec, horizon=3, profit_take=0.15, stop_loss=-0.15)
    assert st_d == "filled" and res_d is not None
    assert res_d["wait_sessions"] == 3.0  # signal 0 -> dryup bar 2 -> next open bar 3!

    # 10) Open-gap stop-loss AND intraday exit-day PT/SL extremes MUST NOT pollute until_exit!
    opens_sl = opens.copy()
    highs_sl = highs.copy()
    lows_sl = lows.copy()
    closes_sl = closes.copy()
    opens_sl[1], highs_sl[1], lows_sl[1], closes_sl[1] = 10.0, 10.1, 9.9, 10.0
    opens_sl[2], highs_sl[2], lows_sl[2], closes_sl[2] = 8.0, 8.2, 6.0, 6.2
    opens_sl[3], highs_sl[3], lows_sl[3], closes_sl[3] = 6.5, 14.0, 6.4, 13.8
    st_sl, res_sl = _simulate_single_entry(
        code_id, sidx, opens_sl, highs_sl, lows_sl, closes_sl, vols, amts, brk_levels, atr14, pre20,
        0, EntryModeSpec("A", "A", "chase_open", max_wait=1), horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_sl == "filled" and res_sl is not None
    assert np.isclose(res_sl["gross_return"], -0.20, atol=1e-9)
    assert np.isclose(res_sl["mae_until_exit"], -0.20, atol=1e-9)
    assert res_sl["upper_hit_any_until_exit"] == 0.0
    assert res_sl["exit_day_path_ambiguous"] == 0.0
    assert np.isclose(res_sl["mfe_full_window"], 0.40, atol=1e-9)

    opens_pt = opens.copy()
    highs_pt = highs.copy()
    lows_pt = lows.copy()
    closes_pt = closes.copy()
    opens_pt[1], highs_pt[1], lows_pt[1], closes_pt[1] = 10.0, 10.1, 9.9, 10.0
    opens_pt[2], highs_pt[2], lows_pt[2], closes_pt[2] = 10.1, 12.2, 9.2, 11.6  # PT=+15%, H=+22%, L=-8%
    st_pt, res_pt = _simulate_single_entry(
        code_id, sidx, opens_pt, highs_pt, lows_pt, closes_pt, vols, amts, brk_levels, atr14, pre20,
        0, EntryModeSpec("A", "A", "chase_open", max_wait=1), horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_pt == "filled" and res_pt is not None
    assert np.isclose(res_pt["mfe_until_exit"], 0.15, atol=1e-9)
    assert np.isclose(res_pt["mae_until_exit"], -0.01, atol=1e-9)
    assert res_pt["exit_day_path_ambiguous"] == 1.0
    assert np.isclose(res_pt["mfe_full_window"], 0.22, atol=1e-9)
    assert np.isclose(res_pt["mae_full_window"], -0.08, atol=1e-9)


def test_run_pullback_study_common_cohort_and_cli(tmp_path: Path) -> None:
    panel, sidx_to_date = _make_pullback_panel()
    out_dir = tmp_path / "pb_out"
    res = run_pullback_study(
        tmp_path,
        output_dir=out_dir,
        _panel_override=panel,
        _sidx_to_date_override=sidx_to_date,
    )
    assert Path(res["comparison_csv"]).exists()
    assert Path(res["report_md"]).exists()
    df = pd.read_csv(res["comparison_csv"])
    assert {
        "cohort_signal_n", "valid_observation_n", "fill_rate_valid", "filled_gross_mean",
        "opportunity_adjusted_event_mean", "cancelled_n", "cancel_support_n", "cancel_chase_n",
        "cancel_below_support_n", "cancel_lost_reclaim_n", "cancel_struct_stop_n",
        "insufficient_data_n", "gap_or_bad_n", "data_missing_rate",
        "mfe_until_exit_med", "mae_until_exit_med", "mae_full_window_med",
        "exit_day_ambig_rate", "full_window_complete_rate",
        "retest_seen_n", "hv_down_after_retest_rate",
        "hv_down_after_retest_rate_all_retests", "hv_down_after_retest_rate_filled",
    }.issubset(df.columns)
    for (_, _), grp in df.groupby(["rule", "split"]):
        assert grp["cohort_signal_n"].nunique() == 1
        assert (grp["valid_observation_n"] == grp["filled_n"] + grp["unfilled_n"] + grp["cancelled_n"]).all()
        assert (grp["valid_observation_n"] + grp["insufficient_data_n"] + grp["gap_or_bad_n"] == grp["cohort_signal_n"]).all()
    b_opt = df[df["entry_mode"] == "B_retest_limit_opt"]
    assert not b_opt.empty and (b_opt["fill_assumption"] == "assumed_fill_proxy_above_limit").all()
    b_other = df[df["entry_mode"].str.startswith("B_") & (df["entry_mode"] != "B_retest_limit_opt")]
    assert not b_other.empty and (b_other["fill_assumption"] == "assumed_fill_sensitivity_range").all()
    d_rows = df[df["entry_mode"] == "D_dryup_no_confirm"]
    assert (d_rows["fill_assumption"] == "next_session_open").all()

    parser = build_parser()
    assert "pullback-study" in parser.format_help()
    args = parser.parse_args(["pullback-study", "--bundle", "dist/demo", "--output-dir", str(out_dir)])
    assert args.command == "pullback-study"
    assert callable(_run)


def test_pullback_unfilled_retest_hv_down_diag_and_atr_ohlc_validation() -> None:
    from hkrocket.research.pullback_study import _compute_causal_structural_arrays

    code_id, sidx, opens, highs, lows, closes, vols, amts, brk_levels, atr14, pre20 = _base_arrays()
    reclaim_spec = EntryModeSpec("C", "C", "dryup_reclaim", max_wait=8)

    # Bar 2 dry-up retest (retest_seen=True); Bar 3 heavy-volume down day staying above support_floor (9.80);
    # no reclaim follows -> unfilled, YET diag MUST still record retest_seen=True and hv_down_after_retest=True!
    opens_u = opens.copy()
    highs_u = highs.copy()
    lows_u = lows.copy()
    closes_u = closes.copy()
    vols_u = vols.copy()
    opens_u[3], highs_u[3], lows_u[3], closes_u[3] = 10.05, 10.10, 9.85, 9.90
    vols_u[3] = 2500.0  # > 1.5 * pre20 (1500) and close (9.90) < open (10.05) while >= support_floor (9.80)
    opens_u[4:], highs_u[4:], lows_u[4:], closes_u[4:] = 10.00, 10.05, 9.90, 9.95
    st, payload, diag = _simulate_single_entry(
        code_id, sidx, opens_u, highs_u, lows_u, closes_u, vols_u, amts, brk_levels, atr14, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15, return_diag=True,
    )
    assert st == "unfilled" and payload is None
    assert diag["retest_seen"] is True
    assert diag["hv_down_after_retest"] is True

    # Malformed historical OHLC (open > high on 6 bars out of 14) must be excluded from ATR TR,
    # leaving only 8/14 valid TRs (< ATR_MIN_PERIODS=10) -> ATR must be NaN (NOT polluted!).
    n = 20
    cid = np.zeros(n, dtype="int32")
    si = np.arange(n, dtype="int64")
    o_bad = np.full(n, 10.0)
    h_bad = np.full(n, 10.5)
    l_bad = np.full(n, 9.5)
    c_bad = np.full(n, 10.1)
    v_ok = np.full(n, 1000.0)
    for k in range(6):
        o_bad[k] = 12.0  # open > high -> invalid OHLC
    atr_out, _ = _compute_causal_structural_arrays(cid, si, h_bad, l_bad, c_bad, v_ok, opens=o_bad)
    assert np.isnan(atr_out[13]), f"Expected NaN ATR with only 8/14 valid OHLC bars, got {atr_out[13]}"
    assert np.isfinite(atr_out[15]), "Once >=10/14 bars are valid OHLC, ATR should become finite"


def test_pullback_post_exit_gap_hv_down_support_break_and_zero_vol_exclusion() -> None:
    from hkrocket.research.pullback_study import _compute_causal_structural_arrays

    code_id, sidx, opens, highs, lows, closes, vols, amts, brk_levels, atr14, pre20 = _base_arrays()

    # 1) First holding day hits PT (+15%), next session has a MISSING session_index gap ->
    #    MUST keep the completed trade and mark full_window_status='gap_after_exit'!
    sidx_gap = np.array([0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype="int64")
    opens_pt = opens.copy()
    highs_pt = highs.copy()
    lows_pt = lows.copy()
    closes_pt = closes.copy()
    opens_pt[1], highs_pt[1], lows_pt[1], closes_pt[1] = 10.0, 12.0, 9.9, 11.6  # PT=+15% (11.5) hit day 1!
    st_gap, res_gap = _simulate_single_entry(
        code_id, sidx_gap, opens_pt, highs_pt, lows_pt, closes_pt, vols, amts, brk_levels, atr14, pre20,
        0, EntryModeSpec("A", "A", "chase_open", max_wait=1), horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_gap == "filled" and res_gap is not None
    assert np.isclose(res_gap["gross_return"], 0.15, atol=1e-9)
    assert res_gap["full_window_status"] == "gap_after_exit"

    # 1b) Series truncated right after PT hit on bar 1 -> MUST keep filled with partial_after_exit.
    st_tr, res_tr = _simulate_single_entry(
        code_id[:2], sidx[:2], opens_pt[:2], highs_pt[:2], lows_pt[:2], closes_pt[:2],
        vols[:2], amts[:2], brk_levels[:2], atr14[:2], pre20[:2],
        0, EntryModeSpec("A", "A", "chase_open", max_wait=1), horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_tr == "filled" and res_tr is not None
    assert np.isclose(res_tr["gross_return"], 0.15, atol=1e-9)
    assert res_tr["full_window_status"] == "partial_after_exit"

    # 1c) Gap BEFORE any exit (day 1 did NOT hit PT/SL, day 2 missing) -> MUST return gap_or_bad.
    opens_no = opens.copy()
    highs_no = highs.copy()
    lows_no = lows.copy()
    closes_no = closes.copy()
    opens_no[1], highs_no[1], lows_no[1], closes_no[1] = 10.0, 10.5, 9.8, 10.2
    st_pre, _ = _simulate_single_entry(
        code_id, sidx_gap, opens_no, highs_no, lows_no, closes_no, vols, amts, brk_levels, atr14, pre20,
        0, EntryModeSpec("A", "A", "chase_open", max_wait=1), horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_pre == "gap_or_bad"

    # 2) Heavy-volume down day after dry-up retest that ALSO closes below support_floor (9.80) ->
    #    MUST return cancelled_support_break AND set diag['hv_down_after_retest'] = True!
    reclaim_spec = EntryModeSpec("C", "C", "dryup_reclaim", max_wait=8)
    opens_sb = opens.copy()
    highs_sb = highs.copy()
    lows_sb = lows.copy()
    closes_sb = closes.copy()
    vols_sb = vols.copy()
    opens_sb[3], highs_sb[3], lows_sb[3], closes_sb[3] = 10.05, 10.10, 9.10, 9.20
    vols_sb[3] = 2500.0  # > 1.5 * pre20 (1500) and close (9.20) < prev_close (10.05) AND < support_floor (9.80)
    st_sb, payload_sb, diag_sb = _simulate_single_entry(
        code_id, sidx, opens_sb, highs_sb, lows_sb, closes_sb, vols_sb, amts, brk_levels, atr14, pre20,
        0, reclaim_spec, horizon=3, profit_take=0.15, stop_loss=-0.15, return_diag=True,
    )
    assert st_sb == "cancelled_support_break" and payload_sb is None
    assert diag_sb["retest_seen"] is True
    assert diag_sb["hv_down_after_retest"] is True

    # 3) Zero-volume days must be excluded from vol_mean_20_prev (6 zeros in prev 20 -> only 14 positive < 15 -> NaN!).
    n = 25
    cid_v = np.zeros(n, dtype="int32")
    si_v = np.arange(n, dtype="int64")
    o_v = np.full(n, 10.0)
    h_v = np.full(n, 10.5)
    l_v = np.full(n, 9.5)
    c_v = np.full(n, 10.0)
    v_arr = np.full(n, 1000.0)
    for k in range(6):
        v_arr[k] = 0.0
    _, vol_ma20 = _compute_causal_structural_arrays(cid_v, si_v, h_v, l_v, c_v, v_arr, opens=o_v)
    assert np.isnan(vol_ma20[20]), f"Expected NaN vol_ma20 with 6 zero-vol days (14/20 positive), got {vol_ma20[20]}"
    assert np.isclose(vol_ma20[21], 1000.0, atol=1e-9), "Once 15/20 prev bars are positive, mean must ignore zeros"


def test_pullback_mode_b_no_intraday_close_lookahead_and_bad_bar_after_exit() -> None:
    code_id, sidx, opens, highs, lows, closes, vols, amts, brk_levels, atr14, pre20 = _base_arrays()
    # brk_lvl = 10.0, limit_px = 10.05, trig_px(baseline) = 10.05, ATR = 0.40 -> support_floor = 9.80.
    mode_b = EntryModeSpec("B", "B", "limit_retest", fill_scenario="baseline", max_wait=5)

    # 1a) Bar 1 opens >= support_floor (10.20), low=9.40 <= close=9.50 < support_floor=9.80 <= limit_px=10.05.
    #     Causally, the resting limit fills intraday BEFORE close; it MUST NOT peek at bar 1 close to cancel!
    opens_b = opens.copy()
    highs_b = highs.copy()
    lows_b = lows.copy()
    closes_b = closes.copy()
    opens_b[1], highs_b[1], lows_b[1], closes_b[1] = 10.20, 10.30, 9.40, 9.50
    opens_b[2], highs_b[2], lows_b[2], closes_b[2] = 9.60, 10.40, 9.55, 10.20
    st_b, res_b = _simulate_single_entry(
        code_id, sidx, opens_b, highs_b, lows_b, closes_b, vols, amts, brk_levels, atr14, pre20,
        0, mode_b, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_b == "filled" and res_b is not None
    assert res_b["wait_sessions"] == 1.0
    # fill_pos=1, fill_px=10.05; holding window ends on bar 4 (high=12.5 >= 11.5575 -> PT +15%)
    # and fill-day low=9.40 sets mae_until_exit = 9.40 / 10.05 - 1.0, proving fill_px == 10.05.
    assert np.isclose(res_b["gross_return"], 0.15, atol=1e-9)
    assert np.isclose(res_b["mae_until_exit"], 9.40 / 10.05 - 1.0, atol=1e-9)
    assert np.isclose(res_b["pullback_depth"], (10.6 - 9.40) / 10.6, atol=1e-9)

    # 1b) If bar 1 OPENS below support_floor (9.70 < 9.80), cancel causally BEFORE fill.
    opens_gap = opens.copy()
    lows_gap = lows.copy()
    opens_gap[1], lows_gap[1] = 9.70, 9.60
    st_gap, _ = _simulate_single_entry(
        code_id, sidx, opens_gap, highs, lows_gap, closes, vols, amts, brk_levels, atr14, pre20,
        0, mode_b, horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_gap == "cancelled_gap_below_support"

    # 2) Clean PT hit on holding day 1, followed by zero-volume bad bar on holding day 2 ->
    #    MUST keep filled trade and mark full_window_status == 'bad_bar_after_exit'.
    opens_pt = opens.copy()
    highs_pt = highs.copy()
    lows_pt = lows.copy()
    closes_pt = closes.copy()
    vols_bad = vols.copy()
    opens_pt[1], highs_pt[1], lows_pt[1], closes_pt[1] = 10.0, 12.0, 9.9, 11.6
    vols_bad[2] = 0.0
    st_bb, res_bb = _simulate_single_entry(
        code_id, sidx, opens_pt, highs_pt, lows_pt, closes_pt, vols_bad, amts, brk_levels, atr14, pre20,
        0, EntryModeSpec("A", "A", "chase_open", max_wait=1), horizon=3, profit_take=0.15, stop_loss=-0.15,
    )
    assert st_bb == "filled" and res_bb is not None
    assert np.isclose(res_bb["gross_return"], 0.15, atol=1e-9)
    assert res_bb["full_window_status"] == "bad_bar_after_exit"
