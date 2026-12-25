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

    # 5) Open-gap stop-loss in chase_open: bar 2 opens 8.0, lows 6.0 -> mae_until_exit=-0.20 (NOT post-open low!)
    #    and post-exit surge on bar 3 MUST NOT pollute mfe_until_exit!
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
        "cohort_signal_n", "fill_rate", "filled_gross_mean", "opportunity_adjusted_mean",
        "cancel_support_n", "cancel_chase_n", "mfe_until_exit_med", "mae_until_exit_med",
        "mae_full_window_med", "exit_day_ambig_rate",
    }.issubset(df.columns)
    # Every mode MUST share the EXACT SAME cohort_signal_n inside each (rule, split)!
    for (_, _), grp in df.groupby(["rule", "split"]):
        assert grp["cohort_signal_n"].nunique() == 1
        # Accounting identity: filled + unfilled + cancel_sup + cancel_chase + gap_or_bad == cohort_signal_n!
        sums = grp["filled_n"] + grp["unfilled_n"] + grp["cancel_support_n"] + grp["cancel_chase_n"] + grp["gap_or_bad_n"]
        assert (sums == grp["cohort_signal_n"]).all()

    parser = build_parser()
    assert "pullback-study" in parser.format_help()
    args = parser.parse_args(["pullback-study", "--bundle", "dist/demo", "--output-dir", str(out_dir)])
    assert args.command == "pullback-study"
    assert callable(_run)
