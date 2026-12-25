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

    # Case D: Zero-volume future bar invalidates trade window cleanly.
    bars_zv = list(bars_ratchet)
    bars_zv[3] = (10.6, 10.8, 10.5, 10.7, 0.0)
    df_d, s2d_d = _make_bar_df(bars_zv)
    res_d = compute_ratchet_chandelier_exits(df_d, s2d_d, horizon=4)
    assert res_d["label_status"][0] != "complete_tr_verified"
    assert np.isnan(res_d["gross_return"][0])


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
    args = parser.parse_args(["ml-alpha", "--bundle", str(tmp_path), "--backend", "numpy_linear", "--horizon", "20"])
    assert args.command == "ml-alpha"
    assert args.backend == "numpy_linear"
    assert args.horizon == 20
