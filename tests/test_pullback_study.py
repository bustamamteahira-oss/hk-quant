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


def _make_pullback_panel(n_days: int = 120) -> tuple[pd.DataFrame, dict[int, date]]:
    start = date(2024, 1, 2)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    sidx_to_date = {i: d for i, d in enumerate(dates)}
    rows = []
    for s_idx in range(3):
        code = f"{s_idx + 1:05d}"
        px = 2.0
        for i, d in enumerate(dates):
            sig = (i in (45, 70, 95))
            o, c = px, px * (1.03 if sig else 1.001)
            h, low = c * 1.01, o * 0.99
            vol, amt = (6_000_000.0 if sig else 1_000_000.0), (12_000_000.0 if sig else 2_000_000.0)
            # After signal 45: dips -4% on i=47 then surges +35% on i=50.
            if s_idx == 0 and i == 47:
                o, h, low, c = px * 0.99, px * 1.00, px * 0.92, px * 0.96
                vol, amt = 3_000_000.0, 6_000_000.0
            elif s_idx == 0 and i == 50:
                o, h, low, c = px, px * 1.40, px * 0.99, px * 1.38
            # After signal 70: runs away straight up (+25%) without pulling back (unfilled -> opp_adj=0!).
            elif s_idx == 1 and i in (71, 72, 73, 74, 75):
                o, h, low, c = px * 1.05, px * 1.12, px * 1.04, px * 1.10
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
                "breakout_10": bool(sig),
                "breakout_40": bool(sig),
                "close_pos": 0.90 if sig else 0.50,
                "range_20_prev": 0.20,
                "persist_amt_5d": 4 if sig else 1,
                "ret_1d": 0.03 if sig else 0.001,
                "ret_5d": 0.05,
                "ret_20d": 0.10,
                "rv_20_prev": 0.03,
                "above_ma20": True,
                "ca_prev_5s": False,
                "is_post_resume": False,
            })
    return pd.DataFrame(rows), sidx_to_date


def test_simulate_single_entry_limit_fill_and_unfilled_semantics() -> None:
    dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(15)]
    sidx_to_date = {i: d for i, d in enumerate(dates)}
    code_id = np.zeros(15, dtype="int32")
    sidx = np.arange(15, dtype="int64")
    # Signal bar 0 closes at 10.00, vol=1000.
    opens = np.array([10.0, 10.2, 9.8, 9.6, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    highs = np.array([10.1, 10.5, 10.1, 11.5, 10.2, 10.2, 10.2, 10.2, 10.2, 10.2, 10.2, 10.2, 10.2, 10.2, 10.2])
    lows = np.array([9.8, 10.1, 9.5, 9.5, 9.9, 9.9, 9.9, 9.9, 9.9, 9.9, 9.9, 9.9, 9.9, 9.9, 9.9])
    closes = np.array([10.0, 10.3, 9.6, 11.2, 10.1, 10.1, 10.1, 10.1, 10.1, 10.1, 10.1, 10.1, 10.1, 10.1, 10.1])
    vols = np.array([1000.0, 900.0, 600.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0])

    # Limit pullback -3% (limit=9.70): bar 2 dips to 9.50 (open=9.80 > 9.70) -> fills at 9.70!
    st, res = _simulate_single_entry(
        code_id, sidx, opens, highs, lows, closes, vols, 0,
        EntryModeSpec("lim", "lim", "limit_pullback", max_wait=3, dip_pct=0.03),
        horizon=3, profit_take=0.15, stop_loss=-0.15, split_cutoff=None, sidx_to_date=sidx_to_date,
    )
    assert st == "filled" and res is not None
    assert res["wait_sessions"] == 2.0
    # Bar 3 high=11.50 >= 9.70*1.15=11.155 -> hits +15% profit take cleanly!
    assert np.isclose(res["gross_return"], 0.15, atol=1e-9)

    # Limit pullback -10% (limit=9.00): never reached within 3 days -> unfilled!
    st_u, res_u = _simulate_single_entry(
        code_id, sidx, opens, highs, lows, closes, vols, 0,
        EntryModeSpec("deep", "deep", "limit_pullback", max_wait=3, dip_pct=0.10),
        horizon=3, profit_take=0.15, stop_loss=-0.15, split_cutoff=None, sidx_to_date=sidx_to_date,
    )
    assert st_u == "unfilled" and res_u is None

    # Close dry-up pullback (-3% & vol<=0.7x): bar 2 closes 9.60<=9.70 with vol 600<=700 -> fills at 9.60 close;
    # barrier starts strictly on bar 3 -> high 11.50 >= 9.60*1.15=11.04 -> +15%!
    st_v, res_v = _simulate_single_entry(
        code_id, sidx, opens, highs, lows, closes, vols, 0,
        EntryModeSpec("cv", "cv", "close_vol_pullback", max_wait=3, dip_pct=0.03, vol_ratio_max=0.70),
        horizon=3, profit_take=0.15, stop_loss=-0.15, split_cutoff=None, sidx_to_date=sidx_to_date,
    )
    assert st_v == "filled" and res_v is not None
    assert np.isclose(res_v["gross_return"], 0.15, atol=1e-9)

    # Limit pullback with intraday same-bar stop-out: MUST trigger stop conservatively (ignores same-bar high!).
    highs_whip = highs.copy()
    lows_whip = lows.copy()
    highs_whip[2] = 15.0
    lows_whip[2] = 8.0  # below 9.70*0.85=8.245
    st_w, res_w = _simulate_single_entry(
        code_id, sidx, opens, highs_whip, lows_whip, closes, vols, 0,
        EntryModeSpec("lim", "lim", "limit_pullback", max_wait=3, dip_pct=0.03),
        horizon=3, profit_take=0.15, stop_loss=-0.15, split_cutoff=None, sidx_to_date=sidx_to_date,
    )
    assert st_w == "filled" and res_w is not None
    assert np.isclose(res_w["gross_return"], -0.15, atol=1e-9)


def test_run_pullback_study_and_cli_parser(tmp_path: Path) -> None:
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
    assert (out_dir / "pullback_summary.json").exists()
    df = pd.read_csv(res["comparison_csv"])
    assert {"fill_rate", "filled_gross_mean", "opportunity_adjusted_mean"}.issubset(df.columns)
    # Opportunity-adjusted mean equals filled_gross_mean * fill_rate whenever filled_n > 0!
    ok = df[df["filled_n"] > 0]
    np.testing.assert_allclose(
        ok["opportunity_adjusted_mean"].to_numpy(),
        (ok["filled_gross_mean"] * ok["fill_rate"]).to_numpy(),
        atol=1e-12,
    )

    parser = build_parser()
    assert "pullback-study" in parser.format_help()
    args = parser.parse_args(["pullback-study", "--bundle", "dist/demo", "--output-dir", str(out_dir)])
    assert args.command == "pullback-study"
    assert callable(_run)
