from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from hkrocket.research.daily_monitor import _evaluate_ledger_row_chandelier
from hkrocket.research.ml_alpha import compute_ratchet_chandelier_exits


def _build_pair(
    bars: list[tuple[int, float, float, float, float, float]],
    *,
    horizon: int = 5,
    max_data_sidx: int = 10,
    max_entry_session_gap: int = 1,
) -> tuple[dict, dict]:
    """Run identical OHLCV bars through BOTH research backtest and forward ledger engines."""
    base_dates = [
        date(2026, 3, 2), date(2026, 3, 3), date(2026, 3, 4), date(2026, 3, 5), date(2026, 3, 6),
        date(2026, 3, 9), date(2026, 3, 10), date(2026, 3, 11), date(2026, 3, 12), date(2026, 3, 13),
        date(2026, 3, 16),
    ]
    sidx_to_date = {i: d for i, d in enumerate(base_dates)}
    date_to_sidx = {d: i for i, d in enumerate(base_dates)}

    rows_bt = []
    rows_fw = []
    for s_i, o, h, low, c, vol in bars:
        rows_bt.append({
            "stock_code": "00517",
            "session_index": s_i,
            "trade_date": sidx_to_date[s_i],
            "tr_open": o,
            "tr_high": h,
            "tr_low": low,
            "tr_close": c,
            "volume": vol,
        })
        if s_i > 0:
            rows_fw.append({
                "stock_code": "00517",
                "session_index": s_i,
                "trade_date": sidx_to_date[s_i],
                "raw_open": o,
                "raw_volume": vol,
                "tr_open": o,
                "tr_high": h,
                "tr_low": low,
                "tr_close": c,
            })

    bt = compute_ratchet_chandelier_exits(
        pd.DataFrame(rows_bt),
        sidx_to_date,
        horizon=horizon,
        initial_sl=-0.15,
        ratchet_arm=0.20,
        ratchet_lock=0.05,
        trail_arm=0.30,
        trail_pct=0.12,
        max_entry_session_gap=max_entry_session_gap,
    )
    bt_0 = {
        "entry_date": bt["entry_date"][0],
        "exit_date": bt["exit_date"][0],
        "exit_price": bt["exit_price"][0],
        "gross_return": bt["gross_return"][0],
        "holding_sessions": bt["holding_sessions"][0],
        "chandelier_reason": bt["exit_reason"][0],
        "mfe_until_exit": bt["mfe_until_exit"][0],
        "mae_until_exit": bt["mae_until_exit"][0],
        "full_window_status": bt["full_window_status"][0],
    }

    row_sig = {
        "signal_date": sidx_to_date[0],
        "stock_code": "00517",
        "horizon": horizon,
        "stop_loss": -0.15,
        "ratchet_arm": 0.20,
        "ratchet_lock": 0.05,
        "trail_arm": 0.30,
        "trail_pct": 0.12,
        "entry_max_gap": max_entry_session_gap,
        "tr_close_sig": float(bars[0][4]),
        "exit_mode": "ratchet_chandelier",
    }
    fw = _evaluate_ledger_row_chandelier(
        row_sig,
        pd.DataFrame(rows_fw),
        date_to_sidx,
        sidx_to_date[max_data_sidx],
        max_entry_session_gap=max_entry_session_gap,
    )
    fw_0 = {
        "entry_date": fw["entry_date"],
        "exit_date": fw["tb_exit_date"],
        "exit_price": fw["exit_price"],
        "gross_return": fw["tb_exit_ret"],
        "holding_sessions": fw["tb_holding_sessions"],
        "chandelier_reason": fw["chandelier_reason"],
        "mfe_until_exit": fw["mfe_until_exit"],
        "mae_until_exit": fw["mae_until_exit"],
        "full_window_status": fw["full_window_status"],
    }
    return bt_0, fw_0


def _assert_parity(bt_0: dict, fw_0: dict, *, check_full_status: bool = True) -> None:
    assert bt_0["entry_date"] == fw_0["entry_date"]
    assert bt_0["exit_date"] == fw_0["exit_date"]
    assert bt_0["chandelier_reason"] == fw_0["chandelier_reason"]
    if check_full_status:
        assert bt_0["full_window_status"] == fw_0["full_window_status"]
    for k in ("exit_price", "gross_return", "holding_sessions", "mfe_until_exit", "mae_until_exit"):
        bv, fv = bt_0[k], fw_0[k]
        if bv is None or (isinstance(bv, float) and np.isnan(bv)):
            assert fv is None or (isinstance(fv, float) and np.isnan(fv)), f"{k}: bt={bv} fw={fv}"
        else:
            assert float(fv) == pytest.approx(float(bv), rel=1e-12, abs=1e-12), f"{k}: bt={bv} fw={fv}"


def test_chandelier_parity_across_all_edge_cases() -> None:
    sig = (0, 10.0, 10.1, 9.9, 10.0, 1000.0)

    # 1. Day-1 intraday initial stop (mfe_until_exit must be -0.15 in BOTH engines, no entry-open floor).
    bt1, fw1 = _build_pair([
        sig,
        (1, 10.0, 10.5, 8.0, 9.0, 1000.0),
        (2, 9.0, 9.2, 8.8, 9.1, 1000.0),
        (3, 9.1, 9.3, 8.9, 9.2, 1000.0),
        (4, 9.2, 9.4, 9.0, 9.3, 1000.0),
        (5, 9.3, 9.5, 9.1, 9.4, 1000.0),
    ])
    assert bt1["chandelier_reason"] == "initial_stop"
    assert bt1["mfe_until_exit"] == pytest.approx(-0.15)
    _assert_parity(bt1, fw1)

    # 2. Same-day +25% surge AND -20% drop on Day 1 -> conservative initial_stop (NO same-day ratchet!).
    bt2, fw2 = _build_pair([
        sig,
        (1, 10.0, 12.5, 8.0, 11.0, 1000.0),
        (2, 11.0, 11.2, 10.8, 11.0, 1000.0),
        (3, 11.0, 11.2, 10.8, 11.0, 1000.0),
        (4, 11.0, 11.2, 10.8, 11.0, 1000.0),
        (5, 11.0, 11.2, 10.8, 11.0, 1000.0),
    ])
    assert bt2["chandelier_reason"] == "initial_stop"
    assert bt2["exit_price"] == pytest.approx(8.5)
    _assert_parity(bt2, fw2)

    # 3. Day 1 arms ratchet (+22%), Day 2 hits +5% profit lock (ratchet_stop).
    bt3, fw3 = _build_pair([
        sig,
        (1, 10.0, 12.2, 9.9, 11.8, 1000.0),
        (2, 11.0, 11.1, 10.2, 10.4, 1000.0),
        (3, 10.4, 10.5, 10.2, 10.3, 1000.0),
        (4, 10.3, 10.4, 10.1, 10.2, 1000.0),
        (5, 10.2, 10.3, 10.0, 10.1, 1000.0),
    ])
    assert bt3["chandelier_reason"] == "ratchet_stop"
    assert bt3["exit_price"] == pytest.approx(10.5)
    _assert_parity(bt3, fw3)

    # 4. Day 1 arms Chandelier (+40% -> stop 12.32), Day 2 gaps down to 11.8 -> actual open fill!
    bt4, fw4 = _build_pair([
        sig,
        (1, 10.0, 14.0, 9.8, 13.5, 1000.0),
        (2, 11.8, 12.6, 11.5, 12.2, 1000.0),
        (3, 12.2, 12.4, 12.0, 12.1, 1000.0),
        (4, 12.1, 12.3, 11.9, 12.0, 1000.0),
        (5, 12.0, 12.2, 11.8, 11.9, 1000.0),
    ])
    assert bt4["chandelier_reason"] == "chandelier_gap"
    assert bt4["exit_price"] == pytest.approx(11.8)
    _assert_parity(bt4, fw4)

    # 5. Stop hit on Day 2, suspension gap on Day 4 -> exit retained, gap_after_exit.
    bt5, fw5 = _build_pair([
        sig,
        (1, 10.0, 14.0, 9.8, 13.5, 1000.0),
        (2, 13.0, 13.1, 12.0, 12.2, 1000.0),
        (4, 12.2, 12.4, 12.0, 12.1, 1000.0),
        (5, 12.1, 12.3, 11.9, 12.0, 1000.0),
    ])
    assert bt5["chandelier_reason"] == "chandelier_stop"
    assert bt5["full_window_status"] == "gap_after_exit"
    _assert_parity(bt5, fw5)

    # 6. Initial stop on Day 1, zero-volume bar on Day 3 -> exit retained, bad_bar_after_exit.
    bt6, fw6 = _build_pair([
        sig,
        (1, 10.0, 10.2, 8.2, 8.4, 1000.0),
        (2, 8.4, 8.5, 8.3, 8.4, 1000.0),
        (3, 8.4, 8.5, 8.3, 8.4, 0.0),
        (4, 8.4, 8.5, 8.3, 8.4, 1000.0),
        (5, 8.4, 8.5, 8.3, 8.4, 1000.0),
    ])
    assert bt6["chandelier_reason"] == "initial_stop"
    assert bt6["full_window_status"] == "bad_bar_after_exit"
    _assert_parity(bt6, fw6)

    # 7. Pre-exit gap AND pre-exit zero-volume bar -> both reject cleanly with identical statuses.
    bt7g, fw7g = _build_pair([sig, (1, 10.0, 10.2, 9.9, 10.1, 1000.0), (3, 8.0, 8.2, 7.8, 8.0, 1000.0)])
    assert bt7g["chandelier_reason"] == "suspended_or_gap_window"
    _assert_parity(bt7g, fw7g)

    bt7b, fw7b = _build_pair([sig, (1, 10.0, 10.2, 9.9, 10.1, 1000.0), (2, 10.1, 10.2, 10.0, 10.1, 0.0)])
    assert bt7b["chandelier_reason"] == "bad_future_bar"
    _assert_parity(bt7b, fw7b)

    # 8. Tail right-censored exit (partial_after_exit) AND full timeout.
    bt8p, fw8p = _build_pair([sig, (1, 10.0, 10.2, 8.2, 8.4, 1000.0), (2, 8.4, 8.5, 8.3, 8.4, 1000.0)], max_data_sidx=2)
    assert bt8p["full_window_status"] == "partial_after_exit"
    _assert_parity(bt8p, fw8p)

    bt8t, fw8t = _build_pair([
        sig,
        (1, 10.0, 10.3, 9.8, 10.1, 1000.0),
        (2, 10.1, 10.4, 9.9, 10.2, 1000.0),
        (3, 10.2, 10.5, 10.0, 10.3, 1000.0),
        (4, 10.3, 10.6, 10.1, 10.4, 1000.0),
        (5, 10.4, 10.7, 10.2, 10.5, 1000.0),
    ])
    assert bt8t["chandelier_reason"] == "timeout"
    assert bt8t["gross_return"] == pytest.approx(0.05)
    _assert_parity(bt8t, fw8t)

    # 9. Delayed resume past T+1 -> both reject entry when max_entry_session_gap=1.
    bt9, fw9 = _build_pair([sig, (3, 10.0, 10.5, 9.9, 10.3, 1000.0)], max_entry_session_gap=1)
    assert bt9["entry_date"] is None
    assert fw9["chandelier_reason"] == "gap_entry"
    assert np.isnan(bt9["gross_return"]) and np.isnan(fw9["gross_return"])
