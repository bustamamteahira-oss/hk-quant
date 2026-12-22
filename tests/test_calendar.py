from datetime import date

import pandas as pd

from hkrocket.calendar import HKEXCalendar
from hkrocket.labels.mfe_mae import compute_labels_for_security
from hkrocket.storage.duckdb_store import DuckDBStore


def test_xhkg_calendar_recognizes_weekends_and_holidays():
    cal = HKEXCalendar()
    # 2026-12-18 (Fri) is open; 2026-12-19 (Sat), 2026-12-20 (Sun), 2026-12-25 (Xmas) closed.
    assert cal.is_session(date(2026, 12, 18))
    assert not cal.is_session(date(2026, 12, 19))
    assert not cal.is_session(date(2026, 12, 20))
    assert not cal.is_session(date(2026, 12, 25))
    assert cal.is_session(date(2026, 12, 21))
    assert cal.session_distance(date(2026, 12, 18), date(2026, 12, 21)) == 1
    assert cal.session_distance(date(2026, 12, 21), date(2026, 12, 18)) == -1
    assert cal.session_distance(date(2026, 12, 18), date(2026, 12, 18)) == 0


def test_xhkg_calendar_extends_safely_beyond_library_horizon():
    import pytest

    cal = HKEXCalendar()
    assert cal.is_authoritative_date(date(2026, 12, 18)) is True
    assert cal.is_authoritative_date(date(2005, 1, 3)) is False
    assert cal.is_authoritative_date(date(2040, 1, 2)) is False

    far_start = date(2040, 1, 2)
    far_end = date(2040, 1, 6)
    sessions = cal.sessions_in_range(far_start, far_end)
    assert len(sessions) == 5
    assert cal.session_distance(date(2040, 1, 2), date(2040, 1, 4)) == 2

    approx_frame = cal.build_calendar_frame(far_start, far_end)
    assert approx_frame["is_approximate"].all()
    assert (approx_frame["calendar_source"] == "approx_mon_fri").all()

    auth_frame = cal.build_calendar_frame(date(2026, 12, 14), date(2026, 12, 21))
    assert not auth_frame["is_approximate"].any()
    assert (auth_frame["calendar_source"] == "exchange_calendars:XHKG").all()

    with pytest.raises(ValueError, match="outside authoritative"):
        cal.sessions_in_range(far_start, far_end, allow_approx=False)
    with pytest.raises(ValueError, match="outside authoritative"):
        cal.is_session(far_start, allow_approx=False)
    with pytest.raises(ValueError, match="outside authoritative"):
        cal.session_distance(far_start, far_end, allow_approx=False)


def test_trading_calendar_persists_in_duckdb(tmp_path):
    cal = HKEXCalendar()
    full_frame = cal.build_calendar_frame(date(2026, 12, 14), date(2026, 12, 21))
    sub_frame = cal.build_calendar_frame(date(2026, 12, 18), date(2026, 12, 21))
    with DuckDBStore(tmp_path / "cal.duckdb", tmp_path / "raw") as store:
        assert store.save_trading_calendar(full_frame) == len(full_frame)
        before = store.query_df(
            "SELECT trade_date, session_index, prev_trade_date, next_trade_date "
            "FROM trading_calendar WHERE exchange = 'XHKG' ORDER BY trade_date"
        )
        assert len(before) == len(full_frame)
        assert before["session_index"].diff().dropna().eq(1).all()
        # Overwrite overlapping subrange; global indices and boundary neighbors must stay intact.
        assert store.save_trading_calendar(sub_frame) == len(sub_frame)
        after = store.query_df(
            "SELECT trade_date, session_index, prev_trade_date, next_trade_date "
            "FROM trading_calendar WHERE exchange = 'XHKG' ORDER BY trade_date"
        )
        after["trade_date"] = pd.to_datetime(after["trade_date"]).dt.date
        row_18 = after[after["trade_date"] == date(2026, 12, 18)].iloc[0]
        row_21 = after[after["trade_date"] == date(2026, 12, 21)].iloc[0]
        before["trade_date"] = pd.to_datetime(before["trade_date"]).dt.date
        orig_18 = before[before["trade_date"] == date(2026, 12, 18)].iloc[0]
        assert int(row_18["session_index"]) == int(orig_18["session_index"])
        assert pd.Timestamp(row_18["prev_trade_date"]).date() == date(2026, 12, 17)
        assert pd.Timestamp(row_21["next_trade_date"]).date() == date(2026, 12, 22)


def test_labels_support_xhkg_session_gap_and_adjustment_status():
    cal = HKEXCalendar()
    bars = pd.DataFrame({
        "stock_code": ["00700"] * 4,
        "trade_date": [
            date(2026, 12, 17),
            date(2026, 12, 18),
            date(2026, 12, 21),
            date(2026, 12, 22),
        ],
        "open": [100.0, 100.0, 105.0, 110.0],
        "high": [102.0, 110.0, 125.0, 130.0],
        "low": [99.0, 98.0, 104.0, 108.0],
        "close": [101.0, 106.0, 120.0, 125.0],
        "volume": [1000, 1000, 1000, 1000],
    })
    labels = compute_labels_for_security(
        bars,
        horizons=(2,),
        adjustment_type="qfq",
        calendar=cal,
        max_entry_session_gap=1,
    )
    assert labels.iloc[0]["label_status"] == "complete_qfq"
    assert labels.iloc[0]["price_basis"] == "qfq"
    assert abs(labels.iloc[0]["mfe"] - 0.25) < 1e-9
