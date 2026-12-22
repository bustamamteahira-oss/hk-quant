import pandas as pd

from hkrocket.labels.mfe_mae import compute_labels_for_security


def _bars():
    dates = pd.date_range("2024-01-01", periods=6, freq="B").date
    return pd.DataFrame({
        "stock_code": "00001", "trade_date": dates,
        "open": [10.0, 10.0, 10.5, 11.0, 12.0, 13.0],
        "high": [10.2, 11.0, 13.0, 14.0, 14.0, 14.0],
        "low": [9.8, 9.5, 10.0, 10.5, 11.0, 12.0],
        "close": [10.0, 10.5, 12.0, 13.0, 13.5, 13.8],
        "volume": [100, 100, 100, 100, 100, 100],
    })


def test_mfe_mae_uses_next_open_and_future_window():
    bars = _bars()
    row = compute_labels_for_security(bars, horizons=(3,)).iloc[0]
    assert row.entry_date == bars.iloc[1].trade_date
    assert row.entry_price == 10.0
    assert abs(row.mfe - 0.40) < 1e-9
    assert abs(row.mae - (-0.05)) < 1e-9
    assert row.days_to_20pct == 2


def test_right_edge_is_censored_not_false_negative():
    result = compute_labels_for_security(_bars(), horizons=(3,))
    assert result.iloc[-1].label_status == "insufficient_future_window"
    assert pd.isna(result.iloc[-1].mfe)


def test_long_gap_at_entry_is_not_treated_as_next_session():
    bars = _bars().iloc[:4].copy()
    bars["trade_date"] = [
        pd.Timestamp("2024-01-01").date(),
        pd.Timestamp("2024-01-20").date(),
        pd.Timestamp("2024-01-21").date(),
        pd.Timestamp("2024-01-22").date(),
    ]
    result = compute_labels_for_security(bars, horizons=(2,))
    assert result.iloc[0].label_status == "suspended_or_gap_entry"
    assert pd.isna(result.iloc[0].mfe)


def test_missing_entry_volume_is_handled_without_exception():
    bars = _bars().copy()
    bars["volume"] = pd.Series([100, pd.NA, 100, 100, 100, 100], dtype="Int64")
    result = compute_labels_for_security(bars, horizons=(2,))
    assert result.iloc[0].label_status == "entry_not_tradable_or_invalid"


def test_invalid_future_price_is_rejected():
    bars = _bars().copy()
    bars.loc[bars.index[2], "high"] = 0.0
    result = compute_labels_for_security(bars, horizons=(2,))
    assert result.iloc[0].label_status == "invalid_future_prices"


def test_gap_inside_forward_window_is_rejected():
    bars = _bars().iloc[:5].copy()
    bars["trade_date"] = [
        pd.Timestamp("2024-01-01").date(),
        pd.Timestamp("2024-01-02").date(),
        pd.Timestamp("2024-01-20").date(),
        pd.Timestamp("2024-01-21").date(),
        pd.Timestamp("2024-01-22").date(),
    ]
    result = compute_labels_for_security(bars, horizons=(2,))
    assert result.iloc[0].label_status == "suspended_or_gap_window"


def test_xhkg_session_window_does_not_stretch_past_fixed_horizon():
    from hkrocket.calendar import HKEXCalendar

    cal = HKEXCalendar()
    all_sessions = cal.sessions_in_range(
        pd.Timestamp("2026-06-01").date(), pd.Timestamp("2026-08-15").date()
    )
    # Pick every 4th XHKG session so adjacent gaps are all 4 <= 5.
    sparse_dates = all_sessions[::4][:8]
    bars = pd.DataFrame({
        "stock_code": "08218",
        "trade_date": sparse_dates,
        "open": [1.0] * 8,
        "high": [1.05, 1.10, 1.15, 1.20, 1.12, 1.10, 9.99, 9.99],
        "low": [0.98, 0.95, 0.96, 0.97, 0.98, 0.99, 0.90, 0.90],
        "close": [1.02] * 8,
        "volume": [10000] * 8,
    })
    # Default min_window_coverage=1.0 rejects the 5/20 sparse window from complete_*.
    strict_labels = compute_labels_for_security(
        bars, horizons=(20,), calendar=cal, max_entry_session_gap=5
    )
    strict_row = strict_labels.iloc[0]
    assert strict_row.window_mode == "xhkg_sessions"
    assert strict_row.label_status == "incomplete_window_coverage"
    assert strict_row.window_coverage_status == "sparse"
    assert abs(strict_row.window_coverage_ratio - 0.25) < 1e-9
    assert int(strict_row.window_span_sessions) == 20
    assert int(strict_row.window_obs_count) == 5
    assert pd.isna(strict_row.mfe)

    # Even when coverage threshold is explicitly relaxed to 0.25, window [4, 23]
    # still must NOT stretch to include sparse_dates[6] (idx 24, high=9.99).
    relaxed_labels = compute_labels_for_security(
        bars, horizons=(20,), calendar=cal, max_entry_session_gap=5, min_window_coverage=0.25
    )
    row = relaxed_labels.iloc[0]
    assert row.window_mode == "xhkg_sessions"
    assert row.label_status == "complete_raw_unadjusted"
    assert row.window_coverage_status == "partial"
    assert abs(row.window_coverage_ratio - 0.25) < 1e-9
    assert int(row.window_span_sessions) == 20
    assert int(row.window_obs_count) == 5
    assert abs(row.mfe - 0.20) < 1e-9
    assert int(row.days_to_20pct) == 9  # session idx 12 - entry idx 4 + 1 = 9


def test_xhkg_label_builder_rejects_non_session_and_duplicate_dates():
    import pytest

    from hkrocket.calendar import HKEXCalendar

    cal = HKEXCalendar()
    weekend_bars = pd.DataFrame({
        "stock_code": "00700",
        "trade_date": [pd.Timestamp("2026-12-18").date(), pd.Timestamp("2026-12-19").date()],
        "open": [100.0, 100.0],
        "high": [101.0, 101.0],
        "low": [99.0, 99.0],
        "close": [100.0, 100.0],
        "volume": [1000, 1000],
    })
    with pytest.raises(ValueError, match="Non-XHKG session dates"):
        compute_labels_for_security(weekend_bars, horizons=(1,), calendar=cal)

    dup_bars = pd.DataFrame({
        "stock_code": "00700",
        "trade_date": [pd.Timestamp("2026-12-18").date(), pd.Timestamp("2026-12-18").date()],
        "open": [100.0, 100.0],
        "high": [101.0, 101.0],
        "low": [99.0, 99.0],
        "close": [100.0, 100.0],
        "volume": [1000, 1000],
    })
    with pytest.raises(ValueError, match="Duplicate trade dates"):
        compute_labels_for_security(dup_bars, horizons=(1,), calendar=cal)
