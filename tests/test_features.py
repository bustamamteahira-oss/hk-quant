import pandas as pd

from hkrocket.features.price_volume import compute_features_for_security


def _bars(amount_last=1000.0):
    dates = pd.date_range("2024-01-01", periods=25, freq="B").date
    return pd.DataFrame({
        "stock_code": "00001", "trade_date": dates,
        "open": [10.0] * 25, "high": [10.5] * 25, "low": [9.5] * 25,
        "close": [10.0 + i * 0.01 for i in range(25)],
        "volume": [1000] * 25, "amount": [1000.0] * 24 + [amount_last],
    })


def test_amount_baseline_excludes_signal_day():
    normal = compute_features_for_security(_bars(1000.0))
    spike = compute_features_for_security(_bars(100000.0))
    assert normal.iloc[-1].amount_ma_20_prev == spike.iloc[-1].amount_ma_20_prev
    assert spike.iloc[-1].amount_ratio_1d > normal.iloc[-1].amount_ratio_1d


def test_missing_amount_is_not_synthesized():
    bars = _bars()
    bars["amount"] = float("nan")
    result = compute_features_for_security(bars)
    assert result.amount_ratio_1d.isna().all()


def test_three_day_ratio_uses_non_overlapping_prior_baseline():
    bars = _bars()
    bars["amount"] = 100.0
    bars.loc[22:24, "amount"] = 1000.0
    result = compute_features_for_security(bars)
    assert abs(result.iloc[-1].amount_ratio_3d - 10.0) < 1e-9
    assert result.iloc[-1].median_amount_20 == 100.0


def test_consecutive_up_day_count_starts_at_one():
    bars = _bars()
    result = compute_features_for_security(bars)
    assert result.loc[1, "consecutive_up_days"] == 1
    assert result.loc[2, "consecutive_up_days"] == 2


def test_suspended_gap_does_not_compress_returns():
    from hkrocket.calendar import HKEXCalendar

    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(pd.Timestamp("2024-03-01").date(), pd.Timestamp("2024-04-10").date())[:15]
    # Drop session index 7 to simulate a 1-session suspension gap.
    kept = [d for i, d in enumerate(sessions) if i != 7]
    bars = pd.DataFrame({
        "stock_code": "00001",
        "trade_date": kept,
        "open": [10.0 + i * 0.1 for i in range(len(kept))],
        "high": [10.5 + i * 0.1 for i in range(len(kept))],
        "low": [9.5 + i * 0.1 for i in range(len(kept))],
        "close": [10.0 + i * 0.5 for i in range(len(kept))],
        "volume": [1000] * len(kept),
        "amount": [10000.0] * len(kept),
    })
    res = compute_features_for_security(bars).set_index("trade_date")
    # First session after the gap (session 8) has missing t-1 -> return_1d MUST be NaN.
    assert pd.isna(res.loc[sessions[8], "return_1d"])
    assert res.loc[sessions[8], "consecutive_up_days"] == 0.0
    # Session 12 has missing t-5 (session 7) -> return_5d MUST be NaN (not bridged!).
    assert pd.isna(res.loc[sessions[12], "return_5d"])
    assert res.loc[sessions[12], "feature_version"] == "pv_v3_xhkg"

