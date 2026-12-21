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
