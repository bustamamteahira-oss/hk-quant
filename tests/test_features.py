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
