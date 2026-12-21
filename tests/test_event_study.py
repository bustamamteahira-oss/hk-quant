import pandas as pd

from hkrocket.research.event_study import run_event_study


def test_event_study_returns_empty_without_complete_labels():
    assert run_event_study(pd.DataFrame(), pd.DataFrame()).empty


def test_event_study_calculates_hit_rate_and_lift():
    dates = pd.date_range("2024-01-01", periods=12, freq="B").date
    features = pd.DataFrame({
        "stock_code": ["00001"] * 3,
        "trade_date": [dates[0], dates[1], dates[2]],
        "amount_ratio_1d": [2.5, 3.5, 6.0],
        "return_1d": [0.04, 0.06, 0.12],
    })
    labels = pd.DataFrame({
        "stock_code": ["00001"] * 3,
        "signal_date": [dates[0], dates[1], dates[2]],
        "horizon": [20] * 3,
        "mfe": [0.35, 0.10, 0.60],
        "mae": [-0.05, -0.08, -0.12],
        "label_status": ["complete_raw_unadjusted"] * 3,
    })
    baseline = {"baseline_n": 10, "baseline_hit20": 0.3, "baseline_hit30": 0.2, "baseline_hit50": 0.1}
    result = run_event_study(features, labels, cooldown_sessions=1, baseline=baseline, session_dates=list(dates))
    assert not result.empty
    assert result.iloc[0].hit30_rate >= 0.5
