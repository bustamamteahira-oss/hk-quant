import numpy as np
import pandas as pd
import pytest

from hkrocket.research.event_study import run_event_study, write_event_study_report


def _fixtures():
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
        "horizon": [10, 20, 30],
        "mfe": [0.35, 0.10, 0.60],
        "mae": [-0.05, -0.08, -0.12],
        "label_status": ["complete_raw_unadjusted"] * 3,
        "window_coverage_ratio": [1.0, 1.0, 1.0],
    })
    return dates, features, labels


def test_event_study_returns_empty_without_complete_labels():
    assert run_event_study(pd.DataFrame(), pd.DataFrame()).empty


def test_event_study_calculates_hit_rate_and_lift():
    dates, features, labels = _fixtures()
    baseline = {"baseline_n": 10, "baseline_hit20": 0.3, "baseline_hit30": 0.2, "baseline_hit50": 0.1}
    result = run_event_study(
        features, labels.iloc[[1]].assign(horizon=20), cooldown_sessions=1,
        baseline=baseline, session_dates=list(dates), horizon=20,
    )
    assert not result.empty
    assert result.iloc[0].hit30_rate == 0.0


def test_event_study_selects_requested_horizon():
    dates, features, labels = _fixtures()
    result = run_event_study(
        features, labels, cooldown_sessions=1,
        session_dates=list(dates), horizon=10,
    )
    assert not result.empty
    assert result.iloc[0].horizon == 10


def test_missing_session_date_fails_loudly():
    _, features, labels = _fixtures()
    one = features.iloc[[0]].copy()
    one["trade_date"] = pd.Timestamp("2024-02-01").date()
    lab = labels.iloc[[0]].copy()
    lab["signal_date"] = one.iloc[0].trade_date
    with pytest.raises(ValueError, match="missing from session index"):
        run_event_study(
            one, lab, cooldown_sessions=1, session_dates=[pd.Timestamp("2024-01-01").date()],
            horizon=10,
        )


def test_nan_baseline_renders_as_na_not_nanx(tmp_path):
    dates, features, labels = _fixtures()
    result = run_event_study(
        features.iloc[[0]], labels.iloc[[0]], cooldown_sessions=1,
        baseline={"baseline_n": 0, "baseline_hit20": np.nan, "baseline_hit30": np.nan, "baseline_hit50": np.nan},
        session_dates=list(dates), horizon=10,
    )
    _, report_path = write_event_study_report(result, tmp_path)
    report = report_path.read_text(encoding="utf-8")
    assert "n/a" in report
    assert "nanx" not in report


def test_event_study_filters_sparse_window_coverage():
    dates, features, labels = _fixtures()
    sparse = labels.iloc[[0]].copy()
    sparse["window_coverage_ratio"] = 0.5
    assert run_event_study(
        features.iloc[[0]], sparse, cooldown_sessions=1, session_dates=list(dates),
        horizon=10, min_window_coverage=1.0,
    ).empty
    res = run_event_study(
        features.iloc[[0]], sparse, cooldown_sessions=1, session_dates=list(dates),
        horizon=10, min_window_coverage=0.5,
    )
    assert len(res) >= 1


def test_event_study_missing_coverage_column_fails_closed():
    dates, features, labels = _fixtures()
    legacy = labels.drop(columns=["window_coverage_ratio"])
    with pytest.raises(ValueError, match="window_coverage_ratio"):
        run_event_study(
            features.iloc[[0]], legacy.iloc[[0]], cooldown_sessions=1,
            session_dates=list(dates), horizon=10,
        )

