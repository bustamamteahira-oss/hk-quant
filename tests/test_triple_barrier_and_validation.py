from datetime import date

import pandas as pd
import pytest

from hkrocket.calendar import HKEXCalendar
from hkrocket.labels.triple_barrier import build_triple_barrier_labels, compute_triple_barrier_for_security
from hkrocket.research.validation import evaluate_surge_folds, generate_purged_walk_forward_splits


def _bars_from_tuples(code: str, rows: list[tuple[date, float, float, float, float, int]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"stock_code": code, "trade_date": d, "open": o, "high": h, "low": lo, "close": c, "volume": v}
        for d, o, h, lo, c, v in rows
    ])


def test_triple_barrier_outcomes_gross_without_costs():
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2026, 11, 2), date(2026, 11, 20))
    # Entry on session[1] at open=1.00; profit_take=+0.30 (1.30), stop_loss=-0.15 (0.85), horizon=5
    # 1) Upper hit strictly first (stock A): hits 1.32 on session[3] before dropping to 0.80 on session[4]
    a_rows = [
        (sessions[0], 1.00, 1.02, 0.98, 1.00, 10000),
        (sessions[1], 1.00, 1.05, 0.98, 1.02, 10000),
        (sessions[2], 1.02, 1.15, 0.99, 1.10, 10000),
        (sessions[3], 1.10, 1.32, 1.05, 1.25, 10000),
        (sessions[4], 1.25, 1.26, 0.80, 0.85, 10000),
        (sessions[5], 0.85, 0.90, 0.82, 0.88, 10000),
    ]
    # 2) Ambiguous same day (stock B): session[2] touches BOTH 1.35 and 0.80 -> conservatively label=0
    b_rows = [
        (sessions[0], 1.00, 1.00, 1.00, 1.00, 10000),
        (sessions[1], 1.00, 1.02, 0.99, 1.00, 10000),
        (sessions[2], 1.00, 1.35, 0.80, 1.10, 10000),
        (sessions[3], 1.10, 1.12, 1.05, 1.08, 10000),
        (sessions[4], 1.08, 1.10, 1.05, 1.07, 10000),
        (sessions[5], 1.07, 1.09, 1.04, 1.06, 10000),
    ]
    # 3) Lower hit strictly first, then surges later (stock C): upper_hit_any=True, barrier_label=0
    c_rows = [
        (sessions[0], 1.00, 1.00, 1.00, 1.00, 10000),
        (sessions[1], 1.00, 1.02, 0.95, 0.96, 10000),
        (sessions[2], 0.96, 0.98, 0.82, 0.84, 10000),
        (sessions[3], 0.84, 1.40, 0.84, 1.38, 10000),
        (sessions[4], 1.38, 1.40, 1.30, 1.35, 10000),
        (sessions[5], 1.35, 1.36, 1.30, 1.32, 10000),
    ]
    # 4) Timeout (stock D): never touches 1.30 or 0.85; exits at session[5] close=1.12
    d_rows = [
        (sessions[0], 1.00, 1.00, 1.00, 1.00, 10000),
        (sessions[1], 1.00, 1.05, 0.95, 1.02, 10000),
        (sessions[2], 1.02, 1.08, 0.96, 1.04, 10000),
        (sessions[3], 1.04, 1.10, 0.98, 1.06, 10000),
        (sessions[4], 1.06, 1.12, 1.00, 1.09, 10000),
        (sessions[5], 1.09, 1.15, 1.02, 1.12, 10000),
    ]
    bars = pd.concat([
        _bars_from_tuples("00001", a_rows),
        _bars_from_tuples("00002", b_rows),
        _bars_from_tuples("00003", c_rows),
        _bars_from_tuples("00004", d_rows),
    ], ignore_index=True)

    tb = build_triple_barrier_labels(
        bars, horizons=(5,), profit_take=0.30, stop_loss=-0.15,
        adjustment_type="tr_verified", calendar=cal, min_window_coverage=1.0,
    )
    first = tb[tb["signal_date"] == sessions[0]].set_index("stock_code")
    assert first.loc["00001", "barrier_outcome"] == "upper_hit"
    assert int(first.loc["00001", "barrier_label"]) == 1
    assert abs(float(first.loc["00001", "gross_return"]) - 0.30) < 1e-9
    assert int(first.loc["00001", "holding_sessions"]) == 3
    assert first.loc["00001", "label_status"] == "complete_tr_verified"
    assert bool(first.loc["00001", "upper_hit_any"]) is True

    assert first.loc["00002", "barrier_outcome"] == "ambiguous_same_day"
    assert int(first.loc["00002", "barrier_label"]) == 0
    assert bool(first.loc["00002", "is_ambiguous"]) is True
    assert bool(first.loc["00002", "upper_hit_any"]) is True
    assert abs(float(first.loc["00002", "gross_return"]) - (-0.15)) < 1e-9

    assert first.loc["00003", "barrier_outcome"] == "lower_hit"
    assert int(first.loc["00003", "barrier_label"]) == 0
    assert bool(first.loc["00003", "upper_hit_any"]) is True
    assert abs(float(first.loc["00003", "mfe"]) - 0.40) < 1e-9

    assert first.loc["00004", "barrier_outcome"] == "timeout"
    assert int(first.loc["00004", "barrier_label"]) == 0
    assert bool(first.loc["00004", "upper_hit_any"]) is False
    assert abs(float(first.loc["00004", "gross_return"]) - 0.12) < 1e-9
    assert int(first.loc["00004", "holding_sessions"]) == 5


def test_triple_barrier_rejects_sparse_window_and_invalid_params():
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2026, 11, 2), date(2026, 11, 20))
    # Skip sessions[3] so coverage over horizon=5 is 4/5 = 0.8 < 1.0
    rows = [(sessions[i], 1.0, 1.05, 0.98, 1.0, 10000) for i in (0, 1, 2, 4, 5)]
    tb = compute_triple_barrier_for_security(_bars_from_tuples("00001", rows), horizons=(5,), calendar=cal)
    r0 = tb.iloc[0]
    assert r0["label_status"] == "incomplete_window_coverage"
    assert pd.isna(r0["barrier_label"])
    assert pd.isna(r0["gross_return"])

    with pytest.raises(ValueError, match="profit_take"):
        compute_triple_barrier_for_security(_bars_from_tuples("00001", rows), profit_take=0.0, calendar=cal)
    with pytest.raises(ValueError, match="stop_loss"):
        compute_triple_barrier_for_security(_bars_from_tuples("00001", rows), stop_loss=0.15, calendar=cal)


def test_purged_walk_forward_prevents_label_overlap_and_evaluates_gross_surge():
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2025, 6, 30))
    n = len(sessions) - 10
    samples = pd.DataFrame({
        "stock_code": ["00001"] * n,
        "signal_date": sessions[:n],
        "window_end_date": sessions[10:n + 10],
        "signal_triggered": [i % 3 == 0 for i in range(n)],
        "barrier_label": [1 if i % 6 == 0 else 0 for i in range(n)],
        "barrier_outcome": ["upper_hit" if i % 6 == 0 else "timeout" for i in range(n)],
        "upper_hit_any": [i % 6 == 0 for i in range(n)],
        "mfe": [0.35 if i % 6 == 0 else 0.08 for i in range(n)],
        "mae": [-0.05] * n,
        "holding_sessions": [4 if i % 6 == 0 else 10 for i in range(n)],
    })
    folds = generate_purged_walk_forward_splits(
        samples,
        sessions,
        n_splits=2,
        min_train_sessions=40,
        test_sessions=20,
        embargo_sessions=5,
        expanding=True,
    )
    assert len(folds) == 2
    for fold in folds:
        tr = samples.iloc[fold.train_indices]
        te = samples.iloc[fold.test_indices]
        # Strict purge invariant: NO training label window ends on or after test_start_date.
        assert tr["window_end_date"].max() < fold.test_start_date
        assert te["signal_date"].min() >= fold.test_start_date
        assert te["signal_date"].max() <= fold.test_end_date
        assert fold.purged_count > 0

    metrics = evaluate_surge_folds(samples, folds)
    assert len(metrics) == 2
    assert (metrics["test_upper_hit_rate"] > metrics["train_baseline_upper_rate"]).all()
    assert (metrics["lift_vs_train_baseline"] > 1.0).all()
