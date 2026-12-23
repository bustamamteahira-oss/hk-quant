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
    assert (metrics["embargo_applied"] == False).all()  # noqa: E712
    assert "post_test_embargo_window_count" in metrics.columns


def test_triple_barrier_opening_gap_through_precedes_ambiguous_and_uses_open_price():
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2026, 11, 2), date(2026, 11, 20))
    # Entry on session[1] at open=1.00; pt=+0.30 (1.30), sl=-0.15 (0.85), horizon=4
    # A: opens at 0.45 (-55%), rallies intraday to 1.35 (+35%) -> definite lower_hit at 0.45 (NOT ambiguous)
    gap_dn_rally = [
        (sessions[0], 1.00, 1.00, 1.00, 1.00, 10000),
        (sessions[1], 1.00, 1.05, 0.98, 1.02, 10000),
        (sessions[2], 0.45, 1.35, 0.40, 1.10, 10000),
        (sessions[3], 1.10, 1.12, 1.05, 1.08, 10000),
        (sessions[4], 1.08, 1.10, 1.05, 1.07, 10000),
    ]
    # B: opens at 1.60 (+60%), drops intraday to 0.80 (-20%) -> definite upper_hit at 1.60 (NOT ambiguous)
    gap_up_drop = [
        (sessions[0], 1.00, 1.00, 1.00, 1.00, 10000),
        (sessions[1], 1.00, 1.05, 0.98, 1.02, 10000),
        (sessions[2], 1.60, 1.70, 0.80, 0.90, 10000),
        (sessions[3], 0.90, 0.95, 0.88, 0.92, 10000),
        (sessions[4], 0.92, 0.95, 0.90, 0.91, 10000),
    ]
    # C: opens at 0.45 (-55%), never returns above 0.50 -> lower_hit with actual -0.55 gross_return
    gap_dn_flat = [
        (sessions[0], 1.00, 1.00, 1.00, 1.00, 10000),
        (sessions[1], 1.00, 1.05, 0.98, 1.02, 10000),
        (sessions[2], 0.45, 0.50, 0.40, 0.48, 10000),
        (sessions[3], 0.48, 0.50, 0.46, 0.47, 10000),
        (sessions[4], 0.47, 0.49, 0.45, 0.46, 10000),
    ]
    bars = pd.concat([
        _bars_from_tuples("00001", gap_dn_rally),
        _bars_from_tuples("00002", gap_up_drop),
        _bars_from_tuples("00003", gap_dn_flat),
    ], ignore_index=True)

    tb = build_triple_barrier_labels(
        bars, horizons=(4,), profit_take=0.30, stop_loss=-0.15,
        adjustment_type="tr_verified", calendar=cal, min_window_coverage=1.0,
    )
    first = tb[tb["signal_date"] == sessions[0]].set_index("stock_code")
    assert first.loc["00001", "barrier_outcome"] == "lower_hit"
    assert int(first.loc["00001", "barrier_label"]) == 0
    assert bool(first.loc["00001", "is_ambiguous"]) is False
    assert bool(first.loc["00001", "upper_hit_any"]) is True
    assert abs(float(first.loc["00001", "gross_return"]) - (-0.55)) < 1e-9

    assert first.loc["00002", "barrier_outcome"] == "upper_hit"
    assert int(first.loc["00002", "barrier_label"]) == 1
    assert bool(first.loc["00002", "is_ambiguous"]) is False
    assert abs(float(first.loc["00002", "gross_return"]) - 0.60) < 1e-9

    assert first.loc["00003", "barrier_outcome"] == "lower_hit"
    assert abs(float(first.loc["00003", "gross_return"]) - (-0.55)) < 1e-9


def test_evaluate_surge_folds_uses_unified_complete_label_denominator():
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2025, 4, 30))
    # Train: 20 sessions (10 valid labels, 5 upper_hit -> base_rate=0.5); Test: 5 triggered signals (3 valid, 2 incomplete)
    rows = []
    for i in range(40):
        rows.append({
            "stock_code": "00001",
            "signal_date": sessions[i],
            "window_end_date": sessions[i + 5],
            "signal_triggered": False,
            "barrier_label": 1 if i % 2 == 0 else 0,
            "label_status": "complete_tr_verified",
            "barrier_outcome": "upper_hit" if i % 2 == 0 else "timeout",
            "upper_hit_any": i % 2 == 0,
            "mfe": 0.35 if i % 2 == 0 else 0.05,
            "mae": -0.05,
            "holding_sessions": 3,
        })
    test_specs = [
        (1, "complete_tr_verified", "upper_hit", True, 0.40, -0.02, 2),
        (0, "complete_tr_verified", "lower_hit", True, 0.31, -0.18, 4),
        (0, "complete_tr_verified", "timeout", False, 0.12, -0.04, 5),
        (None, "insufficient_future_window", "not_evaluated", None, None, None, None),
        (None, "incomplete_window_coverage", "not_evaluated", None, None, None, None),
    ]
    for k, (lbl, st, outc, uany, mfe, mae, hs) in enumerate(test_specs):
        rows.append({
            "stock_code": "00001",
            "signal_date": sessions[40 + k],
            "window_end_date": sessions[45 + k],
            "signal_triggered": True,
            "barrier_label": lbl,
            "label_status": st,
            "barrier_outcome": outc,
            "upper_hit_any": uany,
            "mfe": mfe,
            "mae": mae,
            "holding_sessions": hs,
        })
    df = pd.DataFrame(rows)
    folds = generate_purged_walk_forward_splits(
        df, sessions, n_splits=1, min_train_sessions=30, test_sessions=5, embargo_sessions=3,
    )
    res = evaluate_surge_folds(df, folds)
    row = res.iloc[0]
    assert int(row["test_signal_count"]) == 5
    assert int(row["test_valid_label_count"]) == 3
    assert int(row["test_incomplete_count"]) == 2
    assert abs(float(row["test_valid_label_coverage"]) - 0.6) < 1e-9
    # Denominator is strictly 3 valid labels for ALL rates:
    assert abs(float(row["test_upper_hit_rate"]) - 1.0 / 3.0) < 1e-9
    assert abs(float(row["test_upper_hit_any_rate"]) - 2.0 / 3.0) < 1e-9
    assert abs(float(row["test_lower_hit_rate"]) - 1.0 / 3.0) < 1e-9
    assert abs(float(row["test_timeout_rate"]) - 1.0 / 3.0) < 1e-9
    assert abs(float(row["test_ambiguous_rate"]) - 0.0) < 1e-9
    rate_sum = (
        row["test_upper_hit_rate"]
        + row["test_lower_hit_rate"]
        + row["test_ambiguous_rate"]
        + row["test_timeout_rate"]
    )
    assert abs(float(rate_sum) - 1.0) < 1e-9


def test_walk_forward_excludes_real_triple_barrier_immature_tail_and_rejects_unexpected_nulls():
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2025, 4, 30))[:45]
    # Monotonic rally every 10th bar so real Triple-Barrier produces both complete and tail immature rows.
    rows = [
        (
            d,
            1.00,
            1.35 if i % 10 == 5 else 1.05,
            0.98,
            1.02,
            10000,
        )
        for i, d in enumerate(sessions)
    ]
    tb = build_triple_barrier_labels(
        _bars_from_tuples("00001", rows),
        horizons=(5,),
        profit_take=0.30,
        stop_loss=-0.15,
        adjustment_type="tr_verified",
        calendar=cal,
        min_window_coverage=1.0,
    )
    immature_rows = tb[tb["window_end_date"].isna()]
    assert len(immature_rows) == 5
    assert (immature_rows["label_status"] == "insufficient_future_window").all()

    tb["signal_triggered"] = True
    # Shuffle slightly to verify positional index alignment after exclusion.
    tb_shuffled = tb.sample(frac=1.0, random_state=7).reset_index(drop=True)

    folds = generate_purged_walk_forward_splits(
        tb_shuffled,
        sessions,
        n_splits=1,
        min_train_sessions=25,
        test_sessions=10,
        embargo_sessions=3,
    )
    assert len(folds) == 1
    fold = folds[0]
    assert fold.excluded_immature_count == 5
    tr = tb_shuffled.iloc[fold.train_indices]
    te = tb_shuffled.iloc[fold.test_indices]
    assert tr["window_end_date"].notna().all()
    assert te["window_end_date"].notna().all()
    assert (tr["label_status"] != "insufficient_future_window").all()
    assert (te["label_status"] != "insufficient_future_window").all()
    assert tr["window_end_date"].max() < fold.test_start_date
    assert fold.test_end_date == sessions[39]
    assert len(te) == 10

    metrics = evaluate_surge_folds(tb_shuffled, folds)
    assert int(metrics.iloc[0]["excluded_immature_count"]) == 5
    assert int(metrics.iloc[0]["test_signal_count"]) == 10
    assert int(metrics.iloc[0]["test_valid_label_count"]) == 10
    assert int(metrics.iloc[0]["test_incomplete_count"]) == 0

    # All-immature input returns [] cleanly.
    assert generate_purged_walk_forward_splits(immature_rows, sessions, n_splits=1, min_train_sessions=1, test_sessions=1) == []

    # Corrupted null window_end_date on a non-immature row still fails closed.
    bad_complete = tb_shuffled.copy()
    first_complete_idx = bad_complete.index[bad_complete["label_status"] == "complete_tr_verified"][0]
    bad_complete.loc[first_complete_idx, "window_end_date"] = None
    with pytest.raises(ValueError, match="unexpected null"):
        generate_purged_walk_forward_splits(bad_complete, sessions, n_splits=1, min_train_sessions=25, test_sessions=10)

    # Missing label_status column cannot prove null window_end_date is immature -> fails closed.
    with pytest.raises(ValueError, match="unexpected null"):
        generate_purged_walk_forward_splits(
            tb_shuffled.drop(columns=["label_status"]), sessions, n_splits=1, min_train_sessions=25, test_sessions=10
        )
