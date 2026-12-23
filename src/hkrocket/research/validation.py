from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """A single strictly-forward purged chronological walk-forward split.

    Because training rows always precede ``test_start_date``, overlap leakage is eliminated
    by **purging** all training rows with ``window_end_date >= test_start_date``.
    ``post_test_embargo_window_count`` is a **diagnostic count** of post-test samples inside
    ``[test_end_date + 1, test_end_date + embargo_sessions]`` (it is NOT removed from the
    prior training set, since forward walk-forward does not train on future data).
    """

    fold_id: int
    train_start_date: date
    train_end_date: date
    test_start_date: date
    test_end_date: date
    train_indices: np.ndarray
    test_indices: np.ndarray
    purged_count: int
    post_test_embargo_window_count: int
    embargo_applied: bool = False
    excluded_immature_count: int = 0


def generate_purged_walk_forward_splits(
    samples: pd.DataFrame,
    session_dates: list[date],
    *,
    signal_date_col: str = "signal_date",
    label_end_col: str = "window_end_date",
    status_col: str = "label_status",
    n_splits: int = 4,
    min_train_sessions: int = 250,
    test_sessions: int = 120,
    embargo_sessions: int = 20,
    expanding: bool = True,
) -> list[WalkForwardFold]:
    """Generate leak-free strictly-forward Purged Walk-Forward splits on XHKG sessions.

    Purge & feature-horizon invariants:
    - All features consumed by downstream models MUST use data ``<= signal_date``
      (i.e. ``<= entry_session - 1`` for next-session-open entry).
    - Tail rows emitted by the labeler with ``label_status == 'insufficient_future_window'``
      and null ``window_end_date`` are excluded from fold construction (preserving original
      positional indices in ``samples``) and counted in ``excluded_immature_count`` rather
      than failing or entering any label denominator. Any other null ``window_end_date``
      (or null when ``status_col`` is absent) still raises ``ValueError``.
    - For every fold with test window ``[test_start_sidx, test_end_sidx]``, any training row
      whose forward label interval ``[signal_sidx, label_end_sidx]`` overlaps the test window
      (``label_end_sidx >= test_start_sidx``) is **purged** from training.
    - Because training strictly precedes ``test_start_sidx``, post-test embargo is not needed
      to prevent leakage into training; ``post_test_embargo_window_count`` reports how many
      rows fall in the post-test buffer ``(test_end_sidx, test_end_sidx + embargo_sessions]``
      purely for diagnostic visibility (``embargo_applied=False``).
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if min_train_sessions < 1 or test_sessions < 1:
        raise ValueError("min_train_sessions and test_sessions must be >= 1")
    if embargo_sessions < 0:
        raise ValueError("embargo_sessions must be >= 0")
    if samples is None or samples.empty:
        return []
    for col in (signal_date_col, label_end_col):
        if col not in samples.columns:
            raise ValueError(f"samples DataFrame missing required column: {col!r}")

    ordered_sessions = sorted({pd.Timestamp(d).date() for d in session_dates})
    if not ordered_sessions:
        raise ValueError("session_dates must be non-empty")
    session_to_idx = {d: idx for idx, d in enumerate(ordered_sessions)}

    sig_dates = pd.to_datetime(samples[signal_date_col], errors="coerce").dt.date
    end_dates = pd.to_datetime(samples[label_end_col], errors="coerce").dt.date
    if sig_dates.isna().any():
        raise ValueError(f"{signal_date_col!r} must not contain null dates")

    missing_sig = set(sig_dates) - set(session_to_idx)
    if missing_sig:
        raise ValueError(f"signal dates missing from session_dates: {sorted(missing_sig)[:5]}")

    null_end_mask = end_dates.isna().to_numpy(dtype=bool)
    if null_end_mask.any():
        if status_col in samples.columns:
            status_vals = samples[status_col].fillna("").astype(str).to_numpy()
            immature_mask = null_end_mask & (status_vals == "insufficient_future_window")
        else:
            immature_mask = np.zeros(len(samples), dtype=bool)
        unexpected_null_end = null_end_mask & (~immature_mask)
        if unexpected_null_end.any():
            raise ValueError(
                f"{label_end_col!r} must not contain null dates except rows with "
                f"{status_col!r} == 'insufficient_future_window' "
                f"(found {int(unexpected_null_end.sum())} unexpected null row(s))"
            )
    else:
        immature_mask = np.zeros(len(samples), dtype=bool)

    excluded_immature_count = int(immature_mask.sum())
    eligible_mask = ~immature_mask
    if not eligible_mask.any():
        return []

    eligible_end_dates = end_dates[eligible_mask]
    missing_end = set(eligible_end_dates) - set(session_to_idx)
    if missing_end:
        raise ValueError(f"label end dates missing from session_dates: {sorted(missing_end)[:5]}")

    sig_sidx = np.array([session_to_idx[d] for d in sig_dates], dtype="int64")
    end_sidx = np.full(len(samples), -1, dtype="int64")
    end_sidx[eligible_mask] = np.array([session_to_idx[d] for d in eligible_end_dates], dtype="int64")
    if (end_sidx[eligible_mask] < sig_sidx[eligible_mask]).any():
        raise ValueError(f"{label_end_col!r} cannot precede {signal_date_col!r}")

    # Anchor folds on rows with matured/known window_end_date so immature tail rows do not shrink the last fold.
    min_s = int(sig_sidx[eligible_mask].min())
    max_s = int(sig_sidx[eligible_mask].max())
    total_span = max_s - min_s + 1
    needed = min_train_sessions + test_sessions * n_splits
    if total_span < needed:
        raise ValueError(
            f"Session span ({total_span}) is too short for min_train_sessions={min_train_sessions} "
            f"+ {n_splits} * test_sessions={test_sessions} ({needed} required)"
        )

    # Anchor folds backwards from the end of the eligible session span so the newest fold ends at max_s.
    first_test_start = max_s - test_sessions * n_splits + 1
    all_positions = np.arange(len(samples), dtype="int64")
    folds: list[WalkForwardFold] = []

    for fold_id in range(n_splits):
        test_start = first_test_start + fold_id * test_sessions
        test_end = test_start + test_sessions - 1
        train_start = min_s if expanding else max(min_s, test_start - min_train_sessions)
        raw_train_mask = eligible_mask & (sig_sidx >= train_start) & (sig_sidx < test_start)
        overlap_mask = raw_train_mask & (end_sidx >= test_start)
        embargo_diag_mask = (
            eligible_mask & (sig_sidx > test_end) & (sig_sidx <= test_end + embargo_sessions)
            if embargo_sessions > 0
            else np.zeros(len(samples), dtype=bool)
        )
        train_mask = raw_train_mask & (~overlap_mask)
        test_mask = eligible_mask & (sig_sidx >= test_start) & (sig_sidx <= test_end)

        train_idx = all_positions[train_mask]
        test_idx = all_positions[test_mask]
        if train_idx.size == 0 or test_idx.size == 0:
            continue

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_start_date=ordered_sessions[int(sig_sidx[train_idx].min())],
                train_end_date=ordered_sessions[int(sig_sidx[train_idx].max())],
                test_start_date=ordered_sessions[test_start],
                test_end_date=ordered_sessions[test_end],
                train_indices=train_idx,
                test_indices=test_idx,
                purged_count=int(overlap_mask.sum()),
                post_test_embargo_window_count=int(embargo_diag_mask.sum()),
                embargo_applied=False,
                excluded_immature_count=excluded_immature_count,
            )
        )
    return folds


def _valid_label_mask(frame: pd.DataFrame, label_col: str, status_col: str) -> pd.Series:
    lbl_ok = pd.to_numeric(frame[label_col], errors="coerce").notna()
    if status_col in frame.columns:
        lbl_ok = lbl_ok & frame[status_col].fillna("").astype(str).str.startswith("complete_")
    return lbl_ok


def evaluate_surge_folds(
    samples: pd.DataFrame,
    folds: list[WalkForwardFold],
    *,
    signal_col: str = "signal_triggered",
    label_col: str = "barrier_label",
    status_col: str = "label_status",
    outcome_col: str = "barrier_outcome",
    upper_any_col: str = "upper_hit_any",
    mfe_col: str = "mfe",
    mae_col: str = "mae",
    holding_col: str = "holding_sessions",
) -> pd.DataFrame:
    """Summarize gross (pre-cost) upside-surge metrics across purged walk-forward folds.

    Every outcome rate and median uses the **exact same valid complete-label denominator**
    (``barrier_label`` non-null, and ``label_status`` starting with ``'complete_'`` when
    present). Incomplete/unlabeled triggered signals are tracked separately via
    ``test_incomplete_count``, and immature tail rows excluded prior to fold creation are
    reported via ``excluded_immature_count``. Neither is treated as a negative outcome.
    """
    cols = [
        "fold_id", "train_start_date", "train_end_date", "test_start_date", "test_end_date",
        "train_n", "train_valid_label_count", "test_n", "purged_count",
        "post_test_embargo_window_count", "embargo_applied", "excluded_immature_count",
        "train_baseline_upper_rate",
        "test_signal_count", "test_valid_label_count", "test_incomplete_count",
        "test_valid_label_coverage",
        "test_upper_hit_rate", "test_upper_hit_any_rate",
        "test_lower_hit_rate", "test_ambiguous_rate", "test_timeout_rate",
        "lift_vs_train_baseline", "test_mfe_median", "test_mae_median",
        "test_holding_sessions_median",
    ]
    if samples is None or samples.empty or not folds:
        return pd.DataFrame(columns=cols)

    rows: list[dict] = []
    for fold in folds:
        tr = samples.iloc[fold.train_indices]
        te = samples.iloc[fold.test_indices]

        tr_valid = tr[_valid_label_mask(tr, label_col, status_col)]
        tr_lbl = pd.to_numeric(tr_valid[label_col], errors="coerce")
        base_rate = float(tr_lbl.mean()) if not tr_lbl.empty else np.nan

        if signal_col in te.columns:
            ev_all = te[te[signal_col].fillna(False).astype(bool)]
        else:
            ev_all = te
        sig_n = int(len(ev_all))
        ev_valid = ev_all[_valid_label_mask(ev_all, label_col, status_col)]
        valid_n = int(len(ev_valid))
        incomp_n = sig_n - valid_n
        valid_cov = (valid_n / float(sig_n)) if sig_n > 0 else np.nan

        if valid_n > 0:
            ev_lbl = pd.to_numeric(ev_valid[label_col], errors="coerce")
            upper_rate = float(ev_lbl.mean())
            upper_any_rate = (
                float(ev_valid[upper_any_col].fillna(False).astype(bool).mean())
                if upper_any_col in ev_valid.columns
                else np.nan
            )
            if outcome_col in ev_valid.columns:
                out_s = ev_valid[outcome_col].astype(str)
                lower_rate = float((out_s == "lower_hit").mean())
                ambig_rate = float((out_s == "ambiguous_same_day").mean())
                timeout_rate = float((out_s == "timeout").mean())
            else:
                lower_rate = ambig_rate = timeout_rate = np.nan
            mfe_med = float(pd.to_numeric(ev_valid[mfe_col], errors="coerce").median()) if mfe_col in ev_valid.columns else np.nan
            mae_med = float(pd.to_numeric(ev_valid[mae_col], errors="coerce").median()) if mae_col in ev_valid.columns else np.nan
            hold_med = (
                float(pd.to_numeric(ev_valid[holding_col], errors="coerce").median())
                if holding_col in ev_valid.columns
                else np.nan
            )
            lift = upper_rate / base_rate if (np.isfinite(base_rate) and base_rate > 0 and np.isfinite(upper_rate)) else np.nan
        else:
            upper_rate = upper_any_rate = lower_rate = ambig_rate = timeout_rate = np.nan
            mfe_med = mae_med = hold_med = lift = np.nan

        rows.append({
            "fold_id": fold.fold_id,
            "train_start_date": fold.train_start_date,
            "train_end_date": fold.train_end_date,
            "test_start_date": fold.test_start_date,
            "test_end_date": fold.test_end_date,
            "train_n": int(len(tr)),
            "train_valid_label_count": int(len(tr_valid)),
            "test_n": int(len(te)),
            "purged_count": fold.purged_count,
            "post_test_embargo_window_count": fold.post_test_embargo_window_count,
            "embargo_applied": fold.embargo_applied,
            "excluded_immature_count": fold.excluded_immature_count,
            "train_baseline_upper_rate": base_rate,
            "test_signal_count": sig_n,
            "test_valid_label_count": valid_n,
            "test_incomplete_count": incomp_n,
            "test_valid_label_coverage": valid_cov,
            "test_upper_hit_rate": upper_rate,
            "test_upper_hit_any_rate": upper_any_rate,
            "test_lower_hit_rate": lower_rate,
            "test_ambiguous_rate": ambig_rate,
            "test_timeout_rate": timeout_rate,
            "lift_vs_train_baseline": lift,
            "test_mfe_median": mfe_med,
            "test_mae_median": mae_med,
            "test_holding_sessions_median": hold_med,
        })
    return pd.DataFrame(rows, columns=cols)
