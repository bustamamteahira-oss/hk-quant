from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..calendar import HKEXCalendar

LABEL_COLUMNS = [
    "stock_code", "signal_date", "horizon", "entry_date", "entry_price", "mfe", "mae",
    "days_to_20pct", "days_to_30pct", "days_to_50pct", "label_status", "price_basis",
    "window_end_date", "window_obs_count", "window_span_sessions", "window_mode",
    "window_coverage_ratio", "window_coverage_status",
]


def _numeric_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def _days_to_targets(window_highs: np.ndarray, entry_prices: np.ndarray, target: float) -> np.ndarray:
    hits = window_highs >= (entry_prices[:, None] * (1.0 + target))
    found = hits.any(axis=1)
    result = np.argmax(hits, axis=1).astype("float64") + 1
    result[~found] = np.nan
    return result


def price_basis_label(adjustment_type: str | None) -> tuple[str, str]:
    """Return ``(price_basis, complete_label_status)`` for an adjustment mode."""
    norm = (adjustment_type or "").strip().lower()
    if norm in ("", "raw"):
        return "raw_unadjusted", "complete_raw_unadjusted"
    return norm, f"complete_{norm}"


def _compute_labels_xhkg_sessions(
    *,
    codes: np.ndarray,
    date_values: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    volumes: np.ndarray,
    horizons: tuple[int, ...],
    price_basis: str,
    complete_status: str,
    calendar: HKEXCalendar,
    max_entry_session_gap: int | None,
    min_window_coverage: float,
) -> pd.DataFrame:
    n_rows = len(codes)
    valid_dates = [d for d in date_values if d is not None and not pd.isna(d)]
    if not valid_dates:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    if len(set(valid_dates)) != len(valid_dates):
        seen: set[object] = set()
        dups = sorted({d for d in valid_dates if d in seen or seen.add(d)})[:5]
        raise ValueError(f"Duplicate trade dates passed to label builder: {dups}")

    min_d, max_d = min(valid_dates), max(valid_dates)
    cal_frame = calendar.build_calendar_frame(min_d, max_d)
    date_to_sidx = dict(zip(cal_frame["trade_date"], cal_frame["session_index"]))
    sidx_to_date = dict(zip(cal_frame["session_index"], cal_frame["trade_date"]))

    # Reject non-XHKG session dates instead of folding them onto a prior session index.
    non_session_dates = [d for d in valid_dates if d not in date_to_sidx]
    if non_session_dates:
        preview = sorted(set(non_session_dates))[:5]
        raise ValueError(f"Non-XHKG session dates passed to label builder: {preview}")

    sidx_arr = np.full(n_rows, -10**9, dtype="int64")
    date_valid_mask = np.zeros(n_rows, dtype=bool)
    for i, d in enumerate(date_values):
        if d is None or pd.isna(d):
            continue
        date_valid_mask[i] = True
        sidx_arr[i] = int(date_to_sidx[d])

    valid_idx = np.flatnonzero(date_valid_mask)
    if valid_idx.size != n_rows:
        codes = codes[valid_idx]
        date_values = date_values[valid_idx]
        opens = opens[valid_idx]
        highs = highs[valid_idx]
        lows = lows[valid_idx]
        volumes = volumes[valid_idx]
        sidx_arr = sidx_arr[valid_idx]
        date_valid_mask = date_valid_mask[valid_idx]
        n_rows = len(codes)

    if n_rows == 0:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    max_sidx = int(sidx_arr.max())
    outputs: list[pd.DataFrame] = []

    for horizon in sorted({int(value) for value in horizons}):
        if horizon <= 0:
            raise ValueError("horizons must be positive integers")
        entry_dates: list[object] = [None] * n_rows
        entry_prices = np.full(n_rows, np.nan, dtype="float64")
        mfe_arr = np.full(n_rows, np.nan, dtype="float64")
        mae_arr = np.full(n_rows, np.nan, dtype="float64")
        d20 = np.full(n_rows, np.nan, dtype="float64")
        d30 = np.full(n_rows, np.nan, dtype="float64")
        d50 = np.full(n_rows, np.nan, dtype="float64")
        statuses = ["insufficient_future_window"] * n_rows
        win_end_dates: list[object] = [None] * n_rows
        win_obs_counts = np.full(n_rows, np.nan, dtype="float64")
        win_span_sessions = np.full(n_rows, np.nan, dtype="float64")
        win_coverage_ratio = np.full(n_rows, np.nan, dtype="float64")
        win_coverage_status = ["not_elapsed"] * n_rows

        for i in range(n_rows - 1):
            if not date_valid_mask[i] or not date_valid_mask[i + 1]:
                continue
            entry_pos = i + 1
            e_date = date_values[entry_pos]
            e_price = opens[entry_pos]
            e_vol = volumes[entry_pos]
            e_sidx = int(sidx_arr[entry_pos])
            s_sidx = int(sidx_arr[i])
            target_end_sidx = e_sidx + horizon - 1

            # Require the dataset span to have elapsed through the full fixed XHKG horizon.
            if max_sidx < target_end_sidx:
                continue

            entry_dates[i] = e_date
            entry_prices[i] = e_price
            win_end_dates[i] = sidx_to_date.get(target_end_sidx)
            win_span_sessions[i] = float(horizon)
            win_coverage_status[i] = "not_evaluated"

            if max_entry_session_gap is not None and (e_sidx - s_sidx) > max_entry_session_gap:
                statuses[i] = "suspended_or_gap_entry"
                continue

            if not (np.isfinite(e_price) and e_price > 0 and np.isfinite(e_vol) and e_vol > 0):
                statuses[i] = "entry_not_tradable_or_invalid"
                continue

            # Slice strictly by XHKG session index [e_sidx, e_sidx + horizon - 1].
            start_p = int(np.searchsorted(sidx_arr, e_sidx, side="left"))
            end_p = int(np.searchsorted(sidx_arr, target_end_sidx, side="right"))
            start_p = max(start_p, entry_pos)
            obs_count = max(0, end_p - start_p)
            coverage_ratio = obs_count / float(horizon)
            win_obs_counts[i] = float(obs_count)
            win_coverage_ratio[i] = coverage_ratio

            if obs_count == 0:
                win_coverage_status[i] = "empty"
                statuses[i] = "suspended_or_gap_window"
                continue
            if obs_count == horizon:
                win_coverage_status[i] = "full"
            elif coverage_ratio >= min_window_coverage:
                win_coverage_status[i] = "partial"
            else:
                win_coverage_status[i] = "sparse"

            win_sidx = sidx_arr[start_p:end_p]
            win_highs = highs[start_p:end_p]
            win_lows = lows[start_p:end_p]
            win_vols = volumes[start_p:end_p]

            if max_entry_session_gap is not None:
                internal_gap = (
                    (len(win_sidx) > 1 and bool((np.diff(win_sidx) > max_entry_session_gap).any()))
                    or ((int(win_sidx[0]) - e_sidx) > max_entry_session_gap)
                    or ((target_end_sidx - int(win_sidx[-1])) > max_entry_session_gap)
                )
                if internal_gap:
                    statuses[i] = "suspended_or_gap_window"
                    continue

            prices_valid = (
                np.isfinite(win_highs).all()
                and np.isfinite(win_lows).all()
                and np.isfinite(win_vols).all()
                and (win_highs > 0).all()
                and (win_lows > 0).all()
                and (win_vols > 0).all()
                and (win_highs >= win_lows).all()
            )
            if not prices_valid:
                statuses[i] = "invalid_future_prices"
                continue

            if coverage_ratio < min_window_coverage:
                statuses[i] = "incomplete_window_coverage"
                continue

            mfe_arr[i] = float(win_highs.max() / e_price - 1.0)
            mae_arr[i] = float(win_lows.min() / e_price - 1.0)
            for target, arr in ((0.20, d20), (0.30, d30), (0.50, d50)):
                hits = np.flatnonzero(win_highs >= e_price * (1.0 + target))
                if hits.size > 0:
                    arr[i] = float(int(win_sidx[hits[0]]) - e_sidx + 1)
            statuses[i] = complete_status

        records = pd.DataFrame({
            "stock_code": codes,
            "signal_date": date_values,
            "horizon": horizon,
            "entry_date": entry_dates,
            "entry_price": entry_prices,
            "mfe": mfe_arr,
            "mae": mae_arr,
            "days_to_20pct": pd.array(d20, dtype="Int64"),
            "days_to_30pct": pd.array(d30, dtype="Int64"),
            "days_to_50pct": pd.array(d50, dtype="Int64"),
            "label_status": statuses,
            "price_basis": price_basis,
            "window_end_date": win_end_dates,
            "window_obs_count": pd.array(win_obs_counts, dtype="Int64"),
            "window_span_sessions": pd.array(win_span_sessions, dtype="Int64"),
            "window_mode": "xhkg_sessions",
            "window_coverage_ratio": win_coverage_ratio,
            "window_coverage_status": win_coverage_status,
        })
        outputs.append(records[LABEL_COLUMNS])

    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=LABEL_COLUMNS)


def compute_labels_for_security(
    bars: pd.DataFrame,
    horizons: tuple[int, ...] = (10, 20, 30),
    max_entry_gap_days: int = 7,
    adjustment_type: str = "raw",
    calendar: HKEXCalendar | None = None,
    max_entry_session_gap: int | None = None,
    min_window_coverage: float = 1.0,
) -> pd.DataFrame:
    """Compute MFE/MAE labels with strict XHKG session windows or observation fallback.

    When ``calendar`` is provided, each forward window spans strictly ``horizon``
    ``XHKG`` trading sessions ``[entry_session, entry_session + horizon - 1]``
    (``window_mode='xhkg_sessions'``). Non-session or duplicate dates raise
    ``ValueError`` instead of being folded onto an earlier session. Windows whose
    observed-bar ratio ``window_obs_count / horizon`` falls below
    ``min_window_coverage`` (default ``1.0``) are marked
    ``incomplete_window_coverage`` (with ``mfe``/``mae`` left ``NaN``) rather than
    ``complete_*``. When ``calendar`` is ``None``, the legacy vectorized
    next-observation window (``window_mode='observations'``) is used with
    ``max_entry_gap_days`` calendar-day gap checks.
    """
    if not (0.0 < float(min_window_coverage) <= 1.0):
        raise ValueError("min_window_coverage must be in (0.0, 1.0]")
    if bars.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    price_basis, complete_status = price_basis_label(adjustment_type)
    df = bars.copy()
    df["_parsed_td"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.date
    df = df.dropna(subset=["_parsed_td"]).sort_values("_parsed_td").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    n_rows = len(df)
    codes = df["stock_code"].astype(str).to_numpy()
    date_values = df["_parsed_td"].to_numpy()
    opens = _numeric_array(df["open"])
    highs = _numeric_array(df["high"])
    lows = _numeric_array(df["low"])
    volumes = _numeric_array(df["volume"])

    if calendar is not None:
        return _compute_labels_xhkg_sessions(
            codes=codes,
            date_values=date_values,
            opens=opens,
            highs=highs,
            lows=lows,
            volumes=volumes,
            horizons=horizons,
            price_basis=price_basis,
            complete_status=complete_status,
            calendar=calendar,
            max_entry_session_gap=max_entry_session_gap,
            min_window_coverage=float(min_window_coverage),
        )

    gap_threshold = int(max_entry_gap_days)
    ordinals = np.array([
        value.toordinal() if value is not None and not pd.isna(value) else np.nan
        for value in date_values
    ], dtype="float64")
    date_gaps = np.diff(ordinals)

    outputs: list[pd.DataFrame] = []
    for horizon in sorted(set(int(value) for value in horizons)):
        if horizon <= 0:
            raise ValueError("horizons must be positive integers")
        records = pd.DataFrame({
            "stock_code": codes,
            "signal_date": date_values,
            "horizon": horizon,
            "entry_date": [None] * n_rows,
            "entry_price": np.nan,
            "mfe": np.nan,
            "mae": np.nan,
            "days_to_20pct": np.nan,
            "days_to_30pct": np.nan,
            "days_to_50pct": np.nan,
            "label_status": "insufficient_future_window",
            "price_basis": price_basis,
            "window_end_date": [None] * n_rows,
            "window_obs_count": np.nan,
            "window_span_sessions": np.nan,
            "window_mode": "observations",
            "window_coverage_ratio": np.nan,
            "window_coverage_status": "not_elapsed",
        })

        complete_count = max(0, n_rows - horizon)
        if complete_count == 0:
            for column in ("days_to_20pct", "days_to_30pct", "days_to_50pct", "window_obs_count", "window_span_sessions"):
                records[column] = pd.array(records[column], dtype="Int64")
            outputs.append(records[LABEL_COLUMNS])
            continue

        entry_dates = date_values[1:complete_count + 1]
        signal_dates = date_values[:complete_count]
        end_dates = date_values[horizon:complete_count + horizon]
        entry_prices = opens[1:complete_count + 1]
        entry_volumes = volumes[1:complete_count + 1]
        window_highs = sliding_window_view(highs[1:], horizon)
        window_lows = sliding_window_view(lows[1:], horizon)
        records.loc[:complete_count - 1, "entry_date"] = entry_dates
        records.loc[:complete_count - 1, "entry_price"] = entry_prices
        records.loc[:complete_count - 1, "window_end_date"] = end_dates
        records.loc[:complete_count - 1, "window_obs_count"] = float(horizon)
        records.loc[:complete_count - 1, "window_coverage_ratio"] = 1.0
        records.loc[:complete_count - 1, "window_coverage_status"] = "full"

        gap_values = np.array([
            (entry_date - signal_date).days
            if not pd.isna(entry_date) and not pd.isna(signal_date) else np.inf
            for signal_date, entry_date in zip(signal_dates, entry_dates)
        ], dtype="float64")
        entry_gap_mask = gap_values > gap_threshold
        records.loc[np.flatnonzero(entry_gap_mask), "label_status"] = "suspended_or_gap_entry"
        records.loc[np.flatnonzero(entry_gap_mask), "window_coverage_status"] = "not_evaluated"

        entry_valid = (
            np.isfinite(entry_prices) & (entry_prices > 0)
            & np.isfinite(entry_volumes) & (entry_volumes > 0)
        )
        invalid_entry = ~entry_valid & ~entry_gap_mask
        records.loc[np.flatnonzero(invalid_entry), "label_status"] = "entry_not_tradable_or_invalid"
        records.loc[np.flatnonzero(invalid_entry), "window_coverage_status"] = "not_evaluated"

        future_valid = (
            np.isfinite(window_highs).all(axis=1)
            & np.isfinite(window_lows).all(axis=1)
            & (window_highs > 0).all(axis=1)
            & (window_lows > 0).all(axis=1)
            & (window_highs >= window_lows).all(axis=1)
        )
        if horizon > 1:
            gap_windows = sliding_window_view(date_gaps[1:], horizon - 1)
            future_gap = (~np.isfinite(gap_windows)).any(axis=1) | (gap_windows > gap_threshold).any(axis=1)
        else:
            future_gap = np.zeros(complete_count, dtype=bool)

        future_gap_mask = entry_valid & ~entry_gap_mask & future_gap
        records.loc[np.flatnonzero(future_gap_mask), "label_status"] = "suspended_or_gap_window"
        invalid_future = entry_valid & ~entry_gap_mask & ~future_gap & ~future_valid
        records.loc[np.flatnonzero(invalid_future), "label_status"] = "invalid_future_prices"
        eligible = entry_valid & ~entry_gap_mask & ~future_gap & future_valid

        if eligible.any():
            positions = np.flatnonzero(eligible)
            selected_highs = window_highs[eligible]
            selected_lows = window_lows[eligible]
            selected_entries = entry_prices[eligible]
            records.loc[positions, "mfe"] = selected_highs.max(axis=1) / selected_entries - 1.0
            records.loc[positions, "mae"] = selected_lows.min(axis=1) / selected_entries - 1.0
            records.loc[positions, "days_to_20pct"] = _days_to_targets(selected_highs, selected_entries, 0.20)
            records.loc[positions, "days_to_30pct"] = _days_to_targets(selected_highs, selected_entries, 0.30)
            records.loc[positions, "days_to_50pct"] = _days_to_targets(selected_highs, selected_entries, 0.50)
            records.loc[positions, "label_status"] = complete_status

        for column in ("days_to_20pct", "days_to_30pct", "days_to_50pct", "window_obs_count", "window_span_sessions"):
            records[column] = pd.array(records[column], dtype="Int64")
        outputs.append(records[LABEL_COLUMNS])

    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=LABEL_COLUMNS)


def build_labels(
    bars: pd.DataFrame,
    horizons: tuple[int, ...] = (10, 20, 30),
    *,
    adjustment_type: str = "raw",
    calendar: HKEXCalendar | None = None,
    max_entry_session_gap: int | None = None,
    min_window_coverage: float = 1.0,
) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    frames = [
        compute_labels_for_security(
            group,
            horizons,
            adjustment_type=adjustment_type,
            calendar=calendar,
            max_entry_session_gap=max_entry_session_gap,
            min_window_coverage=min_window_coverage,
        )
        for _, group in bars.groupby("stock_code", sort=False)
    ]
    return pd.concat(frames, ignore_index=True)
