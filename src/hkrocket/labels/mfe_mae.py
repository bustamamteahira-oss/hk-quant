from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

LABEL_COLUMNS = [
    "stock_code", "signal_date", "horizon", "entry_date", "entry_price", "mfe", "mae",
    "days_to_20pct", "days_to_30pct", "days_to_50pct", "label_status", "price_basis",
]


def _numeric_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def _days_to_targets(window_highs: np.ndarray, entry_prices: np.ndarray, target: float) -> np.ndarray:
    hits = window_highs >= (entry_prices[:, None] * (1.0 + target))
    found = hits.any(axis=1)
    result = np.argmax(hits, axis=1).astype("float64") + 1
    result[~found] = np.nan
    return result


def compute_labels_for_security(
    bars: pd.DataFrame,
    horizons: tuple[int, ...] = (10, 20, 30),
    max_entry_gap_days: int = 7,
) -> pd.DataFrame:
    """Vectorized MFE/MAE labels with next-observation and suspension-gap guards.

    An observed row is treated as the next session only when it is no more than
    max_entry_gap_days after the signal row. Any larger gap inside the forward
    window also invalidates the label. This calendar-gap heuristic is not a
    substitute for an official HKEX trading calendar.
    """
    if bars.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    df = bars.sort_values("trade_date").reset_index(drop=True)
    n_rows = len(df)
    codes = df["stock_code"].astype(str).to_numpy()
    dates = pd.to_datetime(df["trade_date"], errors="coerce")
    date_values = dates.dt.date.to_numpy()
    opens = _numeric_array(df["open"])
    highs = _numeric_array(df["high"])
    lows = _numeric_array(df["low"])
    volumes = _numeric_array(df["volume"])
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
            "price_basis": "raw_unadjusted",
        })

        complete_count = max(0, n_rows - horizon)
        if complete_count == 0:
            for column in ("days_to_20pct", "days_to_30pct", "days_to_50pct"):
                records[column] = pd.array(records[column], dtype="Int64")
            outputs.append(records[LABEL_COLUMNS])
            continue

        entry_dates = date_values[1:complete_count + 1]
        signal_dates = date_values[:complete_count]
        entry_prices = opens[1:complete_count + 1]
        entry_volumes = volumes[1:complete_count + 1]
        window_highs = sliding_window_view(highs[1:], horizon)
        window_lows = sliding_window_view(lows[1:], horizon)
        records.loc[:complete_count - 1, "entry_date"] = entry_dates
        records.loc[:complete_count - 1, "entry_price"] = entry_prices

        gap_days = np.array([
            (entry_date - signal_date).days
            if not pd.isna(entry_date) and not pd.isna(signal_date) else np.inf
            for signal_date, entry_date in zip(signal_dates, entry_dates)
        ], dtype="float64")
        entry_gap_mask = gap_days > max_entry_gap_days
        records.loc[np.flatnonzero(entry_gap_mask), "label_status"] = "suspended_or_gap_entry"

        entry_valid = (
            np.isfinite(entry_prices) & (entry_prices > 0)
            & np.isfinite(entry_volumes) & (entry_volumes > 0)
        )
        invalid_entry = ~entry_valid & ~entry_gap_mask
        records.loc[np.flatnonzero(invalid_entry), "label_status"] = "entry_not_tradable_or_invalid"

        future_valid = (
            np.isfinite(window_highs).all(axis=1)
            & np.isfinite(window_lows).all(axis=1)
            & (window_highs > 0).all(axis=1)
            & (window_lows > 0).all(axis=1)
            & (window_highs >= window_lows).all(axis=1)
        )
        if horizon > 1:
            gap_windows = sliding_window_view(date_gaps[1:], horizon - 1)
            future_gap = (~np.isfinite(gap_windows)).any(axis=1) | (gap_windows > max_entry_gap_days).any(axis=1)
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
            records.loc[positions, "label_status"] = "complete_raw_unadjusted"

        for column in ("days_to_20pct", "days_to_30pct", "days_to_50pct"):
            records[column] = pd.array(records[column], dtype="Int64")
        outputs.append(records[LABEL_COLUMNS])

    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=LABEL_COLUMNS)


def build_labels(bars: pd.DataFrame, horizons: tuple[int, ...] = (10, 20, 30)) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    frames = [compute_labels_for_security(group, horizons) for _, group in bars.groupby("stock_code", sort=False)]
    return pd.concat(frames, ignore_index=True)
