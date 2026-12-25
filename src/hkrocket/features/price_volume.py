from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "stock_code", "trade_date", "return_1d", "return_3d", "return_5d", "return_10d", "return_20d",
    "amount_ma_20_prev", "amount_ma_60_prev", "amount_ratio_1d", "amount_ratio_3d", "amount_zscore_20",
    "volume_ma_20_prev", "volume_ratio_1d", "volume_ratio_3d", "volume_zscore_20",
    "active_days_20", "zero_volume_days_20", "zero_volume_ratio_20", "distance_to_20d_high",
    "distance_to_60d_high", "volatility_20", "volatility_60", "range_1d", "close_location",
    "consecutive_up_days", "median_amount_20", "median_amount_60", "feature_version",
]


def _consecutive_up_days(close: pd.Series) -> pd.Series:
    up = close.diff().gt(0)
    groups = (~up).cumsum()
    return up.astype("int64").groupby(groups).cumsum().astype(float)


def compute_features_for_security(
    bars: pd.DataFrame, rolling_windows: tuple[int, ...] = (20, 60)
) -> pd.DataFrame:
    """Compute close-of-day features; historical comparison windows exclude signal day."""
    if bars.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    supported = set(rolling_windows)
    unsupported = supported - {20, 60}
    if unsupported:
        raise ValueError(f"Unsupported rolling windows: {sorted(unsupported)}")

    df = bars.sort_values("trade_date").copy().reset_index(drop=True)
    df["_orig_date"] = pd.to_datetime(df["trade_date"]).dt.date
    code_val = str(df["stock_code"].iloc[0])
    orig_dates = df["_orig_date"].tolist()
    orig_date_set = set(orig_dates)

    if "session_index" in df.columns and df["session_index"].notna().all():
        df["_sidx"] = pd.to_numeric(df["session_index"], errors="raise").astype("int64")
        df = df.drop_duplicates(subset=["_sidx"], keep="last").sort_values("_sidx").reset_index(drop=True)
        full_sidx = np.arange(int(df["_sidx"].min()), int(df["_sidx"].max()) + 1, dtype="int64")
        work = df.set_index("_sidx").reindex(full_sidx).reset_index()
        orig_mask = work["_orig_date"].notna().to_numpy(dtype=bool)
        work["stock_code"] = code_val
        work["trade_date"] = work["_orig_date"]
    else:
        df = df.drop_duplicates(subset=["_orig_date"], keep="last").sort_values("_orig_date").reset_index(drop=True)
        min_d, max_d = min(orig_dates), max(orig_dates)
        from ..calendar import HKEXCalendar

        cal_sessions = HKEXCalendar().sessions_in_range(min_d, max_d, allow_approx=False)
        if not cal_sessions:
            raise RuntimeError(f"HKEXCalendar returned no sessions for [{min_d}, {max_d}]")
        grid_dates = sorted(set(cal_sessions) | orig_date_set)
        work = df.set_index("_orig_date").reindex(grid_dates)
        work.index.name = "_grid_date"
        work = work.reset_index()
        orig_mask = work["_grid_date"].isin(orig_date_set).to_numpy(dtype=bool)
        work["stock_code"] = code_val
        # Preserve original trade_date representation where present.
        orig_td_map = dict(zip(df["_orig_date"], df["trade_date"]))
        work["trade_date"] = work["_grid_date"].map(lambda d: orig_td_map.get(d, d))

    close = pd.to_numeric(work["close"], errors="coerce")
    high = pd.to_numeric(work["high"], errors="coerce")
    low = pd.to_numeric(work["low"], errors="coerce")
    volume = pd.to_numeric(work["volume"], errors="coerce")
    amount = pd.to_numeric(work["amount"], errors="coerce")
    previous_close = close.shift(1)
    ret1 = close.pct_change(fill_method=None)

    result = pd.DataFrame(index=work.index)
    result["stock_code"] = work["stock_code"].astype(str)
    result["trade_date"] = work["trade_date"]
    for window in (1, 3, 5, 10, 20):
        # Use strict session-index lag (no silent forward fill across suspended sessions).
        prev_c = close.shift(window)
        result[f"return_{window}d"] = (close / prev_c.replace(0, np.nan)) - 1.0

    nan_series = pd.Series(np.nan, index=work.index, dtype="float64")
    amount_ma_20_prev = amount.shift(1).rolling(20, min_periods=5).mean() if 20 in supported else nan_series
    amount_ma_60_prev = amount.shift(1).rolling(60, min_periods=15).mean() if 60 in supported else nan_series
    result["amount_ma_20_prev"] = amount_ma_20_prev
    result["amount_ma_60_prev"] = amount_ma_60_prev
    result["amount_ratio_1d"] = amount / amount_ma_20_prev.replace(0, np.nan)
    # Compare the current three-session block with the 20 sessions immediately before it.
    amount_baseline_3d = amount.shift(3).rolling(20, min_periods=5).mean() if 20 in supported else nan_series
    result["amount_ratio_3d"] = amount.rolling(3, min_periods=3).sum() / (3 * amount_baseline_3d).replace(0, np.nan)
    amount_std = amount.shift(1).rolling(20, min_periods=5).std(ddof=0) if 20 in supported else nan_series
    amount_mean = amount.shift(1).rolling(20, min_periods=5).mean() if 20 in supported else nan_series
    result["amount_zscore_20"] = (amount - amount_mean) / amount_std.replace(0, np.nan)

    volume_ma_20_prev = volume.shift(1).rolling(20, min_periods=5).mean() if 20 in supported else nan_series
    result["volume_ma_20_prev"] = volume_ma_20_prev
    result["volume_ratio_1d"] = volume / volume_ma_20_prev.replace(0, np.nan)
    volume_baseline_3d = volume.shift(3).rolling(20, min_periods=5).mean() if 20 in supported else nan_series
    result["volume_ratio_3d"] = volume.rolling(3, min_periods=3).sum() / (3 * volume_baseline_3d).replace(0, np.nan)
    volume_std = volume.shift(1).rolling(20, min_periods=5).std(ddof=0) if 20 in supported else nan_series
    volume_mean = volume.shift(1).rolling(20, min_periods=5).mean() if 20 in supported else nan_series
    result["volume_zscore_20"] = (volume - volume_mean) / volume_std.replace(0, np.nan)

    result["active_days_20"] = volume.gt(0).rolling(20, min_periods=1).sum()
    result["zero_volume_days_20"] = volume.eq(0).rolling(20, min_periods=1).sum()
    result["zero_volume_ratio_20"] = result["zero_volume_days_20"] / np.minimum(np.arange(1, len(work) + 1), 20)
    result["distance_to_20d_high"] = (
        close / high.shift(1).rolling(20, min_periods=5).max().replace(0, np.nan) - 1
        if 20 in supported else nan_series
    )
    result["distance_to_60d_high"] = (
        close / high.shift(1).rolling(60, min_periods=15).max().replace(0, np.nan) - 1
        if 60 in supported else nan_series
    )
    result["volatility_20"] = ret1.rolling(20, min_periods=5).std(ddof=0) if 20 in supported else nan_series
    result["volatility_60"] = ret1.rolling(60, min_periods=15).std(ddof=0) if 60 in supported else nan_series
    result["range_1d"] = (high - low) / previous_close.replace(0, np.nan)
    result["close_location"] = (close - low) / (high - low).replace(0, np.nan)
    result["consecutive_up_days"] = _consecutive_up_days(close)
    result["median_amount_20"] = (
        amount.shift(1).rolling(20, min_periods=5).median() if 20 in supported else nan_series
    )
    result["median_amount_60"] = (
        amount.shift(1).rolling(60, min_periods=15).median() if 60 in supported else nan_series
    )
    result["feature_version"] = "pv_v3_xhkg"
    return result.loc[orig_mask, FEATURE_COLUMNS].reset_index(drop=True)


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    frames = [compute_features_for_security(group) for _, group in bars.groupby("stock_code", sort=False)]
    return pd.concat(frames, ignore_index=True)
