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
    close = pd.to_numeric(df["close"], errors="coerce")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    volume = pd.to_numeric(df["volume"], errors="coerce")
    amount = pd.to_numeric(df["amount"], errors="coerce")
    previous_close = close.shift(1)
    ret1 = close.pct_change(fill_method=None)

    result = pd.DataFrame(index=df.index)
    result["stock_code"] = df["stock_code"].astype(str)
    result["trade_date"] = df["trade_date"]
    for window in (1, 3, 5, 10, 20):
        result[f"return_{window}d"] = close.pct_change(window, fill_method=None)

    nan_series = pd.Series(np.nan, index=df.index, dtype="float64")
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
    result["zero_volume_ratio_20"] = result["zero_volume_days_20"] / np.minimum(np.arange(1, len(df) + 1), 20)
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
    result["feature_version"] = "pv_v2"
    return result[FEATURE_COLUMNS]


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    frames = [compute_features_for_security(group) for _, group in bars.groupby("stock_code", sort=False)]
    return pd.concat(frames, ignore_index=True)
