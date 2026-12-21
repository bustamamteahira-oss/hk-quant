from __future__ import annotations

import pandas as pd

LABEL_COLUMNS = [
    "stock_code", "signal_date", "horizon", "entry_date", "entry_price", "mfe", "mae",
    "days_to_20pct", "days_to_30pct", "days_to_50pct", "label_status", "price_basis",
]


def _days_to_target(highs, entry_price: float, target: float) -> int | None:
    threshold = entry_price * (1.0 + target)
    for offset, high in enumerate(highs, start=1):
        if high >= threshold:
            return offset
    return None


def compute_labels_for_security(bars: pd.DataFrame, horizons: tuple[int, ...] = (10, 20, 30)) -> pd.DataFrame:
    """Use next session open as entry; each horizon includes the entry session."""
    if bars.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    df = bars.sort_values("trade_date").reset_index(drop=True)
    records: list[dict] = []
    for i in range(len(df)):
        for horizon in horizons:
            entry_idx = i + 1
            record = {
                "stock_code": str(df.loc[i, "stock_code"]),
                "signal_date": df.loc[i, "trade_date"],
                "horizon": int(horizon),
                "entry_date": None, "entry_price": None, "mfe": None, "mae": None,
                "days_to_20pct": None, "days_to_30pct": None, "days_to_50pct": None,
                "label_status": "insufficient_future_window", "price_basis": "raw_unadjusted",
            }
            end_idx = entry_idx + horizon
            if end_idx > len(df):
                records.append(record)
                continue
            entry = df.iloc[entry_idx]
            entry_price = float(entry["open"]) if pd.notna(entry["open"]) else 0.0
            window = df.iloc[entry_idx:end_idx]
            if entry_price <= 0 or int(entry["volume"]) <= 0:
                record["label_status"] = "entry_not_tradable_or_invalid"
                records.append(record)
                continue
            highs = pd.to_numeric(window["high"], errors="coerce")
            lows = pd.to_numeric(window["low"], errors="coerce")
            if highs.isna().any() or lows.isna().any():
                record["label_status"] = "invalid_future_prices"
                records.append(record)
                continue
            record.update({
                "entry_date": entry["trade_date"],
                "entry_price": entry_price,
                "mfe": float(highs.max() / entry_price - 1.0),
                "mae": float(lows.min() / entry_price - 1.0),
                "days_to_20pct": _days_to_target(highs.tolist(), entry_price, 0.20),
                "days_to_30pct": _days_to_target(highs.tolist(), entry_price, 0.30),
                "days_to_50pct": _days_to_target(highs.tolist(), entry_price, 0.50),
                "label_status": "complete_raw_unadjusted",
            })
            records.append(record)
    return pd.DataFrame(records, columns=LABEL_COLUMNS)


def build_labels(bars: pd.DataFrame, horizons: tuple[int, ...] = (10, 20, 30)) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    frames = [compute_labels_for_security(group, horizons) for _, group in bars.groupby("stock_code", sort=False)]
    return pd.concat(frames, ignore_index=True)
