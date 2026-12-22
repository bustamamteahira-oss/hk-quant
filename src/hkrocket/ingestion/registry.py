from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..storage.duckdb_store import DuckDBStore

_ALIASES = {
    "listing_id": ("id", "listing_id", "stock_listing_id"),
    "issue_id": ("issueid", "issue_id"),
    "stock_code": ("stockcode", "stock_code", "code"),
    "stock_exchange_id": ("stockexid", "stock_exchange_id", "exchange_id"),
    "first_trade_date": ("firsttradedate", "first_trade_date", "first_date"),
    "final_trade_date": ("finaltradedate", "final_trade_date", "last_trade_date"),
    "delist_date": ("delistdate", "delist_date"),
    "delist_reason_id": ("reasonid", "reason_id", "delist_reason_id"),
    "second_counter": ("2ndctr", "secondctr", "second_counter", "is_second_counter"),
    "sedol": ("sedol",),
    "isin": ("isin",),
    "stock_id": ("stockid", "stock_id"),
    "issuer_id": ("issuer", "issuer_id", "personid"),
    "issuer_name": ("issuername", "issuer_name", "name1", "company_name"),
    "security_type_id": ("typeid", "type_id", "security_type_id"),
    "security_type": ("typeshort", "type_short", "security_type", "type_name"),
}

_REQUIRED = {"listing_id", "issue_id", "stock_exchange_id"}


def _key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def normalize_webbsite_registry(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize a joined Webb-site stockListings / issue / organisations CSV.

    Import identity is the original stockListings.id plus issueID. Stock code is
    deliberately not unique: HKEX recycles codes and one issue may have multiple
    listing records (for example, a board transfer or second counter).
    """
    if frame is None or frame.empty:
        raise ValueError("Webb-site registry CSV is empty")

    columns = {_key(column): column for column in frame.columns}
    mapping = {}
    for target, aliases in _ALIASES.items():
        for alias in aliases:
            if _key(alias) in columns:
                mapping[target] = columns[_key(alias)]
                break

    missing = _REQUIRED - set(mapping)
    if missing:
        raise ValueError(
            "Webb-site registry CSV is missing required columns "
            f"{sorted(missing)}; available columns={list(frame.columns)}"
        )

    result = pd.DataFrame()
    for target, column in mapping.items():
        result[target] = frame[column]

    for target in ("listing_id", "issue_id", "stock_exchange_id", "delist_reason_id",
                   "stock_id", "issuer_id", "security_type_id"):
        if target in result.columns:
            values = pd.to_numeric(result[target], errors="coerce")
            if target in _REQUIRED:
                if values.isna().any():
                    raise ValueError(f"Webb-site registry contains missing/invalid {target}")
            result[target] = values.astype("Int64")

    for target in ("first_trade_date", "final_trade_date", "delist_date"):
        if target in result.columns:
            parsed = pd.to_datetime(result[target], errors="coerce")
            result[target] = parsed.dt.date

    if "second_counter" in result.columns:
        truthy = {"1", "true", "t", "yes", "y"}
        result["second_counter"] = result["second_counter"].map(
            lambda value: str(value).strip().lower() in truthy
        )
    else:
        result["second_counter"] = False

    for target in ("stock_code", "sedol", "isin", "issuer_name", "security_type"):
        if target not in result.columns:
            result[target] = None
        result[target] = result[target].map(
            lambda value: None if pd.isna(value) or str(value).strip() == "" else str(value).strip()
        )

    result = result.drop_duplicates(["listing_id"], keep="last").reset_index(drop=True)
    # Sanity checks: IDs must be integer-valued and there should be at least one
    # actual listing row. We don't reject recycled stock codes.
    if result.empty:
        raise ValueError("Webb-site registry CSV contains no valid listing rows")
    if result["listing_id"].duplicated().any():
        raise ValueError("Webb-site registry contains duplicate listing IDs")
    return result


_QUOTE_ALIASES = {
    "trade_date": ("atdate", "trade_date", "date"),
    "settlement_date": ("settledate", "settlement_date"),
    "suspended": ("susp", "suspended", "suspension"),
    "close": ("closing", "close"),
    "bid": ("bid",),
    "ask": ("ask",),
    "low": ("low",),
    "high": ("high",),
    "volume": ("vol", "volume"),
    "turnover_value": ("turn", "turnover", "amount"),
    "vwap": ("vwap",),
    "adj_close": ("adjclose", "adj_close"),
    "adj_bid": ("adjbid", "adj_bid"),
    "adj_ask": ("adjask", "adj_ask"),
    "adj_low": ("adjlow", "adj_low"),
    "adj_high": ("adjhigh", "adj_high"),
    "adj_volume": ("adjvol", "adj_volume"),
    "adj_vwap": ("adjvwap", "adj_vwap"),
    "source_total_return": ("totalret", "total_return"),
}


def normalize_webbsite_quotes(frame: pd.DataFrame, issue_id: int) -> pd.DataFrame:
    """Normalize a daily pricesCSV.asp export for one stable Webb-site issue ID.

    The source CSV intentionally has no open column. Do not synthesize one from
    another field or use these rows for next-session-open executable labels.
    """
    if frame is None or frame.empty:
        raise ValueError("Webb-site prices CSV is empty")
    try:
        normalized_issue_id = int(issue_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Webb-site issue ID: {issue_id!r}") from exc
    if normalized_issue_id <= 0:
        raise ValueError("Webb-site issue ID must be a positive integer")

    columns = {_key(column): column for column in frame.columns}
    mapping = {}
    for target, aliases in _QUOTE_ALIASES.items():
        for alias in aliases:
            if _key(alias) in columns:
                mapping[target] = columns[_key(alias)]
                break

    missing = {"trade_date", "close"} - set(mapping)
    if missing:
        raise ValueError(
            f"Webb-site prices CSV is missing {sorted(missing)}; "
            f"available columns={list(frame.columns)}"
        )

    result = pd.DataFrame()
    parsed_dates = pd.to_datetime(frame[mapping["trade_date"]], errors="coerce")
    if parsed_dates.isna().any():
        invalid = int(parsed_dates.isna().sum())
        raise ValueError(f"Webb-site prices CSV contains {invalid} invalid trade dates")
    result["trade_date"] = parsed_dates.dt.date
    result["issue_id"] = [normalized_issue_id] * len(result)

    if "settlement_date" in mapping:
        result["settlement_date"] = pd.to_datetime(
            frame[mapping["settlement_date"]], errors="coerce"
        ).dt.date
    else:
        result["settlement_date"] = None

    if "suspended" in mapping:
        truthy = {"1", "true", "t", "yes", "y"}
        falsey = {"0", "false", "f", "no", "n"}
        def parse_suspended(value):
            token = str(value).strip().lower()
            if token in truthy:
                return True
            if token in falsey:
                return False
            return None
        result["suspended"] = frame[mapping["suspended"]].map(parse_suspended)
    else:
        result["suspended"] = None

    numeric_fields = (
        "close", "bid", "ask", "low", "high", "volume", "turnover_value", "vwap",
        "adj_close", "adj_bid", "adj_ask", "adj_low", "adj_high", "adj_volume",
        "adj_vwap", "source_total_return",
    )
    for target in numeric_fields:
        if target in mapping:
            values = (
                frame[mapping[target]]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
                .replace({"": None, "-": None, "None": None})
            )
            result[target] = pd.to_numeric(values, errors="coerce")
        else:
            result[target] = None

    result["volume"] = pd.to_numeric(result["volume"], errors="coerce").round().astype("Int64")
    result["adj_volume"] = pd.to_numeric(result["adj_volume"], errors="coerce").round().astype("Int64")
    result = (
        result.sort_values("trade_date")
        .drop_duplicates(["issue_id", "trade_date"], keep="last")
        .reset_index(drop=True)
    )
    suspended = result["suspended"].fillna(False).astype(bool)
    # Suspended rows have no daily return and cannot become the next base price.
    eligible_close = result["adj_close"].where(~suspended)
    previous_adj_close = eligible_close.ffill().shift(1)
    valid_return = (
        ~suspended
        & previous_adj_close.notna()
        & (previous_adj_close > 0)
        & result["adj_close"].notna()
    )
    result["adj_close_return_1d"] = None
    result.loc[valid_return, "adj_close_return_1d"] = (
        result.loc[valid_return, "adj_close"] / previous_adj_close.loc[valid_return] - 1.0
    )
    return result


def import_webbsite_quotes(
    settings: Settings,
    csv_path: str | Path,
    issue_id: int,
    source: str = "webbsite_ccby",
    dry_run: bool = False,
) -> dict[str, int | str | float]:
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Webb-site prices CSV not found: {path}")

    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    quotes = normalize_webbsite_quotes(raw, issue_id)
    summary = {
        "rows": len(quotes),
        "issue_id": int(issue_id),
        "first_date": str(quotes["trade_date"].min()),
        "last_date": str(quotes["trade_date"].max()),
        "suspension_rows": int(quotes["suspended"].fillna(False).sum()),
        "turnover_value_rows": int(quotes["turnover_value"].notna().sum()),
        "adjusted_close_rows": int(quotes["adj_close"].notna().sum()),
        "open_rows": 0,
    }
    if not dry_run:
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            store.save_historical_security_quotes(quotes, source=source)
    return summary


def import_webbsite_registry(
    settings: Settings,
    csv_path: str | Path,
    source: str = "webbsite_ccby",
    dry_run: bool = False,
) -> dict[str, int]:
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Webb-site registry CSV not found: {path}")

    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    normalized = normalize_webbsite_registry(raw)
    summary = {
        "rows": len(normalized),
        "issues": int(normalized["issue_id"].nunique()),
        "listing_ids": int(normalized["listing_id"].nunique()),
        "recycled_codes": int(
            normalized.dropna(subset=["stock_code"])
            .groupby("stock_code")["issue_id"].nunique()
            .gt(1)
            .sum()
        ),
    }
    if dry_run:
        return summary

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_historical_security_listings(normalized, source=source)
    return summary
