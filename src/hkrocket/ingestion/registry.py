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
