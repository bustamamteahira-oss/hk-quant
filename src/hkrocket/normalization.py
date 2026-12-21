from __future__ import annotations

import re
from typing import Any

import pandas as pd


COLUMN_ALIASES = {
    "trade_date": ["日期", "时间", "date", "trade_date", "datetime"],
    "stock_code": ["代码", "证券代码", "股票代码", "stock_code", "code", "symbol"],
    "name": ["名称", "股票名称", "name", "security_name"],
    "open": ["开盘", "开盘价", "open", "开"],
    "high": ["最高", "最高价", "high", "高"],
    "low": ["最低", "最低价", "low", "低"],
    "close": ["收盘", "收盘价", "最新价", "close", "price", "收"],
    "volume": ["成交量", "成交股数", "volume", "vol"],
    "amount": ["成交额", "成交金额", "amount", "turnover_value", "成交额(港元)"],
    "turnover_rate": ["换手率", "turnover_rate", "turnover"],
}


def normalize_stock_code(value: Any) -> str:
    """Return a five-character HKEX code without a suffix."""
    if value is None or pd.isna(value):
        raise ValueError("stock code is empty")
    raw = str(value).strip().upper()
    raw = re.sub(r"\.HK$", "", raw)
    raw = re.sub(r"\.0+$", "", raw)
    raw = re.sub(r"[^0-9]", "", raw)
    if not raw:
        raise ValueError(f"invalid stock code: {value!r}")
    if len(raw) > 5:
        raw = raw[-5:]
    return raw.zfill(5)


def _find_column(columns: list[Any], target: str) -> Any | None:
    aliases = {str(alias).strip().lower() for alias in COLUMN_ALIASES[target]}
    return next((column for column in columns if str(column).strip().lower() in aliases), None)


def normalize_universe(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("provider returned an empty universe")
    code_col = _find_column(list(frame.columns), "stock_code")
    name_col = _find_column(list(frame.columns), "name")
    if code_col is None:
        raise ValueError(f"universe response has no recognizable code column: {list(frame.columns)}")
    output = pd.DataFrame()
    output["stock_code"] = frame[code_col].map(normalize_stock_code)
    output["name"] = frame[name_col].astype(str).str.strip() if name_col is not None else ""
    output = output.drop_duplicates(subset=["stock_code"], keep="last").reset_index(drop=True)
    output["instrument_type"] = output["name"].map(classify_instrument)
    output["board"] = "unknown"
    return output


def classify_instrument(name: str) -> str:
    """Conservative name-based hint; unrecognized share-like listings remain candidates."""
    value = str(name).upper()
    if any(token in value for token in ["牛熊", "認股證", "權證", "WARRANT", "CBBC"]):
        return "warrant_or_cbbc"
    if "ETF" in value or "交易所買賣基金" in value:
        return "etf"
    if "REIT" in value or "房地產信託" in value or "房託" in value:
        return "reit"
    if any(token in value for token in ["債券", "BOND", "優先股"]):
        return "other"
    return "ordinary_candidate"


def normalize_bars(frame: pd.DataFrame, stock_code: str) -> pd.DataFrame:
    columns_out = ["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns_out)
    columns = list(frame.columns)
    mapping = {
        target: found
        for target in ["trade_date", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
        if (found := _find_column(columns, target)) is not None
    }
    required = {"trade_date", "open", "high", "low", "close", "volume"}
    missing = required - set(mapping)
    if missing:
        raise ValueError(f"bar response missing required fields {sorted(missing)}; columns={columns}")
    output = pd.DataFrame()
    output["trade_date"] = pd.to_datetime(frame[mapping["trade_date"]], errors="coerce").dt.date
    for field in ["open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
        output[field] = pd.to_numeric(frame[mapping[field]], errors="coerce") if field in mapping else pd.NA
    output["stock_code"] = normalize_stock_code(stock_code)
    output = output.dropna(subset=["trade_date", "open", "high", "low", "close", "volume"])
    output["volume"] = output["volume"].round().astype("int64")
    return output.sort_values("trade_date").drop_duplicates("trade_date", keep="last")[columns_out].reset_index(drop=True)
