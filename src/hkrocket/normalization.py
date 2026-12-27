from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


# Absolute price tolerance for floating-point serialization noise (HKD).
OHLC_PRICE_TOLERANCE = 1e-4


COLUMN_ALIASES = {
    "trade_date": ["日期", "时间", "date", "trade_date", "datetime", "atdate"],
    "stock_code": ["代码", "证券代码", "股票代码", "stock_code", "stock code", "stockcode", "security code", "code", "symbol"],
    "name": ["名称", "股票名称", "中文名称", "英文名称", "name", "security_name", "name of securities", "name of security", "security name"],
    "open": ["开盘", "开盘价", "open", "opening", "开"],
    "high": ["最高", "最高价", "high", "高"],
    "low": ["最低", "最低价", "low", "低"],
    "close": ["收盘", "收盘价", "最新价", "close", "closing", "price", "收"],
    "volume": ["成交量", "成交股数", "volume", "vol"],
    "amount": ["成交额", "成交金额", "amount", "turnover_value", "turn", "成交额(港元)"],
    "turnover_rate": ["换手率", "turnover_rate"],
}


def normalize_stock_code(value: Any) -> str:
    """Return a five-character HKEX code without a prefix or suffix.

    Rejects codes with more than five digits rather than silently slicing the
    trailing digits (for example, A-share ``600519`` raises ``ValueError``).
    """
    if value is None or pd.isna(value):
        raise ValueError("stock code is empty")
    raw = str(value).strip().upper()
    if not raw:
        raise ValueError("stock code is empty")
    raw = re.sub(r"\.HK$", "", raw)
    raw = re.sub(r"^HK", "", raw)
    if re.fullmatch(r"[0-9]+\.0+", raw):
        raw = raw.split(".", 1)[0]
    if not (raw.isascii() and raw.isdigit()) or not (1 <= len(raw) <= 5) or int(raw) <= 0:
        raise ValueError(f"invalid stock code: {value!r}")
    return raw.zfill(5)


def _find_column(columns: list[Any], target: str) -> Any | None:
    def normalize(value: Any) -> str:
        return str(value).strip().lower().replace(" ", "").replace("_", "")

    aliases = {normalize(alias) for alias in COLUMN_ALIASES[target]}
    return next(
        (column for column in columns if normalize(column) in aliases),
        None,
    )


def _find_optional_column(columns: list[Any], aliases: tuple[str, ...]) -> Any | None:
    normalized = {str(column).strip().lower().replace(" ", "").replace("_", ""): column for column in columns}
    return next(
        (
            normalized[alias.replace(" ", "").replace("_", "")]
            for alias in aliases
            if alias.replace(" ", "").replace("_", "") in normalized
        ),
        None,
    )


def normalize_universe(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("provider returned an empty universe")
    columns = list(frame.columns)
    code_col = _find_column(columns, "stock_code")
    name_col = _find_column(columns, "name")
    if code_col is None:
        raise ValueError(f"universe response has no recognizable code column: {columns}")

    optional = {
        "security_category": _find_optional_column(
            columns, ("category", "securitycategory", "security type", "type")
        ),
        "board": _find_optional_column(
            columns, ("board", "listing board", "market", "board name", "sub-category", "subcategory")
        ),
        "board_lot": _find_optional_column(
            columns, ("boardlot", "board lot", "boardlotsize", "board lot size")
        ),
        "isin": _find_optional_column(columns, ("isin", "isin code")),
        "currency": _find_optional_column(
            columns, ("currency", "trading currency", "issue currency")
        ),
    }

    output = pd.DataFrame()
    output["stock_code"] = frame[code_col].map(normalize_stock_code)
    output["name"] = (
        frame[name_col].fillna("").astype(str).str.strip()
        if name_col is not None
        else ""
    )
    for target, column in optional.items():
        if column is None:
            output[target] = pd.NA
        else:
            output[target] = frame[column].where(frame[column].notna(), None)
            if target in {"board", "security_category", "isin", "currency"}:
                output[target] = output[target].map(
                    lambda value: None if value is None or pd.isna(value) else str(value).strip()
                )
            elif target == "board_lot":
                values = output[target].map(
                    lambda value: None
                    if value is None or pd.isna(value)
                    else str(value).replace(",", "").strip()
                )
                output[target] = pd.to_numeric(values, errors="coerce").astype("Int64")

    output = output.drop_duplicates(subset=["stock_code"], keep="last").reset_index(drop=True)
    output["board"] = output["board"].fillna("unknown")
    output["instrument_type"] = [
        classify_instrument(name, code, category, board=board, currency=currency)
        for name, code, category, board, currency in zip(
            output["name"],
            output["stock_code"],
            output["security_category"],
            output["board"],
            output["currency"],
        )
    ]
    return output


def is_public_float_shortfall_name(name: Any) -> bool:
    """Return True if an HKEX short name carries the current ``-PF`` status marker.

    Under HKEX Rule 13.32F, ``-PF`` denotes a significant public float shortfall
    (a time-varying listing status, NOT a non-ordinary security type). Never apply
    the current flag retroactively to exclude historical research data.
    """
    if name is None or pd.isna(name):
        return False
    return str(name).upper().strip().endswith(("-PF", " PF"))


def is_secondary_listing_name(name: Any) -> bool:
    """Return True if an HKEX short name carries a secondary-listing marker (``-S``, ``-SW``, ``-DRS``).

    Does NOT match ``-SS`` (Stapled Securities).
    """
    if name is None or pd.isna(name):
        return False
    upper = re.sub(r"(?:-|\s+)PF$", "", str(name).upper().strip()).strip()
    return upper.endswith(("-S", " S", "-SW", " SW", "-DRS", " DRS"))


def classify_instrument(
    name: str,
    stock_code: str | None = None,
    security_category: str | None = None,
    *,
    board: str | None = None,
    currency: str | None = None,
) -> str:
    """Bilingual name classifier plus HKEX board, code, suffix, and dual-counter rules.

    Separates non-ordinary equity counters (``depositary_receipt``, ``stapled_security``,
    ``trading_only``, ``temporary_counter``, ``investment_company``, ``dual_counter_rmb``)
    out of ``ordinary_candidate`` while keeping every security in ``security_master`` for
    full auditability. Preserves ``-S`` / ``-SW`` (secondary listing) and ``-PF`` (HKEX
    time-varying public float shortfall status) as ordinary equity when applicable.
    """
    category_raw = (
        ""
        if security_category is None or pd.isna(security_category)
        else str(security_category)
    )
    category = category_raw.upper().replace(" ", "")
    board_raw = "" if board is None or pd.isna(board) else str(board)
    board_norm = board_raw.upper().replace(" ", "")
    currency_raw = "" if currency is None or pd.isna(currency) else str(currency)
    currency_norm = currency_raw.upper().strip()
    name_upper = str(name).upper().strip()
    base_name = re.sub(r"(?:-|\s+)PF$", "", name_upper).strip()
    digits = re.sub(r"\D", "", str(stock_code or ""))
    code_num = int(digits) if digits else None

    if category:
        if any(token in category for token in ("WARRANT", "CBBC", "BULL/BEAR")):
            return "warrant_or_cbbc"
        if any(token in category for token in ("ETF", "EXCHANGETRADEDFUND", "EXCHANGETRADEDPRODUCT")):
            return "etf"
        if "REIT" in category or "REALESTATEINVESTMENTTRUST" in category:
            return "reit"
        if any(token in category for token in ("DEPOSITARYRECEIPT", "DEPOSITORYRECEIPT")):
            return "depositary_receipt"
        if "STAPLED" in category:
            return "stapled_security"
        if any(token in category for token in ("BOND", "DEBT", "PREFERENCE", "DEBENTURE")):
            return "other"

    if base_name.endswith(("-DRS", " DRS", "-DR", " DR")):
        return "depositary_receipt"
    if base_name.endswith(("-SS", " SS")):
        return "stapled_security"

    if board_norm == "TRADINGONLYSECURITIES":
        return "trading_only"
    if (code_num is not None and 2900 <= code_num <= 2999) or name_upper.endswith((" RTS", "-OLD")):
        return "temporary_counter"
    if board_norm == "INVESTMENTCOMPANIES":
        return "investment_company"

    if category and any(token in category for token in ("EQUITY", "ORDINARYSHARE", "COMMONSHARE")):
        if code_num is not None and 80000 <= code_num <= 89999:
            return "dual_counter_rmb"
        if currency_norm in {"RMB", "CNY"} and name_upper.endswith(("-R", "-WR", "-SWR")):
            return "dual_counter_rmb"
        return "ordinary_candidate"

    value = name_upper.replace(" ", "")
    derivative_tokens = (
        "牛熊", "牛熊證", "牛熊证", "認股證", "认股证", "權證", "权证",
        "WARRANT", "CBBC", "窩輪", "窝轮", "界內證", "界内证",
        "INLINEWARRANT", "CALLWARRANT", "PUTWARRANT",
    )
    if any(token in value for token in derivative_tokens):
        return "warrant_or_cbbc"
    # HK warrant/CBBC short names often end with numerals plus 购/購/沽/牛/熊 and a series letter.
    if re.search(r"[零〇一二三四五六七八九十\d]{1,3}[购購沽牛熊][A-Z]?$", value):
        return "warrant_or_cbbc"
    if "ETF" in value or any(token in value for token in ("交易所買賣基金", "交易所买卖基金")):
        return "etf"
    if "REIT" in value or any(token in value for token in ("房地產信託", "房地产信托", "房託", "房托")):
        return "reit"
    if any(token in value for token in (
        "債券", "债券", "BOND", "優先股", "优先股", "永續證券", "永续证券", "票據", "票据",
    )):
        return "other"
    if code_num is not None and 80000 <= code_num <= 89999 and currency_norm in {"RMB", "CNY"}:
        return "dual_counter_rmb"
    if code_num is not None and 10000 <= code_num <= 89999:
        return "review_required"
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
    for col in ("open", "high", "low", "close", "volume"):
        output = output[np.isfinite(output[col].to_numpy(dtype="float64"))]
    output = output[output["volume"] >= 0]
    output["volume"] = output["volume"].round().astype("int64")
    return output.sort_values("trade_date").drop_duplicates("trade_date", keep="last")[columns_out].reset_index(drop=True)



def invalid_ohlc_mask(
    frame: pd.DataFrame, tolerance: float = OHLC_PRICE_TOLERANCE
) -> pd.Series:
    """Return rows whose OHLC prices are non-positive, non-finite, missing, or violate range beyond tolerance."""
    if tolerance < 0:
        raise ValueError("OHLC tolerance must be non-negative")
    if frame.empty:
        return pd.Series(False, index=frame.index, dtype=bool)
    required = {"open", "high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"OHLC frame is missing columns: {sorted(missing)}")
    prices = {
        column: pd.to_numeric(frame[column], errors="coerce")
        for column in required
    }
    non_finite = (
        ~np.isfinite(prices["open"].to_numpy(dtype="float64", na_value=np.nan))
        | ~np.isfinite(prices["high"].to_numpy(dtype="float64", na_value=np.nan))
        | ~np.isfinite(prices["low"].to_numpy(dtype="float64", na_value=np.nan))
        | ~np.isfinite(prices["close"].to_numpy(dtype="float64", na_value=np.nan))
    )
    invalid = (
        pd.Series(non_finite, index=frame.index, dtype=bool)
        | (prices["open"] <= 0)
        | (prices["high"] <= 0)
        | (prices["low"] <= 0)
        | (prices["close"] <= 0)
        | (prices["low"] > prices["high"] + tolerance)
        | (prices["open"] < prices["low"] - tolerance)
        | (prices["open"] > prices["high"] + tolerance)
        | (prices["close"] < prices["low"] - tolerance)
        | (prices["close"] > prices["high"] + tolerance)
    )
    return invalid.fillna(True).astype(bool)


def nominal_close_outside_hl_mask(
    frame: pd.DataFrame, tolerance: float = OHLC_PRICE_TOLERANCE
) -> pd.Series:
    """Return rows where HKEX nominal close falls outside executed board-lot [low, high].

    On HKEX, the official Nominal Closing Price can be determined by the last
    resting bid/ask or odd-lot quote even when board-lot trades stayed inside a
    narrower [low, high] range.
    """
    if tolerance < 0:
        raise ValueError("OHLC tolerance must be non-negative")
    if frame.empty:
        return pd.Series(False, index=frame.index, dtype=bool)
    required = {"open", "high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"OHLC frame is missing columns: {sorted(missing)}")
    prices = {
        column: pd.to_numeric(frame[column], errors="coerce")
        for column in required
    }
    all_finite = (
        np.isfinite(prices["open"].to_numpy(dtype="float64", na_value=np.nan))
        & np.isfinite(prices["high"].to_numpy(dtype="float64", na_value=np.nan))
        & np.isfinite(prices["low"].to_numpy(dtype="float64", na_value=np.nan))
        & np.isfinite(prices["close"].to_numpy(dtype="float64", na_value=np.nan))
    )
    valid_range = (
        pd.Series(all_finite, index=frame.index, dtype=bool)
        & (prices["open"] > 0)
        & (prices["high"] > 0)
        & (prices["low"] > 0)
        & (prices["close"] > 0)
        & (prices["low"] <= prices["high"] + tolerance)
        & (prices["open"] >= prices["low"] - tolerance)
        & (prices["open"] <= prices["high"] + tolerance)
    )
    outside = (prices["close"] < prices["low"] - tolerance) | (
        prices["close"] > prices["high"] + tolerance
    )
    return (valid_range & outside).fillna(False).astype(bool)


def is_hkd_currency(value: Any) -> bool:
    """Return True only when currency is explicitly HKD (fail-closed on unknown/missing)."""
    if value is None or pd.isna(value):
        return False
    token = str(value).strip().upper()
    return token == "HKD"
