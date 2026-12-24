from __future__ import annotations

import logging
import math
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

LOG = logging.getLogger(__name__)

_CODE_RE = re.compile(r"^\d{5}$")
TENCENT_QT_URL = "https://qt.gtimg.cn/q="


def normalize_hk_codes(codes: list[str] | tuple[str, ...], *, max_codes: int = 200) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in codes:
        s = str(raw or "").strip()
        if s.isdigit() and len(s) <= 5:
            s = s.zfill(5)
        if not _CODE_RE.match(s):
            raise ValueError(f"Invalid HK stock code: {raw!r} (expected 5 digits)")
        if s not in seen:
            if len(out) >= max_codes:
                raise ValueError(f"Too many stock codes requested (max {max_codes})")
            seen.add(s)
            out.append(s)
    return out


def _opt_float(fields: list[str], idx: int, *, zero_is_none: bool = False) -> float | None:
    if idx >= len(fields):
        return None
    raw = fields[idx].strip()
    if not raw or raw in ("-", "--", "N/A", "nan", "NaN"):
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    if zero_is_none and val == 0.0:
        return None
    return val


def _opt_int(fields: list[str], idx: int) -> int | None:
    fv = _opt_float(fields, idx, zero_is_none=True)
    return int(round(fv)) if fv is not None else None


def parse_tencent_hk_quote_text(raw_text: str, *, fetched_at: str | None = None) -> dict[str, dict[str, Any]]:
    """Parse Tencent ``qt.gtimg.cn/q=r_hkXXXXX`` GBK response into normalized snapshots.

    Field indices cross-checked against Eastmoney ``push2``, live quotes, and mathematical ratios:
    - [1] name_zh, [2] stock_code, [3] latest price, [4] prev_close, [5] open, [6] volume (shares)
    - [30] quote_time, [32] pct_chg%, [33] high, [34] low, [37] amount (HKD)
    - [39] pe_static, [44] market_cap_hkd_yi (HK-listed cap, 100M HKD), [46] name_en
    - [47] dividend_yield_pct (= [72] / [3] * 100), [48]/[49] 52w high/low
    - [57] pe_ttm, [58] pb, [60] board_lot, [72] dps_hkd, [75] currency
    """
    ts = fetched_at or datetime.now(timezone.utc).isoformat()
    out: dict[str, dict[str, Any]] = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if '="' not in line:
            continue
        _, rest = line.split('="', 1)
        fields = rest.rstrip('";').split("~")
        if len(fields) < 62:
            continue
        raw_code = fields[2].strip()
        if not raw_code.isdigit():
            continue
        code = raw_code.zfill(5)
        name_zh = fields[1].strip() or None
        name_en = fields[46].strip() if len(fields) > 46 and fields[46].strip() else None
        quote_time = fields[30].strip() if len(fields) > 30 and fields[30].strip() else None
        currency = fields[75].strip() if len(fields) > 75 and fields[75].strip() else "HKD"

        out[code] = {
            "stock_code": code,
            "name_zh": name_zh,
            "name_en": name_en,
            "quote_price": _opt_float(fields, 3, zero_is_none=True),
            "quote_prev_close": _opt_float(fields, 4, zero_is_none=True),
            "quote_open": _opt_float(fields, 5, zero_is_none=True),
            "quote_high": _opt_float(fields, 33, zero_is_none=True),
            "quote_low": _opt_float(fields, 34, zero_is_none=True),
            "quote_volume": _opt_float(fields, 6),
            "quote_amount": _opt_float(fields, 37),
            "quote_pct_chg": _opt_float(fields, 32),
            "quote_time": quote_time,
            "pe_static": _opt_float(fields, 39, zero_is_none=True),
            "pe_ttm": _opt_float(fields, 57, zero_is_none=True),
            "pb": _opt_float(fields, 58, zero_is_none=True),
            "dividend_yield_pct": _opt_float(fields, 47),
            "dps_hkd": _opt_float(fields, 72),
            "market_cap_hkd_yi": _opt_float(fields, 44, zero_is_none=True),
            "week52_high": _opt_float(fields, 48, zero_is_none=True),
            "week52_low": _opt_float(fields, 49, zero_is_none=True),
            "board_lot": _opt_int(fields, 60),
            "currency": currency,
            "xueqiu_url": f"https://xueqiu.com/S/{code}",
            "source": "tencent_qt",
            "fetched_at": ts,
        }
    return out


def fetch_tencent_hk_fundamentals(
    codes: list[str] | tuple[str, ...],
    *,
    timeout: float = 10.0,
    chunk_size: int = 50,
) -> dict[str, dict[str, Any]]:
    """Fetch current HK Chinese names and valuation snapshot from Tencent quote endpoint.

    Note: Returned PE/PB/dividend yield are live point-in-observation snapshots,
    NOT historical point-in-time backtest features.
    """
    norm = normalize_hk_codes(list(codes))
    if not norm:
        return {}
    ts = datetime.now(timezone.utc).isoformat()
    merged: dict[str, dict[str, Any]] = {}
    for i in range(0, len(norm), chunk_size):
        chunk = norm[i : i + chunk_size]
        query = ",".join(f"r_hk{c}" for c in chunk)
        req = urllib.request.Request(
            f"{TENCENT_QT_URL}{query}",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode("gbk", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            LOG.warning("Tencent HK fundamentals fetch failed for chunk %d..%d: %s", i, i + len(chunk), exc)
            raise
        merged.update(parse_tencent_hk_quote_text(raw_text, fetched_at=ts))
    return merged
