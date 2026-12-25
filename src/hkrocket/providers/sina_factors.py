from __future__ import annotations

import json
import logging
import math
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from ..normalization import normalize_stock_code
from .base import RateLimitError

LOG = logging.getLogger(__name__)

_SINA_FACTOR_URL = "https://finance.sina.com.cn/stock/hkstock/{code}/{kind}.js"


def parse_sina_factor_js(text: str, stock_code: str, kind: str = "hfq") -> pd.DataFrame:
    """Parse Sina HK ``hfq.js`` / ``qfq.js`` corporate-action factor responses.

    Sina appends a ``/* ... */`` trailing comment block after the JSON payload,
    so we decode with ``json.JSONDecoder().raw_decode`` starting at the first ``{``.
    """
    code = normalize_stock_code(stock_code)
    start = text.find("{")
    if start < 0:
        return pd.DataFrame()
    payload, _ = json.JSONDecoder().raw_decode(text[start:])
    rows = payload.get("data") or []
    if not rows:
        return pd.DataFrame()

    parsed = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        ex_date_ts = pd.to_datetime(item.get("d"), errors="coerce")
        if pd.isna(ex_date_ts):
            continue
        ex_date = ex_date_ts.date()
        is_anchor = ex_date <= date(1970, 1, 2)
        try:
            raw_factor = float(item["f"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(raw_factor) and raw_factor > 0):
            continue
        try:
            cash_div = float(item.get("c")) if item.get("c") not in (None, "") else None
            if cash_div is not None and not math.isfinite(cash_div):
                cash_div = None
        except (TypeError, ValueError):
            cash_div = None
        parsed.append(
            {
                "ex_date": ex_date,
                "raw_factor": raw_factor,
                "cash_dividend": cash_div,
                "is_anchor": is_anchor,
            }
        )
    if not parsed:
        return pd.DataFrame()

    df = (
        pd.DataFrame(parsed)
        .drop_duplicates("ex_date", keep="last")
        .sort_values("ex_date")
        .reset_index(drop=True)
    )
    prev_factor = df["raw_factor"].shift(1).fillna(1.0)
    events = []
    for row, prev in zip(df.itertuples(index=False), prev_factor):
        if row.is_anchor:
            action_type = f"{kind}_anchor"
            step_ratio = None
            description = f"Sina {kind} base anchor factor={row.raw_factor}"
        else:
            action_type = f"{kind}_factor"
            step_ratio = row.raw_factor / prev if prev and prev > 0 else None
            description = f"Sina {kind} cumulative factor={row.raw_factor} (prev={prev})"
        events.append(
            {
                "provider_name": "sina_finance",
                "stock_code": code,
                "ex_date": row.ex_date,
                "action_type": action_type,
                "split_ratio": step_ratio,
                "cash_dividend": row.cash_dividend,
                "raw_factor": row.raw_factor,
                "description": description,
            }
        )
    return pd.DataFrame(events)


class SinaHKFactorProvider:
    """Fetch free Sina HK historical corporate-action adjustment factor series."""

    name = "sina_finance"

    def __init__(
        self,
        timeout: int = 20,
        request_interval_seconds: float = 0.5,
        session: requests.Session | None = None,
    ) -> None:
        self.timeout = timeout
        self.request_interval_seconds = max(0.0, request_interval_seconds)
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
                ),
                "Referer": "https://finance.sina.com.cn/",
            }
        )
        self._last_request_at = 0.0

    def close(self) -> None:
        self.session.close()

    def get_factors(
        self,
        stock_code: str,
        *,
        kinds: tuple[str, ...] = ("qfq",),
        raw_dir: Path | None = None,
    ) -> pd.DataFrame:
        code = normalize_stock_code(stock_code)
        frames: list[pd.DataFrame] = []
        for kind in kinds:
            if kind not in ("hfq", "qfq"):
                raise ValueError(f"Unsupported Sina factor kind: {kind!r}")
            wait = self.request_interval_seconds - (
                time.monotonic() - self._last_request_at
            )
            if wait > 0:
                time.sleep(wait)
            url = _SINA_FACTOR_URL.format(code=code, kind=kind)
            response = self.session.get(url, timeout=self.timeout)
            self._last_request_at = time.monotonic()
            if response.status_code in (403, 429):
                raise RateLimitError(
                    f"Sina factor endpoint returned HTTP {response.status_code} for {code}"
                )
            if response.status_code == 404:
                continue
            response.raise_for_status()
            text = response.text
            if raw_dir is not None:
                dest = Path(raw_dir) / self.name / "factors" / f"{code}_{kind}.js"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8")
            try:
                parsed = parse_sina_factor_js(text, code, kind=kind)
            except (ValueError, json.JSONDecodeError) as exc:
                LOG.warning("Could not parse Sina %s factor JS for %s: %s", kind, code, exc)
                continue
            if not parsed.empty:
                frames.append(parsed)
        if not frames:
            return pd.DataFrame(
                columns=[
                    "provider_name", "stock_code", "ex_date", "action_type",
                    "split_ratio", "cash_dividend", "raw_factor", "description",
                ]
            )
        return pd.concat(frames, ignore_index=True)
