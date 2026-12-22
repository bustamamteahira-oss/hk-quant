from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from ..config import hong_kong_today
from ..normalization import normalize_stock_code
from .base import RateLimitError

LOG = logging.getLogger(__name__)
_HK_TZ = ZoneInfo("Asia/Hong_Kong")
_CHART_HOSTS = (
    "https://query1.finance.yahoo.com",
    "https://query2.finance.yahoo.com",
)


def to_yahoo_hk_symbol(stock_code: str) -> str:
    """Convert an HKEX stock code to Yahoo Finance's ``.HK`` symbol format.

    Yahoo Finance requires four-digit zero-padded tickers for codes below 10000
    (for example ``08218`` -> ``8218.HK``; ``00005`` -> ``0005.HK``) and five
    digits for codes >= 10000 (for example ``80700`` -> ``80700.HK``). Passing
    ``08218.HK`` returns HTTP 404 on Yahoo's chart endpoint.
    """
    code = normalize_stock_code(stock_code)
    number = int(code)
    return f"{number:04d}.HK" if number < 10000 else f"{number:05d}.HK"


class YahooFinanceProvider:
    """Zero-key Yahoo Finance v8 chart JSON adapter for HKEX cross-verification.

    Calls the chart JSON endpoint directly via ``requests`` (no ``yfinance``
    dependency) so the untouched raw payload is preserved in
    ``frame.attrs['raw_payload']``. ``amount`` is intentionally left ``NULL``
    because Yahoo does not report HKD turnover value.
    """

    name = "yahoo_finance"

    def __init__(
        self,
        timeout: int = 25,
        request_interval_seconds: float = 0.6,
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
                "Accept": "application/json,text/plain,*/*",
            }
        )
        self._last_request_at = 0.0

    def close(self) -> None:
        self.session.close()

    def get_universe(self) -> pd.DataFrame:
        raise RuntimeError(
            "Yahoo Finance is a daily-bar cross-check provider only; use the HKEX "
            "securities-list provider for universe discovery."
        )

    def _fetch_chart_payload(
        self, symbol: str, period1: int, period2: int
    ) -> dict | None:
        params = {
            "period1": period1,
            "period2": period2,
            "interval": "1d",
            "events": "div,splits",
            "includeAdjustedClose": "true",
        }
        last_error: Exception | None = None
        for host in _CHART_HOSTS:
            wait = self.request_interval_seconds - (
                time.monotonic() - self._last_request_at
            )
            if wait > 0:
                time.sleep(wait)
            url = f"{host}/v8/finance/chart/{symbol}"
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                self._last_request_at = time.monotonic()
            except requests.RequestException as exc:
                last_error = exc
                continue

            if response.status_code in (403, 429):
                raise RateLimitError(
                    f"Yahoo Finance chart endpoint returned HTTP {response.status_code} for {symbol}"
                )
            if response.status_code == 404:
                return None
            if response.status_code >= 500:
                last_error = RuntimeError(
                    f"Yahoo Finance HTTP {response.status_code} for {symbol}"
                )
                continue
            response.raise_for_status()
            payload = response.json()
            chart = payload.get("chart") or {}
            error = chart.get("error")
            if error:
                code = str(error.get("code", ""))
                desc = str(error.get("description", ""))
                if code.lower() == "not found" or "no data found" in desc.lower():
                    return None
                raise ValueError(f"Yahoo Finance error for {symbol}: {code}: {desc}")
            return payload

        if last_error is not None:
            raise RuntimeError(
                f"Yahoo Finance request failed across hosts for {symbol}: {last_error}"
            ) from last_error
        return None

    def get_daily_bars(
        self,
        stock_code: str,
        start_date: date,
        end_date: date,
        adjustment: str = "",
    ) -> pd.DataFrame:
        norm_adj = (adjustment or "").strip().lower()
        if norm_adj not in ("", "raw", "split_adjusted", "qfq"):
            raise ValueError(
                f"Unsupported Yahoo Finance adjustment mode: {adjustment!r}"
            )
        if end_date < start_date:
            raise ValueError("end_date must be on or after start_date")

        code = normalize_stock_code(stock_code)
        symbol = to_yahoo_hk_symbol(code)
        fetch_end = max(end_date, hong_kong_today()) if norm_adj in ("", "raw") else end_date
        period1 = int(
            datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc).timestamp()
        )
        end_plus = fetch_end + timedelta(days=2)
        period2 = int(
            datetime(end_plus.year, end_plus.month, end_plus.day, tzinfo=timezone.utc).timestamp()
        )

        payload = self._fetch_chart_payload(symbol, period1, period2)
        columns = ["date", "open", "high", "low", "close", "volume", "amount", "adj_close"]
        if not payload:
            empty = pd.DataFrame(columns=columns)
            empty.attrs["provider_name"] = self.name
            return empty

        results = (payload.get("chart") or {}).get("result") or []
        if not results:
            empty = pd.DataFrame(columns=columns)
            empty.attrs["provider_name"] = self.name
            empty.attrs["raw_payload"] = payload
            return empty

        result_obj = results[0]
        meta = result_obj.get("meta") or {}
        currency = str(meta.get("currency") or "HKD").strip().upper()
        timestamps = result_obj.get("timestamp") or []
        if not timestamps:
            empty = pd.DataFrame(columns=columns)
            empty.attrs["provider_name"] = self.name
            empty.attrs["raw_payload"] = payload
            empty.attrs["currency"] = currency
            return empty

        quote = ((result_obj.get("indicators") or {}).get("quote") or [{}])[0]
        adj_list = (
            ((result_obj.get("indicators") or {}).get("adjclose") or [{}])[0].get(
                "adjclose"
            )
            or []
        )

        n = len(timestamps)
        dates = [
            datetime.fromtimestamp(int(ts), _HK_TZ).date() for ts in timestamps
        ]
        frame = pd.DataFrame(
            {
                "date": dates,
                "open": quote.get("open", [None] * n),
                "high": quote.get("high", [None] * n),
                "low": quote.get("low", [None] * n),
                "close": quote.get("close", [None] * n),
                "volume": quote.get("volume", [None] * n),
                "amount": [np.nan] * n,
                "adj_close": adj_list if len(adj_list) == n else [np.nan] * n,
            }
        )
        for col in ("open", "high", "low", "close", "volume", "adj_close"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame = (
            frame.dropna(subset=["date", "open", "high", "low", "close"])
            .drop_duplicates("date", keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )

        corporate_actions: list[dict] = []
        splits_raw: list[tuple[date, float]] = []
        events = result_obj.get("events") or {}
        for event in (events.get("splits") or {}).values():
            try:
                ex_date = datetime.fromtimestamp(int(event["date"]), _HK_TZ).date()
                numerator = float(event["numerator"])
                denominator = float(event["denominator"])
                if numerator <= 0 or denominator <= 0:
                    continue
                ratio = numerator / denominator
                splits_raw.append((ex_date, ratio))
                action_type = "consolidation" if ratio < 1.0 else "split"
                corporate_actions.append(
                    {
                        "provider_name": self.name,
                        "stock_code": code,
                        "ex_date": ex_date,
                        "action_type": action_type,
                        "split_ratio": ratio,
                        "cash_dividend": None,
                        "raw_factor": None,
                        "description": f"Yahoo splitRatio={event.get('splitRatio', f'{numerator}:{denominator}')}",
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue

        for event in (events.get("dividends") or {}).values():
            try:
                ex_date = datetime.fromtimestamp(int(event["date"]), _HK_TZ).date()
                amount = float(event["amount"])
                corporate_actions.append(
                    {
                        "provider_name": self.name,
                        "stock_code": code,
                        "ex_date": ex_date,
                        "action_type": "dividend",
                        "split_ratio": None,
                        "cash_dividend": amount,
                        "raw_factor": None,
                        "description": f"Yahoo cash dividend={amount}",
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue

        if norm_adj in ("", "raw") and splits_raw:
            # Undo Yahoo's retroactive split adjustment so dates strictly before
            # each split ex-date reflect approximate as-traded raw prices/volumes.
            for ex_date, ratio in sorted(splits_raw, key=lambda item: item[0]):
                mask = frame["date"] < ex_date
                if mask.any():
                    for col in ("open", "high", "low", "close"):
                        frame.loc[mask, col] = frame.loc[mask, col] * ratio
                    vol_valid = mask & frame["volume"].notna()
                    frame.loc[vol_valid, "volume"] = frame.loc[vol_valid, "volume"] / ratio
        elif norm_adj == "qfq":
            valid_ratio = (
                frame["close"].notna()
                & (frame["close"] > 0)
                & frame["adj_close"].notna()
            )
            scale = pd.Series(np.nan, index=frame.index, dtype="float64")
            scale.loc[valid_ratio] = (
                frame.loc[valid_ratio, "adj_close"] / frame.loc[valid_ratio, "close"]
            )
            for col in ("open", "high", "low", "close"):
                frame[col] = frame[col] * scale

        frame = frame[
            frame["date"].between(start_date, end_date, inclusive="both")
        ].reset_index(drop=True)
        frame.attrs["provider_name"] = self.name
        frame.attrs["raw_payload"] = payload
        frame.attrs["currency"] = currency
        frame.attrs["corporate_actions"] = corporate_actions
        frame.attrs["yahoo_symbol"] = symbol
        return frame
