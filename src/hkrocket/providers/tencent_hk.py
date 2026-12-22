from __future__ import annotations

import json
import logging
import time
from datetime import date, timedelta

import pandas as pd
import requests

from .base import RateLimitError

LOG = logging.getLogger(__name__)

_RAW_HK_KLINE_URL = (
    "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
)
_MAX_BARS_PER_REQUEST = 2000


class TencentHKProvider:
    """Tencent Finance raw daily K-line adapter for HKEX stocks.

    Tencent's HK raw daily route accepts hkNNNNN symbols. The endpoint is
    end-anchored and caps one response at 2,000 bars, so older periods are
    fetched in sequential, overlapping-safe segments.
    """

    name = "tencent_finance"

    def __init__(
        self,
        timeout: int = 25,
        request_interval_seconds: float = 0.8,
        session: requests.Session | None = None,
    ) -> None:
        self.timeout = timeout
        self.request_interval_seconds = max(0.0, request_interval_seconds)
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
                "Accept": "application/json,text/plain,*/*",
                "Referer": "https://gu.qq.com/",
            }
        )
        self._last_request_at = 0.0

    def close(self) -> None:
        self.session.close()

    def get_universe(self) -> pd.DataFrame:
        raise RuntimeError(
            "Tencent Finance is a bar provider only; use the HKEX securities-list provider "
            "for universe discovery."
        )

    def _request_rows(self, code: str, start_date: date, end_date: date) -> list[list]:
        days = max((end_date - start_date).days, 0)
        estimated_bars = days * 5 // 7 + 10
        count = min(max(estimated_bars, 30), _MAX_BARS_PER_REQUEST)
        symbol = f"hk{code}"
        params = {
            "param": (
                f"{symbol},day,{start_date.isoformat()},{end_date.isoformat()},"
                f"{count},"
            )
        }

        wait = self.request_interval_seconds - (time.monotonic() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)

        response = self.session.get(_RAW_HK_KLINE_URL, params=params, timeout=self.timeout)
        self._last_request_at = time.monotonic()

        if response.status_code in (403, 429):
            raise RateLimitError(
                f"Tencent HK daily endpoint returned HTTP {response.status_code}"
            )
        response.raise_for_status()

        body = response.text.strip()
        lowered = body.lower()
        if any(token in lowered for token in ("too many requests", "rate limit", "访问频率", "请求过多")):
            raise RateLimitError("Tencent HK daily endpoint returned a throttling message")

        start = body.find("{")
        if start < 0:
            raise ValueError(f"Tencent HK daily endpoint returned no JSON: {body[:200]}")
        try:
            payload, _ = json.JSONDecoder().raw_decode(body[start:])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Could not parse Tencent HK daily response: {exc}") from exc

        api_code = payload.get("code")
        if api_code not in (None, 0, "0"):
            message = str(payload.get("msg", payload.get("message", "unknown API error")))[:300]
            if any(token in message.lower() for token in ("rate", "频率", "请求过多", "too many")):
                raise RateLimitError(f"Tencent HK API throttled: {message}")
            raise ValueError(f"Tencent HK API error code={api_code}: {message}")

        data = payload.get("data") or {}
        stock = data.get(symbol) or {}
        rows = stock.get("day")
        if rows is None:
            # Do not fall through to qfq/hfq arrays: this provider promises raw bars.
            if not stock:
                return []
            raise ValueError(
                f"Tencent response for {symbol} has no raw 'day' series; "
                f"available keys={sorted(stock.keys())[:20]}"
            )
        return rows

    def get_daily_bars(
        self,
        stock_code: str,
        start_date: date,
        end_date: date,
        adjustment: str = "",
    ) -> pd.DataFrame:
        if adjustment:
            raise ValueError("Tencent HK adapter currently stores raw/unadjusted daily bars only")
        if end_date < start_date:
            raise ValueError("end_date must be on or after start_date")

        code = str(stock_code).strip()
        code = code.replace(".HK", "").replace("hk", "")
        if not code.isdigit() or not (1 <= len(code) <= 5):
            raise ValueError(f"Invalid HKEX stock code for Tencent: {stock_code!r}")
        code = code.zfill(5)

        frames: list[pd.DataFrame] = []
        segment_end = end_date
        for segment_index in range(200):
            request_days = max((segment_end - start_date).days, 0)
            requested_count = min(max(request_days * 5 // 7 + 10, 30), _MAX_BARS_PER_REQUEST)
            rows = self._request_rows(code, start_date, segment_end)
            if not rows:
                break

            parsed: list[dict] = []
            for row in rows:
                if not isinstance(row, (list, tuple)) or len(row) < 6:
                    continue
                # Tencent HK raw daily row fields: date, open, close, high, low,
                # volume, reserved, turnover rate (%), amount (HKD 10k).
                # Cross-checked against Sina for 6,451 observations across 9 HK stocks.
                try:
                    amount = float(row[8]) * 10_000 if len(row) > 8 and row[8] not in (None, "") else None
                except (TypeError, ValueError):
                    amount = None
                try:
                    turnover_rate = float(row[7]) if len(row) > 7 and row[7] not in (None, "") else None
                except (TypeError, ValueError):
                    turnover_rate = None
                parsed.append(
                    {
                        "date": pd.to_datetime(row[0], errors="coerce"),
                        "open": row[1],
                        "close": row[2],
                        "high": row[3],
                        "low": row[4],
                        "volume": row[5],
                        "amount": amount,
                        "turnover_rate": turnover_rate,
                    }
                )
            raw = pd.DataFrame(parsed)
            if raw.empty:
                break
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce").dt.date
            for column in ("open", "high", "low", "close", "volume", "amount", "turnover_rate"):
                raw[column] = pd.to_numeric(raw[column], errors="coerce")
            raw = raw.dropna(subset=["date", "open", "high", "low", "close", "volume"])
            raw = raw.drop_duplicates("date", keep="last").sort_values("date")
            if raw.empty:
                break

            requested = raw[
                raw["date"].between(start_date, segment_end, inclusive="both")
            ].copy()
            if not requested.empty:
                frames.append(requested)

            oldest_date = raw["date"].min()
            # A short response means the API has no more rows to page through
            # (for example, the security IPO'd after the requested start date).
            if oldest_date <= start_date or len(raw) < requested_count:
                break

            next_end = oldest_date - timedelta(days=1)
            if next_end >= segment_end:
                raise RuntimeError("Tencent HK history segmenter failed to move backwards")
            segment_end = next_end
        else:
            raise RuntimeError(
                f"Tencent HK history exceeded the 200-segment safety limit for {code}"
            )

        if not frames:
            return pd.DataFrame(
                columns=["date", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
            )
        result = pd.concat(frames, ignore_index=True)
        result = (
            result.drop_duplicates("date", keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
        result.attrs["provider_name"] = self.name
        return result
