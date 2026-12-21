from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pandas as pd

from .base import RateLimitError

_HK_TZ = ZoneInfo("Asia/Hong_Kong")


class TickFlowHKProvider:
    """Optional no-key TickFlow daily-history adapter.

    This uses the public free service, not the separately registered paid API.
    The SDK dependency is optional so the core project remains installable
    without it.
    """

    name = "tickflow_free"

    def __init__(self, client=None) -> None:
        if client is None:
            try:
                from tickflow import TickFlow
            except ImportError as exc:
                raise RuntimeError(
                    "TickFlow SDK is not installed. Install with: "
                    "pip install -e '.[tickflow]'"
                ) from exc
            # Disable SDK retries so HTTP 429 is surfaced to our provider router.
            client = TickFlow(
                base_url="https://free-api.tickflow.org",
                timeout=30,
                max_retries=0,
            )
        self.client = client

    def close(self) -> None:
        self.client.close()

    def get_universe(self) -> pd.DataFrame:
        raise RuntimeError(
            "TickFlow is a fallback bar provider only; use the HKEX list for universe discovery."
        )

    def get_daily_bars(
        self,
        stock_code: str,
        start_date: date,
        end_date: date,
        adjustment: str = "",
    ) -> pd.DataFrame:
        if adjustment:
            raise ValueError("TickFlow adapter currently requests raw daily bars only")
        code = str(stock_code).strip().replace(".HK", "").replace("hk", "")
        if not code.isdigit() or not (1 <= len(code) <= 5):
            raise ValueError(f"Invalid HKEX stock code for TickFlow: {stock_code!r}")
        symbol = f"{code.zfill(5)}.HK"
        start_ms = int(datetime.combine(start_date, time.min, _HK_TZ).timestamp() * 1000)
        end_ms = int(datetime.combine(end_date, time.max, _HK_TZ).timestamp() * 1000)

        try:
            payload = self.client.klines.get(
                symbol,
                period="1d",
                count=10000,
                start_time=start_ms,
                end_time=end_ms,
                adjust="none",
                as_dataframe=False,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if any(marker in message.lower() for marker in ("429", "rate limit", "too many requests")):
                raise RateLimitError(f"TickFlow free service rate-limited {symbol}: {message}") from exc
            raise RuntimeError(f"TickFlow free daily history failed for {symbol}: {message}") from exc

        timestamps = payload.get("timestamp") or []
        if not timestamps:
            frame = pd.DataFrame(
                columns=["date", "open", "high", "low", "close", "volume", "amount"]
            )
            frame.attrs["provider_name"] = self.name
            return frame

        n = len(timestamps)
        values = {
            "date": [
                datetime.fromtimestamp(int(ts) / 1000, _HK_TZ).date()
                for ts in timestamps
            ],
        }
        for name in ("open", "high", "low", "close", "volume", "amount"):
            column = payload.get(name)
            if column is not None and len(column) == n:
                values[name] = column

        frame = pd.DataFrame(values)
        frame = frame[frame["date"].between(start_date, end_date, inclusive="both")]
        frame.attrs["provider_name"] = self.name
        return frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
