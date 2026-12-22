from __future__ import annotations

from datetime import date
from typing import Protocol

import pandas as pd


RATE_LIMIT_MARKERS = (
    "rate limit",
    "ratelimit",
    "too many requests",
    "429",
    "403 forbidden",
    "频率限制",
    "访问频率",
    "请求过多",
    "临时限流",
    "被限流",
    "被封",
)


def is_rate_limited_error(exc: Exception) -> bool:
    """Return True when an exception indicates throttling or anti-bot blocking."""
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in message for marker in RATE_LIMIT_MARKERS)


class RateLimitError(RuntimeError):
    """Raised when a market-data source indicates throttling or anti-bot blocking."""


class ProviderChainError(RuntimeError):
    """Raised when all configured data providers fail for a request."""

    def __init__(self, message: str, *, all_disabled: bool = False) -> None:
        super().__init__(message)
        self.all_disabled = all_disabled


class MarketDataProvider(Protocol):
    name: str

    def get_universe(self) -> pd.DataFrame: ...
    def get_daily_bars(self, stock_code: str, start_date: date, end_date: date, adjustment: str = "") -> pd.DataFrame: ...
