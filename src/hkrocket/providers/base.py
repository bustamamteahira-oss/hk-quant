from __future__ import annotations

import re
from datetime import date
from typing import Protocol

import pandas as pd


RATE_LIMIT_MARKERS = (
    "rate limit",
    "ratelimit",
    "too many requests",
    "403 forbidden",
    "频率限制",
    "访问频率",
    "请求过多",
    "临时限流",
    "被限流",
    "被封",
)

_RATE_LIMIT_429_RE = re.compile(
    r"(?:\bhttp[/\s\d.]*|\bstatus(?:\s+code)?[\s:=]*|\berror[\s:=]*)429\b",
    re.IGNORECASE,
)


def is_rate_limited_error(exc: Exception) -> bool:
    """Return True when an exception indicates throttling or anti-bot blocking."""
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in message for marker in RATE_LIMIT_MARKERS) or bool(_RATE_LIMIT_429_RE.search(message))


def normalize_provider_adjustment(adjustment: str | None) -> tuple[str, str]:
    """Return ``(storage_adjustment, provider_wire_adjustment)`` for raw/empty aliases."""
    norm = (adjustment or "").strip().lower()
    if norm in ("", "raw"):
        return "raw", ""
    return norm, norm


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
