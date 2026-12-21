from __future__ import annotations

from datetime import date
from typing import Protocol

import pandas as pd


class RateLimitError(RuntimeError):
    """Raised when a market-data source indicates throttling or anti-bot blocking."""


class ProviderChainError(RuntimeError):
    """Raised when all configured data providers fail for a request."""


class MarketDataProvider(Protocol):
    name: str

    def get_universe(self) -> pd.DataFrame: ...
    def get_daily_bars(self, stock_code: str, start_date: date, end_date: date, adjustment: str = "") -> pd.DataFrame: ...
