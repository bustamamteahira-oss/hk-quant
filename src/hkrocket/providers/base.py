from __future__ import annotations

from datetime import date
from typing import Protocol

import pandas as pd


class MarketDataProvider(Protocol):
    name: str

    def get_universe(self) -> pd.DataFrame: ...
    def get_daily_bars(self, stock_code: str, start_date: date, end_date: date, adjustment: str = "") -> pd.DataFrame: ...
