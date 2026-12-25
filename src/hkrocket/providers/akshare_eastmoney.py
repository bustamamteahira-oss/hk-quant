from __future__ import annotations

from datetime import date

import pandas as pd

from ..normalization import normalize_stock_code
from .base import normalize_provider_adjustment


class AkShareEastmoneyProvider:
    """AKShare wrapper for Eastmoney Hong Kong spot and daily history endpoints."""

    name = "akshare_eastmoney"

    def __init__(self) -> None:
        try:
            import akshare as ak
        except ImportError as exc:
            raise RuntimeError("AKShare is not installed. Run: pip install -e .") from exc
        self.ak = ak

    def get_universe(self) -> pd.DataFrame:
        return self.ak.stock_hk_spot_em()

    def get_daily_bars(self, stock_code: str, start_date: date, end_date: date, adjustment: str = "") -> pd.DataFrame:
        _, wire_adj = normalize_provider_adjustment(adjustment)
        return self.ak.stock_hk_hist_em(
            symbol=normalize_stock_code(stock_code),
            period="daily",
            start_date=start_date.strftime("%Y%m%d"),
            end_date=end_date.strftime("%Y%m%d"),
            adjust=wire_adj,
        )
