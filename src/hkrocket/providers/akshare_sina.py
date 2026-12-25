from __future__ import annotations

from datetime import date

import pandas as pd

from ..normalization import normalize_stock_code
from .base import normalize_provider_adjustment


class AkShareSinaProvider:
    """AKShare adapter for Sina's independent Hong Kong history endpoints."""

    name = "akshare_sina"

    def __init__(self) -> None:
        try:
            import akshare as ak
        except ImportError as exc:
            raise RuntimeError("AKShare is not installed. Run: pip install -e .") from exc
        self.ak = ak

    def get_universe(self) -> pd.DataFrame:
        return self.ak.stock_hk_spot_sina()

    def get_daily_bars(
        self, stock_code: str, start_date: date, end_date: date, adjustment: str = ""
    ) -> pd.DataFrame:
        _, wire_adj = normalize_provider_adjustment(adjustment)
        frame = self.ak.stock_hk_hist_sina(
            symbol=normalize_stock_code(stock_code),
            period="daily",
            adjust=wire_adj,
        )
        if frame is None or frame.empty:
            return pd.DataFrame()
        result = pd.DataFrame(frame).copy()
        date_column = next(
            (
                column
                for column in result.columns
                if str(column).strip().lower() in {"date", "日期", "trade_date", "datetime"}
            ),
            None,
        )
        if date_column is None:
            raise ValueError(
                f"Sina history response has no date column: {list(result.columns)}"
            )
        parsed_dates = pd.to_datetime(result[date_column], errors="coerce").dt.date
        mask = parsed_dates.ge(start_date) & parsed_dates.le(end_date)
        result = result.loc[mask].copy()
        result[date_column] = parsed_dates.loc[mask]
        return result.reset_index(drop=True)
