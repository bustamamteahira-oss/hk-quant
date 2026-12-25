from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd

from ..normalization import normalize_stock_code
from .base import normalize_provider_adjustment


class StooqArchiveProvider:
    """Read a user-downloaded Stooq HKEX daily archive; no network calls are made."""

    name = "stooq_archive"

    def __init__(self, archive_dir: str | Path | None = None) -> None:
        configured = archive_dir or os.getenv("HKROCKET_STOOQ_DIR", "data/stooq_hk/raw")
        self.archive_dir = Path(configured)
        self._files: dict[str, Path] | None = None

    def _file_index(self) -> dict[str, Path]:
        if self._files is None:
            files: dict[str, Path] = {}
            for path in self.archive_dir.rglob("*.hk.txt"):
                stem = path.name[:-7]
                if stem.isdigit():
                    try:
                        files[normalize_stock_code(stem)] = path
                    except ValueError:
                        continue
            self._files = files
        return self._files

    def get_universe(self) -> pd.DataFrame:
        files = self._file_index()
        if not files:
            raise FileNotFoundError(
                f"No Stooq HKEX *.hk.txt files found under {self.archive_dir}. "
                "Download the Hong Kong daily archive and put only the HKEX stocks subtree there."
            )
        codes = sorted(files)
        return pd.DataFrame({"代码": codes, "名称": codes})

    def get_daily_bars(
        self, stock_code: str, start_date: date, end_date: date, adjustment: str = ""
    ) -> pd.DataFrame:
        _, wire_adj = normalize_provider_adjustment(adjustment)
        if wire_adj:
            raise ValueError("Stooq archive provides raw/unadjusted prices only")
        path = self._file_index().get(normalize_stock_code(stock_code))
        if path is None:
            return pd.DataFrame()

        frame = pd.read_csv(path)
        frame.columns = [
            str(column).strip().strip("<>").strip().lower()
            for column in frame.columns
        ]
        required = {"date", "open", "high", "low", "close", "vol"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Stooq file {path.name} is missing columns: {sorted(missing)}")
        result = pd.DataFrame(
            {
                "date": pd.to_datetime(frame["date"].astype(str), errors="coerce").dt.date,
                "open": pd.to_numeric(frame["open"], errors="coerce"),
                "high": pd.to_numeric(frame["high"], errors="coerce"),
                "low": pd.to_numeric(frame["low"], errors="coerce"),
                "close": pd.to_numeric(frame["close"], errors="coerce"),
                "volume": pd.to_numeric(frame["vol"], errors="coerce"),
            }
        ).dropna(subset=["date", "open", "high", "low", "close", "volume"])
        result = result[result["date"].between(start_date, end_date, inclusive="both")]
        return result.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
