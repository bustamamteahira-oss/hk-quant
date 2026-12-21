from __future__ import annotations

import logging
import random
import time
from datetime import datetime, timezone
from typing import Callable, TypeVar

import pandas as pd

from ..config import Settings, hong_kong_today
from ..normalization import normalize_bars, normalize_stock_code, normalize_universe
from ..providers.akshare_eastmoney import AkShareEastmoneyProvider
from ..providers.provider_369 import Provider369
from ..storage.duckdb_store import DuckDBStore

T = TypeVar("T")
LOG = logging.getLogger(__name__)


def make_provider(name: str):
    if name == "akshare":
        return AkShareEastmoneyProvider()
    if name in {"369", "provider_369"}:
        return Provider369()
    raise ValueError(f"Unknown provider: {name}")


def call_with_retries(function: Callable[[], T], max_retries: int, backoff_seconds: float, label: str) -> T:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return function()
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            delay = backoff_seconds * (2 ** attempt) + random.uniform(0, 0.3)
            LOG.warning("%s failed (%s); retry %s/%s in %.1fs", label, exc, attempt + 1, max_retries, delay)
            time.sleep(delay)
    raise RuntimeError(f"{label} failed after {max_retries + 1} attempts: {last_error}") from last_error


def sync_universe(settings: Settings, source: str = "akshare") -> pd.DataFrame:
    provider = make_provider(source)
    raw = call_with_retries(provider.get_universe, settings.max_retries, settings.retry_backoff_seconds, "get_universe")
    pulled_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_raw_frame(raw, f"{provider.name}/universe/universe_{pulled_at}.parquet")
        universe = normalize_universe(raw)
        store.save_universe(universe, hong_kong_today(), provider.name, settings.universe_mode)
    LOG.info("Universe synced: %s securities; classifications=%s", len(universe), universe.instrument_type.value_counts().to_dict())
    return universe


def fetch_and_store_one(
    settings: Settings, provider_name: str, stock_code: str, start_date, end_date, adjustment: str = ""
) -> int:
    provider = make_provider(provider_name)
    code = normalize_stock_code(stock_code)
    raw = call_with_retries(
        lambda: provider.get_daily_bars(code, start_date, end_date, adjustment),
        settings.max_retries, settings.retry_backoff_seconds, f"get_daily_bars({code})",
    )
    if not isinstance(raw, pd.DataFrame):
        raw = pd.DataFrame(raw)
    if raw.empty:
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            store.set_ingestion_state(code, provider.name, "no_data", rows=0)
        return 0
    pulled_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_raw_frame(raw, f"{provider.name}/bars/{code}_{pulled_at}.parquet")
        bars = normalize_bars(raw, code)
        inserted = store.save_bars(bars, provider.name, adjustment or "raw")
        store.set_ingestion_state(
            code, provider.name, "success", rows=inserted,
            first_date=bars.trade_date.min() if not bars.empty else None,
            last_date=bars.trade_date.max() if not bars.empty else None,
        )
    return inserted
