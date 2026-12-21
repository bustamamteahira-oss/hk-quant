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


def normalize_source_name(name: str) -> str:
    value = str(name).strip().lower()
    if value in {"akshare", "akshare_eastmoney", "eastmoney"}:
        return "akshare"
    if value in {"369", "provider_369"}:
        return "369"
    raise ValueError(f"Unknown data source: {name}")


def provider_storage_name(name: str) -> str:
    return "akshare_eastmoney" if normalize_source_name(name) == "akshare" else "provider_369"


def make_provider(name: str):
    canonical = normalize_source_name(name)
    if canonical == "akshare":
        return AkShareEastmoneyProvider()
    return Provider369()


def close_provider(provider) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        close()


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
    try:
        raw = call_with_retries(
            provider.get_universe, settings.max_retries, settings.retry_backoff_seconds, "get_universe"
        )
        pulled_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            store.save_raw_frame(raw, f"{provider.name}/universe/universe_{pulled_at}.parquet")
            universe = normalize_universe(raw)
            store.save_universe(universe, hong_kong_today(), provider.name, settings.universe_mode)
        LOG.info(
            "Universe synced: %s securities; classifications=%s",
            len(universe), universe.instrument_type.value_counts().to_dict(),
        )
        return universe
    finally:
        close_provider(provider)


def fetch_and_store_one(
    settings: Settings,
    source: str,
    stock_code: str,
    start_date,
    end_date,
    adjustment: str = "",
    provider=None,
    store: DuckDBStore | None = None,
) -> int:
    """Fetch one security. Callers may inject shared provider/store for batch efficiency."""
    owns_provider = provider is None
    provider = provider or make_provider(source)
    code = normalize_stock_code(stock_code)
    owns_store = store is None
    if owns_store:
        store = DuckDBStore(settings.db_path, settings.raw_dir)
    adjustment_type = adjustment or "raw"
    try:
        raw = call_with_retries(
            lambda: provider.get_daily_bars(code, start_date, end_date, adjustment),
            settings.max_retries, settings.retry_backoff_seconds, f"get_daily_bars({code})",
        )
        if not isinstance(raw, pd.DataFrame):
            raw = pd.DataFrame(raw)
        if raw.empty:
            store.set_ingestion_state(
                code, provider.name, "no_data", rows=0, adjustment_type=adjustment_type
            )
            return 0

        pulled_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        store.save_raw_frame(raw, f"{provider.name}/bars/{code}_{pulled_at}.parquet")
        bars = normalize_bars(raw, code)
        if bars.empty:
            store.set_ingestion_state(
                code, provider.name, "no_data", rows=0, adjustment_type=adjustment_type
            )
            return 0
        inserted = store.save_bars(bars, provider.name, adjustment_type)
        store.set_ingestion_state(
            code, provider.name, "success", rows=inserted,
            first_date=bars.trade_date.min(),
            last_date=bars.trade_date.max(),
            last_error=None,
            adjustment_type=adjustment_type,
        )
        return inserted
    finally:
        if owns_store:
            store.close()
        if owns_provider:
            close_provider(provider)
