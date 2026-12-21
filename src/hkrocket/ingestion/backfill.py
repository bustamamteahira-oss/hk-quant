from __future__ import annotations

import logging
import time
from datetime import date, timedelta

import pandas as pd

from ..config import Settings, hong_kong_today
from ..storage.duckdb_store import DuckDBStore
from .common import fetch_and_store_one, sync_universe

LOG = logging.getLogger(__name__)


def _provider_name(source: str) -> str:
    return "akshare_eastmoney" if source == "akshare" else "provider_369"


def backfill_bars(
    settings: Settings, source: str = "akshare", start_date: date = date(2000, 1, 1),
    end_date: date | None = None, limit: int | None = None, include_unknown: bool = True,
    force: bool = False, retry_failed: bool = False,
) -> dict[str, int]:
    end_date = end_date or hong_kong_today()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        codes = store.get_universe(include_unknown=include_unknown)
    if not codes:
        sync_universe(settings, source)
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            codes = store.get_universe(include_unknown=include_unknown)
    if limit is not None:
        codes = codes[:limit]

    counts = {"success": 0, "no_data": 0, "skipped": 0, "failed": 0, "rows": 0}
    progress: list[dict] = []
    for index, code in enumerate(codes, start=1):
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            status = store.get_ingestion_status(code, _provider_name(source))
        if not force and status == "success":
            counts["skipped"] += 1
            continue
        if not retry_failed and status == "failed":
            counts["skipped"] += 1
            continue
        try:
            rows = fetch_and_store_one(settings, source, code, start_date, end_date, settings.adjustment)
            counts["success" if rows else "no_data"] += 1
            counts["rows"] += rows
            progress.append({"stock_code": code, "status": "success" if rows else "no_data", "rows": rows, "error": ""})
        except Exception as exc:
            LOG.exception("Backfill failed for %s", code)
            counts["failed"] += 1
            progress.append({"stock_code": code, "status": "failed", "rows": 0, "error": str(exc)})
            with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                store.set_ingestion_state(code, _provider_name(source), "failed", last_error=str(exc))
        if index % 100 == 0 or index == len(codes):
            settings.reports_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(progress).to_csv(settings.reports_dir / f"backfill_progress_{index:06d}.csv", index=False)
            LOG.info("Backfill %s/%s: %s", index, len(codes), counts)
            progress.clear()
        time.sleep(settings.request_interval_seconds)
    return counts


def update_daily(settings: Settings, source: str = "akshare", lookback_days: int = 10) -> dict[str, int]:
    sync_universe(settings, source)
    provider_name = _provider_name(source)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        codes = store.get_universe(include_unknown=True)
    today = hong_kong_today()
    counts = {"success": 0, "no_data": 0, "failed": 0, "rows": 0}
    for index, code in enumerate(codes, start=1):
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            latest = store.latest_bar_date(code, provider_name)
        start = max(date(2000, 1, 1), latest - timedelta(days=lookback_days)) if latest else date(2000, 1, 1)
        try:
            rows = fetch_and_store_one(settings, source, code, start, today, settings.adjustment)
            counts["success" if rows else "no_data"] += 1
            counts["rows"] += rows
        except Exception as exc:
            LOG.exception("Daily update failed for %s", code)
            counts["failed"] += 1
            with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                store.set_ingestion_state(code, provider_name, "failed", last_error=str(exc))
        time.sleep(settings.request_interval_seconds)
        if index % 100 == 0:
            LOG.info("Daily update %s/%s: %s", index, len(codes), counts)
    return counts
