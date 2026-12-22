from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..config import Settings, hong_kong_today
from ..providers.base import ProviderChainError, RateLimitError
from ..storage.duckdb_store import DuckDBStore
from .common import (
    close_provider,
    fetch_and_store_one,
    make_provider,
    normalize_source_name,
    provider_storage_name,
    sync_universe,
)
from .validation import read_codes_file, validate_candidate_codes

LOG = logging.getLogger(__name__)


def _provider_name(source: str) -> str:
    return provider_storage_name(source)


def backfill_bars(
    settings: Settings, source: str = "auto", start_date: date = date(2000, 1, 1),
    end_date: date | None = None, limit: int | None = None, include_unknown: bool = True,
    force: bool = False, retry_failed: bool = False,
    codes_file: str | Path | None = None,
    allow_unlisted: bool = False,
) -> dict[str, int]:
    source = normalize_source_name(source)
    end_date = end_date or hong_kong_today()
    if codes_file is not None and limit is not None:
        raise ValueError("--limit cannot be combined with --codes-file")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        if codes_file is not None:
            codes = validate_candidate_codes(
                store, read_codes_file(codes_file), allow_unlisted=allow_unlisted
            )
        else:
            codes = store.get_universe(include_unknown=include_unknown)
    if not codes and codes_file is None:
        sync_universe(settings, source)
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            codes = store.get_universe(include_unknown=include_unknown)
    if limit is not None:
        codes = codes[:limit]

    counts = {"success": 0, "no_data": 0, "skipped": 0, "failed": 0, "rate_limited": 0, "rows": 0}
    progress: list[dict] = []
    provider = make_provider(source)
    adjustment_type = settings.adjustment or "raw"
    try:
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            ledger_codes = {
                str(r[0])
                for r in store.conn.execute(
                    "SELECT DISTINCT stock_code FROM provider_daily_bars "
                    "WHERE adjustment_type = ? AND (provider_name = ? OR logical_source = ?)",
                    [adjustment_type, provider.name, provider.name],
                ).fetchall()
            }
            for index, code in enumerate(codes, start=1):
                status = store.get_ingestion_status(code, provider.name, adjustment_type)
                if not force and status == "success":
                    if code in ledger_codes:
                        counts["skipped"] += 1
                        continue
                    LOG.warning(
                        "Legacy ingestion_state='success' for %s (%s/%s) is missing from "
                        "provider_daily_bars; refetching into immutable ledger.",
                        code,
                        provider.name,
                        adjustment_type,
                    )
                if not retry_failed and status in {"failed", "rate_limited"}:
                    counts["skipped"] += 1
                    continue
                try:
                    rows = fetch_and_store_one(
                        settings, source, code, start_date, end_date, settings.adjustment,
                        provider=provider, store=store,
                    )
                    if rows > 0:
                        ledger_codes.add(code)
                    counts["success" if rows else "no_data"] += 1
                    counts["rows"] += rows
                    progress.append({
                        "stock_code": code, "status": "success" if rows else "no_data",
                        "rows": rows, "error": "",
                    })
                except ProviderChainError as exc:
                    counts["failed"] += 1
                    store.set_ingestion_state(
                        code, provider.name, "failed", last_error=str(exc),
                        adjustment_type=adjustment_type,
                    )
                    progress.append({
                        "stock_code": code, "status": "provider_chain_failed",
                        "rows": 0, "error": str(exc),
                    })
                    if getattr(exc, "all_disabled", False):
                        LOG.error(
                            "Backfill paused because all configured data providers are disabled on %s: %s",
                            code,
                            exc,
                        )
                        break
                    LOG.warning(
                        "All providers failed for single security %s; continuing batch: %s",
                        code,
                        exc,
                    )
                except RateLimitError as exc:
                    LOG.error("Backfill paused after provider throttling on %s: %s", code, exc)
                    counts["rate_limited"] += 1
                    store.set_ingestion_state(
                        code, provider.name, "rate_limited", last_error=str(exc),
                        adjustment_type=adjustment_type,
                    )
                    progress.append({
                        "stock_code": code, "status": "rate_limited", "rows": 0, "error": str(exc)
                    })
                    break
                except Exception as exc:
                    LOG.exception("Backfill failed for %s", code)
                    counts["failed"] += 1
                    progress.append({"stock_code": code, "status": "failed", "rows": 0, "error": str(exc)})
                    store.set_ingestion_state(
                        code, provider.name, "failed", last_error=str(exc),
                        adjustment_type=adjustment_type,
                    )
                if (index % 100 == 0 or index == len(codes)) and progress:
                    settings.reports_dir.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(progress).to_csv(
                        settings.reports_dir / f"backfill_progress_{index:06d}.csv", index=False
                    )
                    LOG.info("Backfill %s/%s: %s", index, len(codes), counts)
                    progress.clear()
                if source != "stooq" and settings.request_interval_seconds > 0:
                    provider_interval = float(getattr(provider, "request_interval_seconds", 0.0) or 0.0)
                    extra_sleep = max(0.0, settings.request_interval_seconds - provider_interval)
                    if extra_sleep > 0:
                        time.sleep(extra_sleep)

            if progress:
                settings.reports_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(progress).to_csv(
                    settings.reports_dir / "backfill_progress_paused.csv", index=False
                )
                LOG.info("Saved progress before pause: %s", counts)
    finally:
        close_provider(provider)
    return counts


def update_daily(settings: Settings, source: str = "auto", lookback_days: int = 10) -> dict[str, int]:
    source = normalize_source_name(source)
    sync_universe(settings, source)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        codes = store.get_universe(include_unknown=True)
    today = hong_kong_today()
    adjustment_type = settings.adjustment or "raw"
    start_floor = date.fromisoformat(settings.default_start_date)
    counts = {"success": 0, "no_data": 0, "failed": 0, "rate_limited": 0, "rows": 0}
    provider = make_provider(source)
    try:
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            for index, code in enumerate(codes, start=1):
                latest = store.latest_bar_date(code, provider.name, adjustment_type)
                start = max(start_floor, latest - timedelta(days=lookback_days)) if latest else start_floor
                try:
                    rows = fetch_and_store_one(
                        settings, source, code, start, today, settings.adjustment,
                        provider=provider, store=store,
                    )
                    counts["success" if rows else "no_data"] += 1
                    counts["rows"] += rows
                except ProviderChainError as exc:
                    counts["failed"] += 1
                    store.set_ingestion_state(
                        code, provider.name, "failed", last_error=str(exc),
                        adjustment_type=adjustment_type,
                    )
                    if getattr(exc, "all_disabled", False):
                        LOG.error(
                            "Daily update paused because all configured data providers are disabled on %s: %s",
                            code,
                            exc,
                        )
                        break
                    LOG.warning(
                        "All providers failed for single security %s during daily update; continuing: %s",
                        code,
                        exc,
                    )
                except RateLimitError as exc:
                    LOG.error("Daily update paused after provider throttling on %s: %s", code, exc)
                    counts["rate_limited"] += 1
                    store.set_ingestion_state(
                        code, provider.name, "rate_limited", last_error=str(exc),
                        adjustment_type=adjustment_type,
                    )
                    break
                except Exception as exc:
                    LOG.exception("Daily update failed for %s", code)
                    counts["failed"] += 1
                    store.set_ingestion_state(
                        code, provider.name, "failed", last_error=str(exc),
                        adjustment_type=adjustment_type,
                    )
                if source != "stooq" and settings.request_interval_seconds > 0:
                    provider_interval = float(getattr(provider, "request_interval_seconds", 0.0) or 0.0)
                    extra_sleep = max(0.0, settings.request_interval_seconds - provider_interval)
                    if extra_sleep > 0:
                        time.sleep(extra_sleep)
                if index % 100 == 0:
                    LOG.info("Daily update %s/%s: %s", index, len(codes), counts)
    finally:
        close_provider(provider)
    return counts
