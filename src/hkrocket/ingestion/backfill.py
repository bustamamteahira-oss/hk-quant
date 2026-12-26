from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from ..calendar import DEFAULT_CAS_BUFFER_MINUTES, HKEXCalendar, get_hkex_calendar
from ..config import Settings, completed_hk_date, hong_kong_today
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
_HK_TZ = ZoneInfo("Asia/Hong_Kong")


def _to_date(value) -> date | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, date) and not isinstance(value, pd.Timestamp):
        return value
    return pd.Timestamp(value).date()


def _to_naive_utc_datetime(value) -> datetime | None:
    if value is None or pd.isna(value):
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        return ts.tz_convert(timezone.utc).to_pydatetime().replace(tzinfo=None)
    return ts.to_pydatetime()


def _req_end_written_after_close(
    req_end: date,
    updated_at_utc: datetime | None,
    *,
    calendar: HKEXCalendar | None = None,
) -> bool:
    """Return True if updated_at_utc is at or after req_end's XHKG close (+ CAS buffer).

    Uses authoritative ``exchange_calendars:XHKG`` session close times (half-days
    12:00 HKT -> 12:10 HKT, full days 16:00 HKT -> 16:10 HKT). Falls back to
    16:30 HKT only when ``req_end`` is outside the authoritative session set.
    """
    if updated_at_utc is None:
        return False
    cal = calendar if calendar is not None else get_hkex_calendar()
    if cal.is_authoritative_date(req_end) and cal.is_session(req_end, allow_approx=False):
        close_dt = cal.session_close_hkt(req_end, cas_buffer_minutes=DEFAULT_CAS_BUFFER_MINUTES)
    else:
        close_dt = datetime(req_end.year, req_end.month, req_end.day, 16, 30, tzinfo=_HK_TZ)
    close_utc = close_dt.astimezone(timezone.utc).replace(tzinfo=None)
    return updated_at_utc >= close_utc


def _provider_name(source: str) -> str:
    return provider_storage_name(source)


def backfill_bars(
    settings: Settings, source: str = "auto", start_date: date = date(2000, 1, 1),
    end_date: date | None = None, limit: int | None = None, include_unknown: bool = True,
    force: bool = False, retry_failed: bool = False,
    codes_file: str | Path | None = None,
    allow_unlisted: bool = False,
) -> dict[str, int]:
    """Backfill daily bars with resumable coverage checks.

    Note: ``requested_start_date`` / ``requested_end_date`` track the *requested*
    date range (capped at the latest completed XHKG session close + 10m CAS buffer),
    not a day-by-day completeness guarantee against silent partial provider responses.
    """
    source = normalize_source_name(source)
    end_date = end_date or hong_kong_today()
    cal = HKEXCalendar()
    if start_date < date(2007, 1, 2) and not cal.is_authoritative_range(start_date, start_date):
        LOG.info("Clamping start_date %s to XHKG authoritative start 2007-01-02", start_date)
        start_date = date(2007, 1, 2)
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

    sessions = cal.sessions_in_range(start_date, end_date, allow_approx=False)
    expected_first = sessions[0] if sessions else start_date
    expected_last = sessions[-1] if sessions else end_date
    completed_cap = completed_hk_date()

    counts = {"success": 0, "no_data": 0, "skipped": 0, "failed": 0, "rate_limited": 0, "rows": 0}
    progress: list[dict] = []
    provider = make_provider(source)
    adjustment_type = settings.adjustment or "raw"
    try:
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            ledger_ranges: dict[str, tuple[date, date]] = {}
            for r in store.conn.execute(
                "SELECT stock_code, MIN(trade_date), MAX(trade_date) "
                "FROM provider_daily_bars "
                "WHERE adjustment_type = ? AND (provider_name = ? OR logical_source = ?) "
                "GROUP BY stock_code",
                [adjustment_type, provider.name, provider.name],
            ).fetchall():
                lo = _to_date(r[1])
                hi = _to_date(r[2])
                if lo is not None and hi is not None:
                    ledger_ranges[str(r[0])] = (lo, hi)

            state_map: dict[
                str,
                tuple[str, date | None, date | None, date | None, date | None, datetime | None],
            ] = {
                str(r[0]): (
                    str(r[1]),
                    _to_date(r[2]),
                    _to_date(r[3]),
                    _to_date(r[4]),
                    _to_date(r[5]),
                    _to_naive_utc_datetime(r[6]),
                )
                for r in store.conn.execute(
                    "SELECT stock_code, status, first_date, last_date, "
                    "requested_start_date, requested_end_date, updated_at "
                    "FROM ingestion_state WHERE source = ? AND adjustment_type = ?",
                    [provider.name, adjustment_type],
                ).fetchall()
            }

            for index, code in enumerate(codes, start=1):
                state = state_map.get(code)
                status = state[0] if state is not None else None
                if not force and status == "success":
                    ledger_span = ledger_ranges.get(code)
                    if ledger_span is None:
                        LOG.warning(
                            "Legacy ingestion_state='success' for %s (%s/%s) is missing from "
                            "provider_daily_bars; refetching into immutable ledger.",
                            code,
                            provider.name,
                            adjustment_type,
                        )
                    else:
                        ledger_min, ledger_max = ledger_span
                        _, state_first, state_last, req_start, req_end, state_updated = state
                        if req_start is not None and req_end is not None:
                            covered = req_start <= expected_first and req_end >= expected_last
                            if covered and req_end >= expected_last and completed_cap >= expected_last:
                                if not _req_end_written_after_close(expected_last, state_updated, calendar=cal):
                                    covered = False
                        else:
                            # Legacy row without requested_start/end: require both ledger and
                            # ingestion_state bounds to cover the expected session span so expanded
                            # or disjoint pulls cannot be skipped silently.
                            covered = (
                                ledger_min <= expected_first
                                and ledger_max >= expected_last
                                and state_first is not None
                                and state_last is not None
                                and state_first <= expected_first
                                and state_last >= expected_last
                            )
                        if covered:
                            counts["skipped"] += 1
                            continue
                        LOG.warning(
                            "Existing %s (%s/%s) coverage ledger=[%s..%s] state=[%s..%s] "
                            "req=[%s..%s] updated_at=%s does not cover requested [%s..%s]; refetching.",
                            code,
                            provider.name,
                            adjustment_type,
                            ledger_min,
                            ledger_max,
                            state_first,
                            state_last,
                            req_start,
                            req_end,
                            state_updated,
                            expected_first,
                            expected_last,
                        )
                if not force and not retry_failed and status == "no_data":
                    _, _, _, req_start, req_end, state_updated = state
                    if (
                        req_start is not None
                        and req_end is not None
                        and req_start <= expected_first
                        and req_end >= expected_last
                        and (
                            completed_cap < expected_last
                            or _req_end_written_after_close(expected_last, state_updated, calendar=cal)
                        )
                    ):
                        counts["skipped"] += 1
                        continue
                if not force and not retry_failed and status in {"failed", "rate_limited"}:
                    counts["skipped"] += 1
                    continue
                try:
                    rows = fetch_and_store_one(
                        settings, source, code, start_date, end_date, settings.adjustment,
                        provider=provider, store=store,
                    )
                    if rows > 0:
                        existing_span = ledger_ranges.get(code)
                        if existing_span is None:
                            ledger_ranges[code] = (start_date, end_date)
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
            latest_map = store.latest_bar_dates_map(provider.name, adjustment_type)
            for index, code in enumerate(codes, start=1):
                latest = latest_map.get(code)
                start = max(start_floor, latest - timedelta(days=lookback_days)) if latest else start_floor
                try:
                    rows = fetch_and_store_one(
                        settings, source, code, start, today, settings.adjustment,
                        provider=provider, store=store,
                        version_on_raw_sha_change=False,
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
