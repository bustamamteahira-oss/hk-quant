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
from ..providers.akshare_sina import AkShareSinaProvider
from ..providers.base import ProviderChainError, RateLimitError, is_rate_limited_error
from ..providers.fallback import AutoFallbackProvider
from ..providers.hkex_securities_list import HKEXSecuritiesListProvider
from ..providers.provider_369 import Provider369
from ..providers.stooq_archive import StooqArchiveProvider
from ..providers.tencent_hk import TencentHKProvider
from ..providers.tickflow_hk import TickFlowHKProvider
from ..providers.yahoo_hk import YahooFinanceProvider
from ..storage.duckdb_store import DuckDBStore

T = TypeVar("T")
LOG = logging.getLogger(__name__)


def normalize_source_name(name: str) -> str:
    value = str(name).strip().lower()
    if value in {"auto", "hk_auto"}:
        return "auto"
    if value in {"tencent", "tencent_finance"}:
        return "tencent"
    if value in {"yahoo", "yahoo_finance"}:
        return "yahoo"
    if value in {"tickflow", "tickflow_free"}:
        return "tickflow"
    if value in {"sina", "akshare_sina"}:
        return "sina"
    if value in {"akshare", "akshare_eastmoney", "eastmoney"}:
        return "eastmoney"
    if value in {"369", "provider_369"}:
        return "369"
    if value in {"stooq", "stooq_archive"}:
        return "stooq"
    if value == "canonical":
        return "canonical"
    raise ValueError(f"Unknown data source: {name}")


def provider_storage_name(name: str) -> str:
    return {
        "auto": "hk_auto",
        "tencent": "tencent_finance",
        "yahoo": "yahoo_finance",
        "sina": "akshare_sina",
        "eastmoney": "akshare_eastmoney",
        "tickflow": "tickflow_free",
        "369": "provider_369",
        "stooq": "stooq_archive",
        "canonical": "canonical",
    }[normalize_source_name(name)]


def make_provider(name: str):
    canonical = normalize_source_name(name)
    if canonical == "auto":
        return AutoFallbackProvider()
    if canonical == "tencent":
        return TencentHKProvider()
    if canonical == "yahoo":
        return YahooFinanceProvider()
    if canonical == "tickflow":
        return TickFlowHKProvider()
    if canonical == "sina":
        return AkShareSinaProvider()
    if canonical == "eastmoney":
        return AkShareEastmoneyProvider()
    if canonical == "stooq":
        return StooqArchiveProvider()
    if canonical == "canonical":
        raise ValueError(
            "'canonical' is a reconciled storage dataset, not a network provider. "
            "Run 'hkrocket reconcile-bars --build-canonical' to build it."
        )
    return Provider369()


def make_universe_provider(name: str):
    canonical = normalize_source_name(name)
    if canonical == "stooq":
        # The local Stooq archive can be used to reconstruct a file-based universe.
        return StooqArchiveProvider()
    # For every live source, the official workbook is the authoritative current list.
    return HKEXSecuritiesListProvider()


def close_provider(provider) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        close()


_is_rate_limited = is_rate_limited_error


def call_with_retries(
    function: Callable[[], T], max_retries: int, backoff_seconds: float, label: str
) -> T:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return function()
        except Exception as exc:
            if isinstance(exc, (RateLimitError, ProviderChainError, ValueError, KeyError, TypeError)):
                raise
            if _is_rate_limited(exc):
                LOG.error("%s hit a provider rate limit; stopping retries immediately: %s", label, exc)
                raise RateLimitError(
                    f"{label} was rate-limited. No further requests were sent to this provider; "
                    "wait for the provider cooldown before retrying."
                ) from exc
            last_error = exc
            if attempt >= max_retries:
                break
            delay = backoff_seconds * (2 ** attempt) + random.uniform(0, 0.3)
            LOG.warning(
                "%s failed (%s); retry %s/%s in %.1fs",
                label, exc, attempt + 1, max_retries, delay,
            )
            time.sleep(delay)
    raise RuntimeError(f"{label} failed after {max_retries + 1} attempts: {last_error}") from last_error


def sync_universe(settings: Settings, source: str = "auto") -> pd.DataFrame:
    source = normalize_source_name(source)
    provider = make_universe_provider(source)
    try:
        try:
            raw = call_with_retries(
                provider.get_universe, settings.max_retries, settings.retry_backoff_seconds,
                f"get_universe({provider.name})",
            )
        except RateLimitError as exc:
            LOG.warning(
                "Official HKEX securities workbook was throttled; switching to Sina's independent current list: %s",
                exc,
            )
            close_provider(provider)
            provider = AkShareSinaProvider()
            raw = call_with_retries(
                provider.get_universe, settings.max_retries, settings.retry_backoff_seconds,
                f"get_universe({provider.name})",
            )
        except Exception as exc:
            if source == "stooq":
                raise
            LOG.warning(
                "Official HKEX securities workbook unavailable; falling back to Sina's current list: %s",
                exc,
            )
            close_provider(provider)
            provider = AkShareSinaProvider()
            raw = call_with_retries(
                provider.get_universe, settings.max_retries, settings.retry_backoff_seconds,
                f"get_universe({provider.name})",
            )

        pulled_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            store.save_raw_frame(raw, f"{provider.name}/universe/universe_{pulled_at}.parquet")
            universe = normalize_universe(raw)
            store.save_universe(
                universe, hong_kong_today(), provider.name, settings.universe_mode
            )
        LOG.info(
            "Universe synced from %s: %s securities; classifications=%s",
            provider.name, len(universe), universe.instrument_type.value_counts().to_dict(),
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
    *,
    version_on_raw_sha_change: bool = True,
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
        response_attrs = dict(getattr(raw, "attrs", {}))
        if not isinstance(raw, pd.DataFrame):
            raw = pd.DataFrame(raw)
        raw.attrs.update(response_attrs)
        provider_used = str(raw.attrs.get("provider_name", provider.name))
        pulled_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        # Archive untouched raw JSON payload(s) whenever a provider supplies them.
        raw_file_path: str | None = None
        raw_payloads = raw.attrs.get("raw_payloads")
        raw_payload = raw.attrs.get("raw_payload")
        if raw_payloads:
            raw_file_path = store.save_raw_json(
                {"stock_code": code, "provider": provider_used, "segments": raw_payloads},
                f"{provider_used}/raw_json/{code}_{pulled_at}.json",
            )
        elif raw_payload is not None:
            raw_file_path = store.save_raw_json(
                raw_payload,
                f"{provider_used}/raw_json/{code}_{pulled_at}.json",
            )

        corporate_actions = raw.attrs.get("corporate_actions") or []
        if corporate_actions:
            store.save_corporate_actions(pd.DataFrame(corporate_actions))

        from ..config import completed_hk_date

        max_complete = completed_hk_date()
        req_end = min(end_date, max_complete)
        if start_date <= req_end:
            req_start_val, req_end_val = start_date, req_end
        else:
            req_start_val, req_end_val = None, None

        if raw.empty:
            if req_start_val is not None:
                store.set_ingestion_state(
                    code, provider.name, "no_data", rows=0, adjustment_type=adjustment_type,
                    requested_start_date=req_start_val, requested_end_date=req_end_val,
                )
            return 0

        parquet_path = store.save_raw_frame(
            raw,
            f"{provider_used}/bars/{code}_{pulled_at}.parquet",
        )
        raw_file_path = raw_file_path or parquet_path

        bars = normalize_bars(raw, code)
        if not bars.empty:
            bars = bars[bars["trade_date"] <= req_end].copy()
        if bars.empty:
            if req_start_val is not None:
                store.set_ingestion_state(
                    code, provider.name, "no_data", rows=0, adjustment_type=adjustment_type,
                    requested_start_date=req_start_val, requested_end_date=req_end_val,
                )
            return 0
        if "adj_close" in raw.columns:
            adj_map = pd.DataFrame({
                "trade_date": pd.to_datetime(raw.get("date", raw.get("trade_date")), errors="coerce").dt.date,
                "adj_close": pd.to_numeric(raw["adj_close"], errors="coerce"),
            }).dropna(subset=["trade_date"]).drop_duplicates("trade_date", keep="last")
            bars = bars.merge(adj_map, on="trade_date", how="left")
        raw_ccy = raw.attrs.get("currency") or store.get_security_currency(code)
        currency = None if raw_ccy is None or pd.isna(raw_ccy) else (str(raw_ccy).strip().upper() or None)
        inserted = store.save_bars(
            bars,
            provider.name,
            adjustment_type,
            provider_used=provider_used,
            currency=currency,
            raw_file_path=raw_file_path,
            version_on_raw_sha_change=version_on_raw_sha_change,
        )
        store.set_ingestion_state(
            code, provider.name, "success", rows=inserted,
            first_date=bars.trade_date.min(),
            last_date=bars.trade_date.max(),
            last_error=None,
            adjustment_type=adjustment_type,
            requested_start_date=req_start_val,
            requested_end_date=req_end_val,
        )
        return inserted
    finally:
        if owns_store:
            store.close()
        if owns_provider:
            close_provider(provider)
