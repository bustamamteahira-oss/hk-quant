from __future__ import annotations

import logging

import pandas as pd

from .akshare_eastmoney import AkShareEastmoneyProvider
from .akshare_sina import AkShareSinaProvider
from .base import ProviderChainError, RateLimitError
from .provider_369 import Provider369
from .stooq_archive import StooqArchiveProvider
from .tencent_hk import TencentHKProvider
from .tickflow_hk import TickFlowHKProvider
from ..normalization import invalid_ohlc_mask, normalize_bars

LOG = logging.getLogger(__name__)

_SOURCE_FACTORIES = {
    "tencent": TencentHKProvider,
    "sina": AkShareSinaProvider,
    "eastmoney": AkShareEastmoneyProvider,
    "tickflow": TickFlowHKProvider,
    "stooq": StooqArchiveProvider,
    "369": Provider369,
}


def _is_rate_limited(exc: Exception) -> bool:
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in message
        for marker in (
            "429",
            "403 forbidden",
            "rate limit",
            "too many requests",
            "频率限制",
            "访问频率",
            "请求过多",
            "被限流",
            "被封",
        )
    )


class AutoFallbackProvider:
    """One logical raw-price dataset backed by ordered, independently circuit-broken sources.

    Provider provenance is returned in DataFrame.attrs['provider_name'] and
    persisted separately from the logical dataset name, so a source switch does
    not mix records silently or fragment the research dataset.
    """

    name = "hk_auto"
    # Continue past OHLCV-only results so amount-complete sources can be preferred.
    order = ("tencent", "sina", "eastmoney", "tickflow")

    def __init__(self) -> None:
        self._instances = {}
        self._disabled: dict[str, str] = {}
        self._consecutive_errors: dict[str, int] = {}

    def _get_provider(self, key: str):
        if key in self._instances:
            return self._instances[key]
        provider = _SOURCE_FACTORIES[key]()
        self._instances[key] = provider
        return provider

    def get_universe(self) -> pd.DataFrame:
        raise RuntimeError(
            "AutoFallbackProvider uses the separate official HKEX securities-list provider "
            "for universe discovery."
        )

    def get_daily_bars(self, stock_code, start_date, end_date, adjustment=""):
        if len(self._disabled) >= len(self.order):
            summary = " | ".join(f"{key}: {value}" for key, value in self._disabled.items())
            if any("rate-limited" in reason for reason in self._disabled.values()):
                raise RateLimitError(f"All auto data providers are disabled for this run: {summary}")
            raise ProviderChainError(f"All auto data providers are disabled for this run: {summary}")
        failures: list[str] = []
        first_usable_without_amount = None
        saw_rate_limit = False
        saw_nonempty_error = False
        for key in self.order:
            if key in self._disabled:
                continue
            try:
                provider = self._get_provider(key)
                frame = provider.get_daily_bars(
                    stock_code, start_date, end_date, adjustment
                )
                if frame is None or frame.empty:
                    failures.append(f"{key}: no_data")
                    continue
                attrs = dict(getattr(frame, "attrs", {}))
                frame = pd.DataFrame(frame).copy()
                frame.attrs.update(attrs)
                frame.attrs["provider_name"] = provider.name
                self._consecutive_errors[key] = 0

                # Validate normalized OHLC before considering amount completeness.
                normalized = normalize_bars(frame, stock_code)
                if normalized.empty:
                    saw_nonempty_error = True
                    failures.append(f"{key}: response contains no normalizable OHLC rows")
                    LOG.warning(
                        "Auto data route rejected %s for %s: no normalizable OHLC rows",
                        provider.name,
                        stock_code,
                    )
                    continue
                invalid_mask = invalid_ohlc_mask(normalized)
                invalid_count = int(invalid_mask.sum())
                if invalid_count:
                    saw_nonempty_error = True
                    invalid_dates = (
                        normalized.loc[invalid_mask, "trade_date"]
                        .astype(str)
                        .head(5)
                        .tolist()
                    )
                    failures.append(
                        f"{key}: rejected {invalid_count} OHLC-invalid rows at {invalid_dates}"
                    )
                    LOG.warning(
                        "Auto data route rejected %s for %s: %s OHLC-invalid rows at %s",
                        provider.name,
                        stock_code,
                        invalid_count,
                        invalid_dates,
                    )
                    continue

                has_amount = normalized["amount"].notna().any()
                if not has_amount:
                    if first_usable_without_amount is None:
                        first_usable_without_amount = frame
                    failures.append(f"{key}: usable bars but no amount field")
                    continue
                LOG.info(
                    "Auto data route selected %s for HKEX %s (%s rows; amount available)",
                    provider.name,
                    stock_code,
                    len(frame),
                )
                return frame
            except Exception as exc:
                message = str(exc)
                optional_missing = key == "tickflow" and "SDK is not installed" in message
                if optional_missing:
                    self._disabled[key] = "optional dependency not installed"
                    LOG.info("Auto data route skipping TickFlow: optional SDK is not installed")
                    failures.append(f"{key}: optional SDK not installed")
                    continue
                saw_nonempty_error = True
                failures.append(f"{key}: {type(exc).__name__}: {message[:200]}")
                if isinstance(exc, RateLimitError) or _is_rate_limited(exc):
                    saw_rate_limit = True
                    self._disabled[key] = f"rate-limited: {message[:200]}"
                    LOG.warning(
                        "Auto data route disabled %s for this run after throttling: %s",
                        key,
                        message[:200],
                    )
                else:
                    transient = isinstance(exc, (TimeoutError, ConnectionError)) or any(
                        token in message.lower() for token in ("timed out", "timeout", "connection", "http 5")
                    )
                    if transient:
                        self._consecutive_errors[key] = self._consecutive_errors.get(key, 0) + 1
                    if transient and self._consecutive_errors[key] >= 5:
                        self._disabled[key] = f"five consecutive transient failures: {message[:200]}"
                        LOG.warning(
                            "Auto data route temporarily disabled %s after repeated failures",
                            key,
                        )
                    else:
                        LOG.warning(
                            "Auto data route %s failed once for %s; trying next source: %s",
                            key,
                            stock_code,
                            message[:200],
                        )

        if first_usable_without_amount is not None:
            LOG.warning(
                "No auto provider supplied amount for %s; returning first usable OHLCV frame with amount NULL",
                stock_code,
            )
            return first_usable_without_amount
        if not saw_nonempty_error and failures:
            return pd.DataFrame()
        summary = " | ".join(failures)
        if (saw_rate_limit or any("rate-limited" in value for value in self._disabled.values())) and all(
            key in self._disabled for key in self.order
        ):
            raise RateLimitError(
                f"All auto data providers are temporarily unavailable or rate-limited: {summary}"
            )
        raise ProviderChainError(
            f"No auto data provider returned usable bars for {stock_code}: {summary}"
        )

    def close(self) -> None:
        for provider in self._instances.values():
            close = getattr(provider, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    LOG.debug("Provider close failed for %s", getattr(provider, "name", "?"), exc_info=True)
        self._instances.clear()

    @property
    def disabled_sources(self) -> dict[str, str]:
        return dict(self._disabled)
