import json
from datetime import date

import pandas as pd
import pytest

from hkrocket.ingestion import common
from hkrocket.normalization import normalize_bars
from hkrocket.providers.akshare_sina import AkShareSinaProvider
from hkrocket.providers.base import RateLimitError
from hkrocket.providers.fallback import AutoFallbackProvider
from hkrocket.providers.tencent_hk import TencentHKProvider
from hkrocket.providers.tickflow_hk import TickFlowHKProvider
from hkrocket.providers.stooq_archive import StooqArchiveProvider


def test_sina_provider_filters_daily_bars_to_requested_dates():
    class FakeAKShare:
        def stock_hk_hist_sina(self, **kwargs):
            assert kwargs == {"symbol": "00700", "period": "daily", "adjust": ""}
            return pd.DataFrame(
                {
                    "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
                    "open": [1.0, 1.1, 1.2],
                    "high": [1.2, 1.3, 1.4],
                    "low": [0.9, 1.0, 1.1],
                    "close": [1.1, 1.2, 1.3],
                    "volume": [100, 200, 300],
                }
            )

    provider = object.__new__(AkShareSinaProvider)
    provider.ak = FakeAKShare()
    result = provider.get_daily_bars(
        "700", pd.Timestamp("2024-01-03").date(), pd.Timestamp("2024-01-04").date()
    )
    assert result.date.tolist() == [
        pd.Timestamp("2024-01-03").date(),
        pd.Timestamp("2024-01-04").date(),
    ]
    normalized = normalize_bars(result, "700")
    assert normalized.stock_code.unique().tolist() == ["00700"]
    assert len(normalized) == 2


def test_stooq_archive_provider_reads_ohlcv_from_local_file(tmp_path):
    archive = tmp_path / "raw"
    archive.mkdir()
    (archive / "700.hk.txt").write_text(
        "<DATE>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>\n"
        "20240102,1.0,1.2,0.9,1.1,1000\n"
        "20240103,1.1,1.3,1.0,1.2,2000\n",
        encoding="utf-8",
    )
    provider = StooqArchiveProvider(archive)
    universe = provider.get_universe()
    assert universe["代码"].tolist() == ["00700"]
    bars = provider.get_daily_bars(
        "00700", pd.Timestamp("2024-01-03").date(), pd.Timestamp("2024-01-03").date()
    )
    normalized = normalize_bars(bars, "00700")
    assert len(normalized) == 1
    assert normalized.iloc[0].close == 1.2
    assert normalized.iloc[0].volume == 2000


def test_rate_limit_stops_all_retries(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(common.time, "sleep", lambda seconds: sleep_calls.append(seconds))

    def limited():
        raise RuntimeError("东方财富请求过多，当前 IP 被临时限流")

    with pytest.raises(RateLimitError, match="rate-limited"):
        common.call_with_retries(limited, max_retries=3, backoff_seconds=2.0, label="test")
    assert sleep_calls == []


def test_stooq_source_is_local_and_uses_independent_storage_name():
    provider = common.make_provider("stooq")
    assert provider.name == "stooq_archive"
    assert common.provider_storage_name("sina") == "akshare_sina"
    assert common.provider_storage_name("eastmoney") == "akshare_eastmoney"


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeSession:
    def __init__(self, responses):
        self.headers = {}
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return self.responses.pop(0)


def _tencent_payload(symbol, rows):
    return {"code": 0, "data": {symbol: {"day": rows, "qfqday": [["ignored"]]}}}


def _tencent_row(day, *, turnover="0.25", amount="1.23"):
    return [str(day), "1.0", "1.1", "1.2", "0.9", "1000", {}, turnover, amount, "0.000", "0.000"]


def test_tencent_provider_parses_raw_hk_ohlcv_amount_and_turnover():
    payload = _tencent_payload(
        "hk00700",
        [
            _tencent_row("2024-01-02"),
            _tencent_row("2024-01-03"),
        ],
    )
    session = _FakeSession([_FakeResponse(payload)])
    provider = TencentHKProvider(session=session, request_interval_seconds=0)
    bars = provider.get_daily_bars("700", date(2024, 1, 2), date(2024, 1, 3))
    normalized = normalize_bars(bars, "700")
    assert normalized.trade_date.tolist() == [date(2024, 1, 2), date(2024, 1, 3)]
    assert normalized.open.tolist() == [1.0, 1.0]
    assert normalized.high.tolist() == [1.2, 1.2]
    assert normalized.low.tolist() == [0.9, 0.9]
    assert normalized.close.tolist() == [1.1, 1.1]
    assert normalized.volume.tolist() == [1000, 1000]
    assert normalized.amount.tolist() == [12300.0, 12300.0]
    assert normalized.turnover_rate.tolist() == [0.25, 0.25]
    assert bars.attrs["provider_name"] == "tencent_finance"
    assert session.calls[0]["params"]["param"].startswith("hk00700,day,")




def test_tencent_provider_keeps_missing_or_invalid_optional_fields_null():
    payload = _tencent_payload(
        "hk00700",
        [
            [ "2024-01-02", "1.0", "1.1", "1.2", "0.9", "1000" ],
            [ "2024-01-03", "1.0", "1.1", "1.2", "0.9", "1000", {}, "bad", "bad" ],
        ],
    )
    session = _FakeSession([_FakeResponse(payload)])
    provider = TencentHKProvider(session=session, request_interval_seconds=0)

    bars = provider.get_daily_bars("700", date(2024, 1, 2), date(2024, 1, 3))
    normalized = normalize_bars(bars, "700")

    assert normalized.amount.isna().all()
    assert normalized.turnover_rate.isna().all()

def test_tencent_provider_pages_history_over_2000_bars():
    first_dates = pd.bdate_range("2010-01-04", periods=2000)
    older_dates = pd.bdate_range("2000-01-03", periods=50)
    first = _tencent_payload("hk00005", [_tencent_row(d.date()) for d in first_dates])
    second = _tencent_payload("hk00005", [_tencent_row(d.date()) for d in older_dates])
    session = _FakeSession([_FakeResponse(first), _FakeResponse(second)])
    provider = TencentHKProvider(session=session, request_interval_seconds=0)

    bars = provider.get_daily_bars("00005", date(2000, 1, 1), date(2026, 12, 22))

    assert len(session.calls) == 2
    assert len(bars) == 2050
    assert bars.date.min() == date(2000, 1, 3)
    assert bars.date.max() == first_dates[-1].date()
    assert bars.date.is_unique


def test_tencent_provider_raises_immediately_on_http_429():
    session = _FakeSession([_FakeResponse("{}", status_code=429)])
    provider = TencentHKProvider(session=session, request_interval_seconds=0)
    with pytest.raises(RateLimitError, match="429"):
        provider.get_daily_bars("700", date(2024, 1, 1), date(2024, 1, 31))


def test_tencent_provider_rejects_adjusted_only_response_for_raw_dataset():
    payload = {"code": 0, "data": {"hk00700": {"qfqday": [_tencent_row("2024-01-02")]}}}
    session = _FakeSession([_FakeResponse(payload)])
    provider = TencentHKProvider(session=session, request_interval_seconds=0)
    with pytest.raises(ValueError, match="no raw 'day' series"):
        provider.get_daily_bars("700", date(2024, 1, 1), date(2024, 1, 31))


def test_auto_fallback_switches_provider_and_records_actual_source(monkeypatch):
    from hkrocket.providers import fallback

    class ThrottledProvider:
        name = "akshare_sina"

        def get_daily_bars(self, *args, **kwargs):
            raise RateLimitError("HTTP 429")

    class BackupProvider:
        name = "akshare_eastmoney"

        def get_daily_bars(self, *args, **kwargs):
            return pd.DataFrame(
                {
                    "date": ["2024-01-02"],
                    "open": [1.0],
                    "high": [1.2],
                    "low": [0.9],
                    "close": [1.1],
                    "volume": [1000],
                    "amount": [1100],
                }
            )

    monkeypatch.setitem(fallback._SOURCE_FACTORIES, "sina", ThrottledProvider)
    monkeypatch.setitem(fallback._SOURCE_FACTORIES, "eastmoney", BackupProvider)
    provider = AutoFallbackProvider()
    result = provider.get_daily_bars("00700", date(2024, 1, 1), date(2024, 1, 3))

    assert result.attrs["provider_name"] == "akshare_eastmoney"
    assert "sina" in provider.disabled_sources
    assert result.close.tolist() == [1.1]


def test_tickflow_provider_normalizes_timestamp_and_metadata():
    from zoneinfo import ZoneInfo
    from datetime import datetime

    timestamp = int(datetime(2024, 1, 2, 16, 0, tzinfo=ZoneInfo("Asia/Hong_Kong")).timestamp() * 1000)

    class FakeKlines:
        def get(self, symbol, **kwargs):
            assert symbol == "00700.HK"
            assert kwargs["period"] == "1d"
            assert kwargs["adjust"] == "none"
            return {
                "timestamp": [timestamp],
                "open": [1.0],
                "high": [1.2],
                "low": [0.9],
                "close": [1.1],
                "volume": [1000],
                "amount": [1100],
            }

    class FakeClient:
        klines = FakeKlines()

        def close(self):
            pass

    provider = TickFlowHKProvider(client=FakeClient())
    frame = provider.get_daily_bars("700", date(2024, 1, 2), date(2024, 1, 3))
    assert frame.date.tolist() == [date(2024, 1, 2)]
    assert frame.amount.tolist() == [1100]
    assert frame.attrs["provider_name"] == "tickflow_free"



def test_auto_fallback_skips_ohlcv_only_provider_for_amount_complete_source(monkeypatch):
    from hkrocket.providers import fallback

    tencent_calls = []

    class TencentProvider:
        name = "tencent_finance"

        def get_daily_bars(self, *args, **kwargs):
            tencent_calls.append(True)
            return pd.DataFrame({
                "date": ["2024-01-02"], "open": [1.0], "high": [1.2],
                "low": [0.9], "close": [1.1], "volume": [1000],
            })

    class SinaProvider:
        name = "akshare_sina"

        def get_daily_bars(self, *args, **kwargs):
            return pd.DataFrame({
                "date": ["2024-01-02"], "open": [1.0], "high": [1.2],
                "low": [0.9], "close": [1.1], "volume": [1000], "amount": [1100],
            })

    monkeypatch.setitem(fallback._SOURCE_FACTORIES, "tencent", TencentProvider)
    monkeypatch.setitem(fallback._SOURCE_FACTORIES, "sina", SinaProvider)
    provider = AutoFallbackProvider()
    result = provider.get_daily_bars("00700", date(2024, 1, 1), date(2024, 1, 3))
    assert result.attrs["provider_name"] == "akshare_sina"
    assert result.amount.tolist() == [1100]
    assert tencent_calls == []



def test_auto_fallback_rejects_amount_complete_provider_with_invalid_ohlc(monkeypatch):
    from hkrocket.providers import fallback

    class TencentProvider:
        name = "tencent_finance"

        def get_daily_bars(self, *args, **kwargs):
            return pd.DataFrame({
                "date": ["2024-01-02"], "open": [1.0], "high": [1.2],
                "low": [0.9], "close": [1.1], "volume": [1000],
            })

    class InvalidSinaProvider:
        name = "akshare_sina"

        def get_daily_bars(self, *args, **kwargs):
            return pd.DataFrame({
                "date": ["2024-01-02"], "open": [1.25], "high": [1.2],
                "low": [0.9], "close": [1.1], "volume": [1000], "amount": [1100],
            })

    class NoDataProvider:
        def __init__(self, name):
            self.name = name

        def get_daily_bars(self, *args, **kwargs):
            return pd.DataFrame()

    monkeypatch.setitem(fallback._SOURCE_FACTORIES, "tencent", TencentProvider)
    monkeypatch.setitem(fallback._SOURCE_FACTORIES, "sina", InvalidSinaProvider)
    monkeypatch.setitem(
        fallback._SOURCE_FACTORIES, "eastmoney", lambda: NoDataProvider("akshare_eastmoney")
    )
    monkeypatch.setitem(
        fallback._SOURCE_FACTORIES, "tickflow", lambda: NoDataProvider("tickflow_free")
    )

    provider = AutoFallbackProvider()
    result = provider.get_daily_bars("00700", date(2024, 1, 1), date(2024, 1, 3))

    assert result.attrs["provider_name"] == "tencent_finance"
    normalized = normalize_bars(result, "00700")
    assert normalized.open.tolist() == [1.0]
    assert normalized.high.tolist() == [1.2]
    assert normalized.amount.isna().all()
