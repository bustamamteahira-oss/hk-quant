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


def test_tencent_provider_extracts_corporate_action_dict_and_requests_max_page_cap():
    row_with_consolidation = [
        "2020-08-03", "0.54", "0.54", "0.54", "0.54", "200.00",
        {"cqr": "2020-08-03", "hgcgContent": "每20股合并为1股"},
        "0.00", "0.01", "0.000", "0.000",
    ]
    payload = _tencent_payload("hk08218", [row_with_consolidation])
    session = _FakeSession([_FakeResponse(payload)])
    provider = TencentHKProvider(session=session, request_interval_seconds=0)
    bars = provider.get_daily_bars("08218", date(2020, 8, 1), date(2020, 8, 5))

    assert ",2000," in session.calls[0]["params"]["param"]
    assert bars.attrs["raw_payloads"] == [payload]
    actions = bars.attrs["corporate_actions"]
    assert len(actions) == 1
    assert actions[0]["action_type"] == "consolidation"
    assert abs(actions[0]["split_ratio"] - 0.05) < 1e-9


def test_backfill_continues_past_single_security_provider_chain_error(tmp_path, monkeypatch):
    from hkrocket.ingestion.backfill import backfill_bars
    from hkrocket.providers.base import ProviderChainError
    from hkrocket.storage.duckdb_store import DuckDBStore

    settings = type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
            "request_interval_seconds": 0,
            "max_retries": 0,
            "retry_backoff_seconds": 0,
            "universe_mode": "current_survivors_backfill",
        },
    )()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001", "00002"],
                "name": ["Bad", "Good"],
                "board": ["Main Board", "Main Board"],
                "instrument_type": ["ordinary_candidate", "ordinary_candidate"],
            }),
            date(2026, 12, 21),
            "hkex",
            "current_survivors_backfill",
        )

    class FakeProvider:
        name = "hk_auto"

        def close(self):
            pass

    monkeypatch.setattr("hkrocket.ingestion.backfill.make_provider", lambda source: FakeProvider())

    def fake_fetch(settings, source, code, *args, **kwargs):
        if code == "00001":
            raise ProviderChainError("single stock failed", all_disabled=False)
        return 5

    monkeypatch.setattr("hkrocket.ingestion.backfill.fetch_and_store_one", fake_fetch)
    counts = backfill_bars(settings, source="auto", start_date=date(2026, 1, 1), end_date=date(2026, 1, 31))
    assert counts["failed"] == 1
    assert counts["success"] == 1
    assert counts["rows"] == 5


def test_save_raw_frame_sanitizes_date_and_payload_attrs(tmp_path):
    from hkrocket.storage.duckdb_store import DuckDBStore

    frame = pd.DataFrame({"date": ["2020-08-03"], "close": [0.40]})
    frame.attrs["provider_name"] = "tencent_finance"
    frame.attrs["pulled_date"] = date(2026, 12, 22)
    frame.attrs["corporate_actions"] = [{"ex_date": date(2020, 8, 3), "event_type": "consolidation"}]
    frame.attrs["raw_payloads"] = [{"code": 0}]
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        saved = store.save_raw_frame(frame, "tencent_finance/bars/08218.parquet")
    loaded = pd.read_parquet(saved)
    assert len(loaded) == 1
    assert loaded.attrs.get("provider_name") == "tencent_finance"
    assert loaded.attrs.get("pulled_date") == "2026-12-22"
    assert "corporate_actions" not in loaded.attrs
    assert "raw_payloads" not in loaded.attrs


def test_backfill_refetches_legacy_success_missing_from_provider_ledger(tmp_path, monkeypatch):
    from hkrocket.ingestion.backfill import backfill_bars
    from hkrocket.storage.duckdb_store import DuckDBStore

    settings = type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
            "request_interval_seconds": 0,
            "max_retries": 0,
            "retry_backoff_seconds": 0,
            "universe_mode": "current_survivors_backfill",
        },
    )()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001", "00002"],
                "name": ["InLedger", "LegacyMissing"],
                "board": ["Main Board", "Main Board"],
                "instrument_type": ["ordinary_candidate", "ordinary_candidate"],
            }),
            date(2026, 12, 21),
            "hkex",
            "current_survivors_backfill",
        )
        bar = pd.DataFrame([{
            "stock_code": "00001", "trade_date": date(2026, 12, 18),
            "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
            "volume": 1000, "amount": 10200.0, "turnover_rate": 0.1,
        }])
        store.save_bars(bar, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=1, adjustment_type="raw",
            first_date=date(2024, 1, 2), last_date=date(2026, 12, 22),
            requested_start_date=date(2024, 1, 1), requested_end_date=date(2026, 12, 22),
        )
        # Legacy PR #2 DB case: marked success in ingestion_state without provider_daily_bars rows.
        store.set_ingestion_state("00002", "tencent_finance", "success", rows=10, adjustment_type="raw")

    class FakeProvider:
        name = "tencent_finance"

        def close(self):
            pass

    called = []

    def fake_fetch(settings, source, code, *args, **kwargs):
        called.append(code)
        return 7

    monkeypatch.setattr("hkrocket.ingestion.backfill.make_provider", lambda source: FakeProvider())
    monkeypatch.setattr("hkrocket.ingestion.backfill.fetch_and_store_one", fake_fetch)

    counts = backfill_bars(settings, source="tencent", start_date=date(2024, 1, 1), end_date=date(2026, 12, 22))
    assert called == ["00002"]
    assert counts["skipped"] == 1
    assert counts["success"] == 1
    assert counts["rows"] == 7


def test_backfill_refetches_existing_ledger_when_requested_range_expands(tmp_path, monkeypatch):
    from hkrocket.ingestion.backfill import backfill_bars
    from hkrocket.storage.duckdb_store import DuckDBStore

    settings = type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
            "request_interval_seconds": 0,
            "max_retries": 0,
            "retry_backoff_seconds": 0,
            "universe_mode": "current_survivors_backfill",
        },
    )()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001", "00002"],
                "name": ["SmokeOnly", "PostIPO"],
                "board": ["Main Board", "Main Board"],
                "instrument_type": ["ordinary_candidate", "ordinary_candidate"],
            }),
            date(2026, 12, 22),
            "hkex",
            "current_survivors_backfill",
        )
        # 00001 was previously fetched for 2024..2026 (smoke) and must refetch when expanded to 2020..2026.
        store.save_bars(
            pd.DataFrame([
                {
                    "stock_code": "00001", "trade_date": date(2024, 1, 2),
                    "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                    "volume": 1000, "amount": 10200.0, "turnover_rate": 0.1,
                },
                {
                    "stock_code": "00001", "trade_date": date(2026, 12, 22),
                    "open": 11.0, "high": 11.5, "low": 10.8, "close": 11.2,
                    "volume": 1000, "amount": 11200.0, "turnover_rate": 0.1,
                },
            ]),
            "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD",
        )
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=2, adjustment_type="raw",
            first_date=date(2024, 1, 2), last_date=date(2026, 12, 22),
            requested_start_date=date(2024, 1, 1), requested_end_date=date(2026, 12, 22),
        )
        # 00002 IPO'd in 2023, so actual bars start in 2023, yet requested range already covers 2020..2026.
        store.save_bars(
            pd.DataFrame([
                {
                    "stock_code": "00002", "trade_date": date(2023, 6, 1),
                    "open": 5.0, "high": 5.5, "low": 4.8, "close": 5.2,
                    "volume": 1000, "amount": 5200.0, "turnover_rate": 0.1,
                },
                {
                    "stock_code": "00002", "trade_date": date(2026, 12, 22),
                    "open": 6.0, "high": 6.5, "low": 5.8, "close": 6.2,
                    "volume": 1000, "amount": 6200.0, "turnover_rate": 0.1,
                },
            ]),
            "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD",
        )
        store.set_ingestion_state(
            "00002", "tencent_finance", "success", rows=2, adjustment_type="raw",
            first_date=date(2023, 6, 1), last_date=date(2026, 12, 22),
            requested_start_date=date(2020, 1, 1), requested_end_date=date(2026, 12, 22),
        )

    class FakeProvider:
        name = "tencent_finance"

        def close(self):
            pass

    called = []

    def fake_fetch(settings, source, code, *args, **kwargs):
        called.append(code)
        return 12

    monkeypatch.setattr("hkrocket.ingestion.backfill.make_provider", lambda source: FakeProvider())
    monkeypatch.setattr("hkrocket.ingestion.backfill.fetch_and_store_one", fake_fetch)

    counts = backfill_bars(settings, source="tencent", start_date=date(2020, 1, 1), end_date=date(2026, 12, 22))
    assert called == ["00001"]
    assert counts["skipped"] == 1
    assert counts["success"] == 1


def test_backfill_refetches_legacy_disjoint_range_without_requested_bounds(tmp_path, monkeypatch):
    from hkrocket.ingestion.backfill import backfill_bars
    from hkrocket.storage.duckdb_store import DuckDBStore

    settings = type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
            "request_interval_seconds": 0,
            "max_retries": 0,
            "retry_backoff_seconds": 0,
            "universe_mode": "current_survivors_backfill",
        },
    )()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001"],
                "name": ["DisjointLegacy"],
                "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"],
            }),
            date(2026, 12, 22),
            "hkex",
            "current_survivors_backfill",
        )
        # Ledger happens to contain 2020-01-02 and 2026-12-22 from disjoint pulls;
        # ingestion_state only reflects the latest 2026 pull and has NULL requested_start/end.
        store.save_bars(
            pd.DataFrame([
                {
                    "stock_code": "00001", "trade_date": date(2020, 1, 2),
                    "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                    "volume": 1000, "amount": 10200.0, "turnover_rate": 0.1,
                },
                {
                    "stock_code": "00001", "trade_date": date(2026, 12, 22),
                    "open": 11.0, "high": 11.5, "low": 10.8, "close": 11.2,
                    "volume": 1000, "amount": 11200.0, "turnover_rate": 0.1,
                },
            ]),
            "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD",
        )
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=1, adjustment_type="raw",
            first_date=date(2026, 12, 22), last_date=date(2026, 12, 22),
        )

    class FakeProvider:
        name = "tencent_finance"

        def close(self):
            pass

    called = []

    def fake_fetch(settings, source, code, *args, **kwargs):
        called.append(code)
        return 5

    monkeypatch.setattr("hkrocket.ingestion.backfill.make_provider", lambda source: FakeProvider())
    monkeypatch.setattr("hkrocket.ingestion.backfill.fetch_and_store_one", fake_fetch)

    counts = backfill_bars(settings, source="tencent", start_date=date(2020, 1, 1), end_date=date(2026, 12, 22))
    assert called == ["00001"]
    assert counts["skipped"] == 0
    assert counts["success"] == 1


def test_intraday_fetch_caps_requested_end_date_and_post_close_refetches(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    from hkrocket.config import completed_hk_date
    from hkrocket.ingestion.backfill import backfill_bars
    from hkrocket.ingestion.common import fetch_and_store_one
    from hkrocket.storage.duckdb_store import DuckDBStore

    hk_tz = ZoneInfo("Asia/Hong_Kong")
    intraday_hk = datetime(2026, 12, 23, 11, 0, tzinfo=hk_tz)
    post_close_hk = datetime(2026, 12, 23, 17, 30, tzinfo=hk_tz)
    # 2026-12-27 is Sunday, 2026-12-26 is Boxing Day/Saturday, 2026-12-25 is Christmas (HK holiday) -> snaps to 2026-12-24!
    holiday_sun_hk = datetime(2026, 12, 27, 10, 0, tzinfo=hk_tz)
    assert completed_hk_date(intraday_hk) == date(2026, 12, 22)
    assert completed_hk_date(post_close_hk) == date(2026, 12, 23)
    assert completed_hk_date(holiday_sun_hk) == date(2026, 12, 24)

    settings = type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
            "request_interval_seconds": 0,
            "max_retries": 0,
            "retry_backoff_seconds": 0,
            "universe_mode": "current_survivors_backfill",
        },
    )()

    class FakeIntradayProvider:
        name = "tencent_finance"

        def get_daily_bars(self, code, start, end, adj=""):
            df = pd.DataFrame([
                {
                    "date": date(2026, 12, 22), "open": 10.0, "high": 10.5,
                    "low": 9.8, "close": 10.2, "volume": 1000, "amount": 10200.0,
                },
                {
                    # Unclosed intraday bar dated 2026-12-23 returned at 11:00 HKT -> MUST be truncated!
                    "date": date(2026, 12, 23), "open": 10.2, "high": 10.8,
                    "low": 10.1, "close": 10.7, "volume": 500, "amount": 5300.0,
                },
            ])
            df.attrs["currency"] = "HKD"
            return df

        def close(self):
            pass

    monkeypatch.setattr("hkrocket.config.hong_kong_now", lambda: intraday_hk)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001", "00002"],
                "name": ["Intraday", "Poisoned"],
                "board": ["Main Board", "Main Board"],
                "instrument_type": ["ordinary_candidate", "ordinary_candidate"],
                "currency": ["HKD", "HKD"],
            }),
            date(2026, 12, 23), "hkex", "current_survivors_backfill",
        )
        fetch_and_store_one(
            settings, "tencent", "00001", date(2026, 12, 1), date(2026, 12, 23), "raw",
            provider=FakeIntradayProvider(), store=store,
        )
        row = store.query_df(
            "SELECT requested_start_date, requested_end_date FROM ingestion_state WHERE stock_code = '00001'"
        ).iloc[0]
        assert pd.Timestamp(row["requested_start_date"]).date() == date(2026, 12, 1)
        assert pd.Timestamp(row["requested_end_date"]).date() == date(2026, 12, 22)
        stored_dates = [
            pd.Timestamp(d).date()
            for d in store.query_df(
                "SELECT trade_date FROM provider_daily_bars WHERE stock_code = '00001' ORDER BY trade_date"
            )["trade_date"].tolist()
        ]
        assert stored_dates == [date(2026, 12, 22)]

        # Simulate a legacy poisoned row for 00002 written at 11:00 HKT claiming req_end=2026-12-23.
        store.save_bars(
            pd.DataFrame([{
                "stock_code": "00002", "trade_date": date(2026, 12, 1),
                "open": 5.0, "high": 5.1, "low": 4.9, "close": 5.0,
                "volume": 100, "amount": 500.0, "turnover_rate": 0.01,
            }]),
            "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD",
        )
        store.set_ingestion_state(
            "00002", "tencent_finance", "success", rows=1, adjustment_type="raw",
            first_date=date(2026, 12, 1), last_date=date(2026, 12, 22),
            requested_start_date=date(2026, 12, 1), requested_end_date=date(2026, 12, 23),
        )
        poisoned_ts = intraday_hk.astimezone(timezone.utc).replace(tzinfo=None)
        store.conn.execute(
            "UPDATE ingestion_state SET updated_at = ? WHERE stock_code = '00002'",
            [poisoned_ts],
        )

    # After 16:30 HKT close cutoff, BOTH 00001 (capped req_end) and 00002 (pre-close updated_at) must refetch.
    monkeypatch.setattr("hkrocket.config.hong_kong_now", lambda: post_close_hk)
    called = []
    monkeypatch.setattr("hkrocket.ingestion.backfill.make_provider", lambda source: FakeIntradayProvider())
    monkeypatch.setattr(
        "hkrocket.ingestion.backfill.fetch_and_store_one",
        lambda s, src, code, *a, **kw: (called.append(code) or 2),
    )
    counts = backfill_bars(settings, source="tencent", start_date=date(2026, 12, 1), end_date=date(2026, 12, 23))
    assert called == ["00001", "00002"]
    assert counts["success"] == 2
    assert counts["skipped"] == 0


def test_backfill_skips_covered_no_data_unless_retry_or_force(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    from hkrocket.ingestion.backfill import backfill_bars
    from hkrocket.storage.duckdb_store import DuckDBStore

    post_close_hk = datetime(2026, 12, 23, 17, 30, tzinfo=ZoneInfo("Asia/Hong_Kong"))
    monkeypatch.setattr("hkrocket.config.hong_kong_now", lambda: post_close_hk)
    settings = type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
            "request_interval_seconds": 0,
            "max_retries": 0,
            "retry_backoff_seconds": 0,
            "universe_mode": "current_survivors_backfill",
        },
    )()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001"],
                "name": ["NoData"],
                "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"],
            }),
            date(2026, 12, 23), "hkex", "current_survivors_backfill",
        )
        store.set_ingestion_state(
            "00001", "akshare_sina", "no_data", rows=0, adjustment_type="raw",
            requested_start_date=date(2020, 1, 1), requested_end_date=date(2026, 12, 23),
        )
        store.conn.execute(
            "UPDATE ingestion_state SET updated_at = ? WHERE stock_code = '00001'",
            [post_close_hk.astimezone(timezone.utc).replace(tzinfo=None)],
        )

    class FakeProvider:
        name = "akshare_sina"

        def close(self):
            pass

    called = []
    monkeypatch.setattr("hkrocket.ingestion.backfill.make_provider", lambda source: FakeProvider())
    monkeypatch.setattr(
        "hkrocket.ingestion.backfill.fetch_and_store_one",
        lambda s, src, code, *a, **kw: (called.append(code) or 0),
    )

    c1 = backfill_bars(settings, source="sina", start_date=date(2020, 1, 1), end_date=date(2026, 12, 23))
    assert c1["skipped"] == 1 and called == []

    c2 = backfill_bars(
        settings, source="sina", start_date=date(2020, 1, 1), end_date=date(2026, 12, 23), retry_failed=True
    )
    assert c2["no_data"] == 1 and called == ["00001"]


def test_tencent_extract_corporate_action_separates_buyback_from_bonus_or_rights():
    from hkrocket.providers.tencent_hk import _extract_corporate_action

    buyback = _extract_corporate_action("00700", "2026-12-18", {"HGcontent": "回购100万股"})
    assert buyback is not None
    assert buyback["action_type"] == "buyback"

    rights = _extract_corporate_action("00700", "2026-12-18", {"HGcontent": "每10股供1股"})
    assert rights is not None
    assert rights["action_type"] == "bonus_or_rights"


def test_completed_hk_date_and_backfill_cutoff_follow_halfday_schedule():
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    from hkrocket.config import completed_hk_date
    from hkrocket.ingestion.backfill import _req_end_written_after_close

    hk = ZoneInfo("Asia/Hong_Kong")
    # Full day (Dec 23): 16:00 HKT close + 10m CAS buffer = 16:10 HKT.
    assert completed_hk_date(datetime(2026, 12, 23, 16, 9, tzinfo=hk)) == date(2026, 12, 22)
    assert completed_hk_date(datetime(2026, 12, 23, 16, 10, tzinfo=hk)) == date(2026, 12, 23)
    # Half-days (Dec 24, Dec 31): 12:00 HKT close + 10m CAS buffer = 12:10 HKT.
    assert completed_hk_date(datetime(2026, 12, 24, 12, 9, tzinfo=hk)) == date(2026, 12, 23)
    assert completed_hk_date(datetime(2026, 12, 24, 12, 10, tzinfo=hk)) == date(2026, 12, 24)
    assert completed_hk_date(datetime(2026, 12, 24, 13, 0, tzinfo=hk)) == date(2026, 12, 24)
    assert completed_hk_date(datetime(2026, 12, 31, 12, 11, tzinfo=hk)) == date(2026, 12, 31)
    # Explicit fixed override remains honored when callers pass cutoff_hour/cutoff_minute.
    assert completed_hk_date(datetime(2026, 12, 24, 13, 0, tzinfo=hk), cutoff_hour=16, cutoff_minute=30) == date(2026, 12, 23)

    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)

    assert not _req_end_written_after_close(date(2026, 12, 23), _to_utc(datetime(2026, 12, 23, 16, 9, tzinfo=hk)))
    assert _req_end_written_after_close(date(2026, 12, 23), _to_utc(datetime(2026, 12, 23, 16, 10, tzinfo=hk)))
    assert not _req_end_written_after_close(date(2026, 12, 24), _to_utc(datetime(2026, 12, 24, 12, 9, tzinfo=hk)))
    assert _req_end_written_after_close(date(2026, 12, 24), _to_utc(datetime(2026, 12, 24, 12, 10, tzinfo=hk)))
    assert _req_end_written_after_close(date(2026, 12, 24), _to_utc(datetime(2026, 12, 24, 13, 0, tzinfo=hk)))
    # Non-session fallback keeps conservative 16:30 HKT cutoff.
    assert not _req_end_written_after_close(date(2026, 12, 25), _to_utc(datetime(2026, 12, 25, 16, 29, tzinfo=hk)))
    assert _req_end_written_after_close(date(2026, 12, 25), _to_utc(datetime(2026, 12, 25, 16, 30, tzinfo=hk)))
    assert not _req_end_written_after_close(date(2026, 12, 24), None)
