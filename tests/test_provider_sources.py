import pandas as pd
import pytest

from hkrocket.ingestion import common
from hkrocket.normalization import normalize_bars
from hkrocket.providers.akshare_sina import AkShareSinaProvider
from hkrocket.providers.base import RateLimitError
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
