from pathlib import Path

import pandas as pd

from hkrocket.ingestion.quality import audit_bars
from hkrocket.storage.duckdb_store import DuckDBStore


def _settings(tmp_path):
    return type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
            "universe_mode": "current_survivors_backfill",
        },
    )()


def test_audit_bars_handles_empty_database(tmp_path: Path):
    settings = _settings(tmp_path)
    summary = audit_bars(settings, source="hk_auto")
    assert summary["rows"] == 0
    assert summary["securities"] == 0
    assert summary["invalid_ohlc_rows"] == 0
    report = (settings.reports_dir / "data_quality_latest.md").read_text()
    assert "Rows: 0" in report
    assert "Invalid OHLC rows: 0" in report


def test_audit_uses_float_tolerance_and_writes_invalid_ohlc_details(tmp_path: Path):
    settings = _settings(tmp_path)
    bars = pd.DataFrame(
        [
            {
                "stock_code": "00004", "trade_date": pd.Timestamp("2026-02-06").date(),
                "open": 26.58, "high": 26.48, "low": 25.98, "close": 26.20,
                "volume": 1_332_274, "amount": 34_853_176.0, "turnover_rate": None,
            },
            {
                "stock_code": "00004", "trade_date": pd.Timestamp("2026-04-22").date(),
                "open": 22.60, "high": 23.62, "low": 22.68, "close": 23.62,
                "volume": 1_505_600, "amount": 35_027_281.0, "turnover_rate": None,
            },
            {
                "stock_code": "00005", "trade_date": pd.Timestamp("2026-09-02").date(),
                "open": 161.50, "high": 162.60, "low": 160.20, "close": 162.60001,
                "volume": 9_489_389, "amount": 1_531_733_777.0, "turnover_rate": None,
            },
        ]
    )
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_bars(bars, "hk_auto", "raw", provider_used="akshare_sina")

    summary = audit_bars(settings, source="hk_auto")

    assert summary["invalid_ohlc_rows"] == 2
    details = pd.read_csv(settings.reports_dir / "invalid_ohlc_latest.csv", dtype={"stock_code": str})
    assert details.stock_code.tolist() == ["00004", "00004"]
    assert details.trade_date.tolist() == ["2026-02-06", "2026-04-22"]
    report = (settings.reports_dir / "data_quality_latest.md").read_text()
    assert "OHLC floating-point tolerance: 0.0001" in report
    assert "invalid_ohlc_latest.csv (2 rows)" in report


def test_audit_flags_no_trade_stale_close_and_suspect_zero_amount(tmp_path: Path):
    settings = _settings(tmp_path)
    bars = pd.DataFrame(
        [
            {
                "stock_code": "00001", "trade_date": pd.Timestamp("2026-01-02").date(),
                "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                "volume": 100, "amount": 1000.0, "turnover_rate": None,
            },
            {
                "stock_code": "00001", "trade_date": pd.Timestamp("2026-01-05").date(),
                "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                "volume": 0, "amount": 0.0, "turnover_rate": 0.0,
            },
            {
                "stock_code": "00001", "trade_date": pd.Timestamp("2026-01-06").date(),
                "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                "volume": 10, "amount": 0.0, "turnover_rate": 0.0,
            },
            {
                "stock_code": "00001", "trade_date": pd.Timestamp("2026-01-07").date(),
                "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
                "volume": 0, "amount": 0.0, "turnover_rate": 0.0,
            },
        ]
    )
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_bars(bars, "tencent_finance", "raw", provider_used="tencent_finance")

    summary = audit_bars(settings, source="tencent_finance")

    assert summary["no_trade_day_rows"] == 2
    assert summary["stale_close_rows"] == 2
    assert summary["possible_price_fill_rows"] == 1
    assert summary["amount_suspect_zero_rows"] == 1
    flags = pd.read_csv(settings.reports_dir / "bar_quality_flags_latest.csv")
    assert flags["no_trade_day"].sum() == 2
    assert flags["possible_price_fill"].sum() == 1
    assert flags["amount_suspect_zero"].sum() == 1
    report = (settings.reports_dir / "data_quality_latest.md").read_text()
    assert "prior observed row" in report


def test_audit_can_be_scoped_to_validation_manifest(tmp_path: Path):
    settings = _settings(tmp_path)
    bars = pd.DataFrame(
        [
            {
                "stock_code": "00001", "trade_date": pd.Timestamp("2026-01-02").date(),
                "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1,
                "volume": 100, "amount": 110.0, "turnover_rate": None,
            },
            {
                "stock_code": "00002", "trade_date": pd.Timestamp("2026-01-02").date(),
                "open": 1.3, "high": 1.2, "low": 0.9, "close": 1.1,
                "volume": 100, "amount": 110.0, "turnover_rate": None,
            },
        ]
    )
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_bars(bars, "hk_auto", "raw", provider_used="test")

    summary = audit_bars(
        settings,
        source="hk_auto",
        stock_codes=["00001"],
        report_tag="validation_batch_50",
    )

    assert summary["rows"] == 1
    assert summary["securities"] == 1
    assert summary["invalid_ohlc_rows"] == 0
    report = (settings.reports_dir / "data_quality_validation_batch_50.md").read_text()
    assert "1 manifest securities" in report
    details = pd.read_csv(settings.reports_dir / "invalid_ohlc_validation_batch_50.csv")
    assert details.empty


def test_audit_run_lengths_break_across_active_trading_days(tmp_path: Path):
    settings = _settings(tmp_path)
    bars = pd.DataFrame([
        {"stock_code": "08218", "trade_date": pd.Timestamp("2026-01-02").date(), "open": 0.1, "high": 0.1, "low": 0.1, "close": 0.1, "volume": 1000, "amount": 100.0, "turnover_rate": 0.01},
        {"stock_code": "08218", "trade_date": pd.Timestamp("2026-01-05").date(), "open": 0.1, "high": 0.1, "low": 0.1, "close": 0.1, "volume": 0, "amount": 0.0, "turnover_rate": 0.0},
        {"stock_code": "08218", "trade_date": pd.Timestamp("2026-01-06").date(), "open": 0.1, "high": 0.1, "low": 0.1, "close": 0.1, "volume": 0, "amount": 0.0, "turnover_rate": 0.0},
        # Active price-changing row breaks the run and must NOT appear in flags CSV
        {"stock_code": "08218", "trade_date": pd.Timestamp("2026-01-07").date(), "open": 0.1, "high": 0.15, "low": 0.1, "close": 0.14, "volume": 50000, "amount": 6000.0, "turnover_rate": 0.1},
        {"stock_code": "08218", "trade_date": pd.Timestamp("2026-01-08").date(), "open": 0.14, "high": 0.14, "low": 0.14, "close": 0.14, "volume": 0, "amount": 0.0, "turnover_rate": 0.0},
    ])
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_bars(bars, "tencent_finance", "raw", provider_used="tencent_finance")

    summary = audit_bars(settings, source="tencent_finance")
    assert summary["possible_price_fill_rows"] == 3
    assert summary["max_possible_fill_run_len"] == 2
    flags = pd.read_csv(settings.reports_dir / "bar_quality_flags_latest.csv")
    assert flags["possible_fill_run_len"].max() == 2
