from datetime import date

import pandas as pd
import pytest

from hkrocket.ingestion.backfill import backfill_bars
from hkrocket.ingestion.validation import (
    create_validation_batch,
    read_codes_file,
    validate_candidate_codes,
)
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
            "request_interval_seconds": 0,
            "max_retries": 0,
            "retry_backoff_seconds": 0,
            "universe_mode": "current_survivors_backfill",
        },
    )()


def _universe():
    rows = []
    for index in range(1, 9):
        rows.append({
            "stock_code": f"{index:05d}",
            "name": f"Main Board Equity {index}",
            "board": "Main Board",
            "instrument_type": "ordinary_candidate",
            "security_category": "Equity",
            "board_lot": 100,
        })
    for index in range(1, 4):
        rows.append({
            "stock_code": f"0100{index}",
            "name": f"GEM Equity {index}",
            "board": "GEM",
            "instrument_type": "ordinary_candidate",
            "security_category": "Equity",
            "board_lot": 100,
        })
    rows.extend([
        {
            "stock_code": "08001", "name": "Test ETF", "board": "Main Board",
            "instrument_type": "etf", "security_category": "Exchange Traded Product",
        },
        {
            "stock_code": "09001", "name": "Test Warrant", "board": "Main Board",
            "instrument_type": "warrant_or_cbbc", "security_category": "Warrant",
        },
    ])
    return pd.DataFrame(rows)


def test_validation_batch_is_deterministic_board_stratified_and_excludes_ingested(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            _universe(), date(2026, 12, 22), "hkex", "current_survivors_backfill"
        )
        old_bar = pd.DataFrame([{
            "stock_code": "00001", "trade_date": date(2026, 12, 21),
            "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1,
            "volume": 1000, "amount": 1100.0, "turnover_rate": None,
        }])
        store.save_bars(old_bar, "hk_auto", "raw", provider_used="akshare_sina")

    output = tmp_path / "reports" / "validation_batch_5.csv"
    first = create_validation_batch(
        settings, size=5, seed=1234, output_path=output
    )
    manifest = pd.read_csv(output, dtype={"stock_code": str})
    second = create_validation_batch(
        settings, size=5, seed=1234, output_path=tmp_path / "second.csv"
    )
    second_manifest = pd.read_csv(tmp_path / "second.csv", dtype={"stock_code": str})

    assert first["size"] == 5
    assert first["excluded_existing_bars"] == 1
    assert first["board_counts"] == {"Main Board": 4, "GEM": 1}
    assert manifest.stock_code.tolist() == second_manifest.stock_code.tolist()
    assert "00001" not in manifest.stock_code.tolist()
    assert set(manifest.instrument_type) == {"ordinary_candidate"}
    assert manifest.stock_code.str.len().eq(5).all()
    assert second["selection_basis"] == "listing_board_only_not_market_cap"


def test_validation_batch_requires_enough_eligible_equities(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            _universe().iloc[:3], date(2026, 12, 22), "hkex", "current_survivors_backfill"
        )
    with pytest.raises(ValueError, match="only 3 eligible"):
        create_validation_batch(settings, size=4, dry_run=True)


def test_read_codes_file_preserves_leading_zeroes_and_rejects_duplicates(tmp_path):
    codes_path = tmp_path / "codes.csv"
    codes_path.write_text("stock_code,name\n00007,Seven\n00123,One Two Three\n", encoding="utf-8")
    assert read_codes_file(codes_path) == ["00007", "00123"]

    duplicate_path = tmp_path / "duplicates.csv"
    duplicate_path.write_text("stock_code\n00007\n7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate codes"):
        read_codes_file(duplicate_path)


def test_backfill_manifest_restricts_work_to_exact_validated_codes(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            _universe().iloc[:2], date(2026, 12, 22), "hkex", "current_survivors_backfill"
        )

    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text("stock_code\n00002\n", encoding="utf-8")
    called = []

    class FakeProvider:
        name = "hk_auto"

        def close(self):
            pass

    monkeypatch.setattr(
        "hkrocket.ingestion.backfill.make_provider", lambda source: FakeProvider()
    )

    def fake_fetch(settings, source, code, *args, **kwargs):
        called.append(code)
        return 10

    monkeypatch.setattr("hkrocket.ingestion.backfill.fetch_and_store_one", fake_fetch)
    result = backfill_bars(
        settings,
        source="auto",
        start_date=date(2024, 1, 1),
        end_date=date(2026, 12, 21),
        codes_file=manifest_path,
    )
    assert called == ["00002"]
    assert result["success"] == 1
    assert result["rows"] == 10


def test_manifest_rejects_non_equity_or_unknown_codes(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            _universe(), date(2026, 12, 22), "hkex", "current_survivors_backfill"
        )
        with pytest.raises(ValueError, match="non-equity"):
            validate_candidate_codes(store, ["08001"])
        with pytest.raises(ValueError, match="non-equity"):
            validate_candidate_codes(store, ["09999"])
