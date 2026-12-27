import hashlib
import json
from datetime import date

import duckdb
import pandas as pd
import pytest

from hkrocket.calendar import HKEXCalendar
from hkrocket.cli import _run, build_parser
from hkrocket.data_product import export_data_product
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


def test_export_data_product_parquet_manifest_and_fail_closed(tmp_path):
    settings = _settings(tmp_path)
    out_root = tmp_path / "dist" / "hk_market_data"
    d1, d2 = date(2026, 12, 14), date(2026, 12, 15)
    cal = HKEXCalendar()

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00005", "12345"],
                "name": ["HSBC", "WARRANT"],
                "board": ["Main Board", "Main Board"],
                "instrument_type": ["ordinary_candidate", "warrant_or_cbbc"],
                "board_lot": pd.Series([400, 10000], dtype="Int64"),
                "currency": ["HKD", "HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        store.save_trading_calendar(cal.build_calendar_frame(d1, d2))
        raw_bars = pd.DataFrame([
            {"stock_code": "00005", "trade_date": d1, "open": 100.0, "high": 102.0, "low": 99.0, "close": 100.0, "volume": 10000, "amount": 1000000.0, "turnover_rate": 0.1},
            {"stock_code": "00005", "trade_date": d2, "open": 95.0, "high": 96.0, "low": 94.0, "close": 95.0, "volume": 20000, "amount": 1900000.0, "turnover_rate": 0.2},
            {"stock_code": "12345", "trade_date": d1, "open": 0.10, "high": 0.12, "low": 0.09, "close": 0.11, "volume": 50000, "amount": 5500.0, "turnover_rate": 0.5},
        ])
        store.save_bars(raw_bars, "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")

        # Must fail closed when tr_verified is missing and require_tr_verified=True.
        with pytest.raises(ValueError, match="tr_verified"):
            export_data_product(settings, output_dir=out_root, version="v1.0.0", policy_version="policy_v2")

        adj_bars = pd.DataFrame([
            {"stock_code": "00005", "trade_date": d1, "open": 95.0, "high": 96.9, "low": 94.05, "close": 95.0, "volume": 10000, "amount": 1000000.0, "turnover_rate": 0.1, "currency": "HKD", "provider_used": "tr_verified_qfq"},
            {"stock_code": "00005", "trade_date": d2, "open": 95.0, "high": 96.0, "low": 94.0, "close": 95.0, "volume": 20000, "amount": 1900000.0, "turnover_rate": 0.2, "currency": "HKD", "provider_used": "tr_verified_qfq"},
        ])
        store.replace_adjusted_daily_bars_scope(adj_bars, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2")
        store.save_corporate_actions(pd.DataFrame([{
            "provider_name": "sina_finance", "stock_code": "00005", "ex_date": d2,
            "action_type": "qfq_factor", "split_ratio": 1.0 / 0.95, "cash_dividend": None,
            "raw_factor": 1.0, "description": "div",
        }]))

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"stock_code": "00005", "tr_status": "adjusted_qfq", "raw_rows": 2, "adjusted_rows": 2}]).to_csv(
        settings.reports_dir / "tr_verified_adjustment_policy_v2.csv", index=False
    )

    summary = export_data_product(settings, output_dir=out_root, version="v1.0.0", policy_version="policy_v2")
    bundle = out_root / "v1.0.0"
    assert summary["raw_rows"] == 2
    assert summary["tr_verified_rows"] == 2
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0.0"
    assert manifest["dataset_version"] == "v1.0.0"
    assert "tr_verified_coverage" in manifest["tables"]

    # Verify SHA-256 checksums match actual Parquet bytes.
    for meta in manifest["tables"].values():
        p = bundle / meta["file"]
        assert p.exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"]

    # Verify downstream read-only consumption via DuckDB without locking source DB.
    con = duckdb.connect()
    joined = con.execute(
        f"SELECT a.stock_code, a.close AS tr_close, r.close AS raw_close, a.amount "
        f"FROM '{bundle / 'daily_bars_tr_verified.parquet'}' a "
        f"JOIN '{bundle / 'daily_bars_raw.parquet'}' r USING (stock_code, trade_date) "
        f"ORDER BY a.trade_date"
    ).df()
    assert joined["stock_code"].unique().tolist() == ["00005"]
    assert joined["tr_close"].tolist() == [95.0, 95.0]
    assert joined["raw_close"].tolist() == [100.0, 95.0]
    assert joined["amount"].tolist() == [1000000.0, 1900000.0]

    # Existing version directory must not be overwritten silently.
    with pytest.raises(FileExistsError):
        export_data_product(settings, output_dir=out_root, version="v1.0.0", policy_version="policy_v2")


def test_cli_build_triple_barrier_and_export_data_product(tmp_path, monkeypatch):
    monkeypatch.setenv("HKROCKET_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HKROCKET_DB_PATH", raising=False)
    monkeypatch.delenv("HKROCKET_RAW_DIR", raising=False)
    monkeypatch.delenv("HKROCKET_REPORTS_DIR", raising=False)

    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2026, 11, 2), date(2026, 11, 25))
    rows = [
        {"stock_code": "00005", "trade_date": d, "open": 1.0, "high": 1.35 if i == 3 else 1.10, "low": 0.98, "close": 1.1, "volume": 10000, "amount": 11000.0, "turnover_rate": 0.1}
        for i, d in enumerate(sessions[:10])
    ]
    db_path = tmp_path / "research.duckdb"
    raw_dir = tmp_path / "raw"
    with DuckDBStore(db_path, raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00005"], "name": ["HSBC"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([400], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        store.save_bars(pd.DataFrame(rows), "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")
        adj = pd.DataFrame([{**r, "currency": "HKD", "provider_used": "tr_verified_qfq"} for r in rows])
        store.replace_adjusted_daily_bars_scope(adj, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2")

    parser = build_parser()
    assert _run(parser.parse_args([
        "build-triple-barrier", "--source", "canonical", "--policy-version", "policy_v2",
        "--adjustment", "tr_verified", "--ordinary-only", "--horizons", "5",
        "--profit-take", "0.30", "--stop-loss", "-0.15",
    ])) == 0
    assert _run(parser.parse_args([
        "export-data-product", "--output-dir", str(tmp_path / "dp"), "--version", "vtest",
        "--policy-version", "policy_v2",
    ])) == 0

    with DuckDBStore(db_path, raw_dir) as store:
        tb = store.query_df("SELECT barrier_outcome, barrier_label FROM triple_barrier_labels ORDER BY signal_date LIMIT 1")
        assert tb.iloc[0]["barrier_outcome"] == "upper_hit"
        assert int(tb.iloc[0]["barrier_label"]) == 1
    assert (tmp_path / "dp" / "vtest" / "manifest.json").exists()
    assert (tmp_path / "dp" / "vtest" / "daily_bars_tr_verified.parquet").exists()


def test_export_data_product_rejects_traversal_versions(tmp_path):
    settings = _settings(tmp_path)
    out_root = tmp_path / "dist" / "hk_market_data"
    for bad in ("", "   ", ".", "..", "...", "._-"):
        with pytest.raises(ValueError, match="Invalid data product version tag"):
            export_data_product(settings, output_dir=out_root, version=bad, overwrite=True)
    assert not out_root.exists()


def test_export_data_product_atomic_overwrite_and_allow_missing_tr_readme(tmp_path):
    settings = _settings(tmp_path)
    out_root = tmp_path / "dist" / "hk_market_data"
    d1 = date(2026, 12, 14)
    cal = HKEXCalendar()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00005"], "name": ["HSBC"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([400], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        store.save_trading_calendar(cal.build_calendar_frame(d1, d1))
        store.save_bars(
            pd.DataFrame([{
                "stock_code": "00005", "trade_date": d1,
                "open": 100.0, "high": 102.0, "low": 99.0, "close": 100.0,
                "volume": 10000, "amount": 1000000.0, "turnover_rate": 0.1,
            }]),
            "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2",
        )

    # First export WITH audit CSV creates tr_verified_coverage.parquet.
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    audit_csv = settings.reports_dir / "tr_verified_adjustment_policy_v2.csv"
    pd.DataFrame([{"stock_code": "00005", "tr_status": "adjusted_qfq", "raw_rows": 1, "adjusted_rows": 1}]).to_csv(
        audit_csv, index=False
    )
    export_data_product(
        settings, output_dir=out_root, version="vraw", policy_version="policy_v2",
        require_tr_verified=False,
    )
    bundle = out_root / "vraw"
    assert (bundle / "tr_verified_coverage.parquet").exists()
    assert not (bundle / "daily_bars_tr_verified.parquet").exists()
    readme_raw = (bundle / "README.md").read_text(encoding="utf-8")
    assert "daily_bars_tr_verified.parquet" not in readme_raw
    manifest_raw = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_raw["delisting_status_available"] is False

    # Second export with overwrite=True and NO audit CSV must remove stale tr_verified_coverage.parquet.
    audit_csv.unlink()
    export_data_product(
        settings, output_dir=out_root, version="vraw", policy_version="policy_v2",
        require_tr_verified=False, overwrite=True,
    )
    assert not (bundle / "tr_verified_coverage.parquet").exists()
    manifest_after = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert "tr_verified_coverage" not in manifest_after["tables"]


def test_reclassify_and_export_excludes_drs_ss_keeps_pf_and_s(tmp_path):
    settings = _settings(tmp_path)
    out_root = tmp_path / "dist" / "hk_market_data"
    d1 = date(2026, 12, 14)
    cal = HKEXCalendar()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        # Simulate stale security_master where -DRS and -SS were wrongly stored as ordinary_candidate.
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["06228", "06823", "01432", "09988"],
                "name": ["MERDEKAGOLD-DRS", "HKT-SS", "CHINASHENGMU-PF", "BABA-SW"],
                "board": ["Main Board"] * 4,
                "security_category": ["Ordinary Share", "Equity", "Ordinary Shares", "Equity"],
                "instrument_type": ["ordinary_candidate"] * 4,
                "board_lot": pd.Series([100, 1000, 1000, 100], dtype="Int64"),
                "currency": ["HKD"] * 4,
            }),
            d1, "hkex_securities_list", "current_survivors_backfill",
        )
        store.save_trading_calendar(cal.build_calendar_frame(d1, d1))
        bars = pd.DataFrame([
            {
                "stock_code": c, "trade_date": d1,
                "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                "volume": 10000, "amount": 100000.0, "turnover_rate": 0.1,
            }
            for c in ("06228", "06823", "01432", "09988")
        ])
        store.save_bars(bars, "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")

    # Export MUST fail closed before reclassify-securities runs.
    with pytest.raises(ValueError, match="reclassify-securities"):
        export_data_product(
            settings, output_dir=out_root, version="vbad", policy_version="policy_v2",
            require_tr_verified=False, ordinary_only=True,
        )

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        dry = store.reclassify_security_master(dry_run=True)
        assert dry["type_changes_count"] == 2
        assert dry["rows_updated"] == 0
        applied = store.reclassify_security_master(dry_run=False)
        assert applied["type_changes_count"] == 2
        assert applied["rows_updated"] == 2
        sm = store.query_df("SELECT stock_code, instrument_type, is_secondary_listing, public_float_shortfall_current FROM security_master ORDER BY stock_code")
        assert len(sm) == 4  # Audit preservation: nothing deleted!
        type_map = dict(zip(sm["stock_code"], sm["instrument_type"]))
        assert type_map == {
            "01432": "ordinary_candidate",
            "06228": "depositary_receipt",
            "06823": "stapled_security",
            "09988": "ordinary_candidate",
        }

    res = export_data_product(
        settings, output_dir=out_root, version="vclean", policy_version="policy_v2",
        require_tr_verified=False, ordinary_only=True,
    )
    from pathlib import Path

    sec_df = pd.read_parquet(Path(res["bundle_dir"]) / "securities.parquet")
    assert set(sec_df["stock_code"]) == {"01432", "09988"}
    pf_map = dict(zip(sec_df["stock_code"], sec_df["public_float_shortfall_current"]))
    sl_map = dict(zip(sec_df["stock_code"], sec_df["is_secondary_listing"]))
    assert pf_map == {"01432": True, "09988": False}
    assert sl_map == {"01432": False, "09988": True}


