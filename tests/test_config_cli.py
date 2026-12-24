import yaml

from hkrocket.cli import _provider_name, build_parser
from hkrocket.config import load_settings


def test_source_aliases_map_to_storage_names():
    assert _provider_name("akshare") == "akshare_eastmoney"
    assert _provider_name("akshare_eastmoney") == "akshare_eastmoney"
    assert _provider_name("sina") == "akshare_sina"
    assert _provider_name("auto") == "hk_auto"
    assert _provider_name("tencent") == "tencent_finance"
    assert _provider_name("tickflow") == "tickflow_free"
    assert _provider_name("stooq") == "stooq_archive"
    assert _provider_name("369") == "provider_369"
    assert _provider_name("provider_369") == "provider_369"


def test_all_data_commands_accept_short_source_aliases():
    parser = build_parser()
    for command in ("sync-universe", "backfill-bars", "update-daily", "audit-bars", "build-features", "build-labels"):
        args = parser.parse_args([command, "--source", "auto"])
        assert args.source == "auto"
        args = parser.parse_args([command, "--source", "akshare"])
        assert args.source == "akshare"

def test_import_webbsite_quotes_cli_requires_issue_id():
    parser = build_parser()
    args = parser.parse_args(
        ["import-webbsite-quotes", "--file", "pricesd.csv", "--issue-id", "3601", "--dry-run"]
    )
    assert args.command == "import-webbsite-quotes"
    assert args.issue_id == 3601
    assert args.source == "webbsite_ccby"
    assert args.dry_run


def test_import_webbsite_registry_cli_accepts_file_and_dry_run():
    parser = build_parser()
    args = parser.parse_args(
        ["import-webbsite-registry", "--file", "registry.csv", "--dry-run"]
    )
    assert args.command == "import-webbsite-registry"
    assert args.file == "registry.csv"
    assert args.source == "webbsite_ccby"
    assert args.dry_run


def test_config_reads_features_adjustment_and_default_source(tmp_path):
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(yaml.safe_dump({
        "project": {"default_source": "369"},
        "provider": {"default_start_date": "2001-01-01", "adjustment": "qfq"},
        "features": {
            "rolling_windows": [20, 60],
            "horizons": [10, 30],
            "event_cooldown_sessions": 7,
        },
    }), encoding="utf-8")
    settings = load_settings(config_path)
    assert settings.default_source == "369"
    assert settings.default_start_date == "2001-01-01"
    assert settings.adjustment == "qfq"
    assert settings.rolling_windows == (20, 60)
    assert settings.horizons == (10, 30)
    assert settings.event_cooldown_sessions == 7


def test_data_dir_environment_override_relocates_database_and_raw_dir(tmp_path, monkeypatch):
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(yaml.safe_dump({
        "data": {
            "directory": "./data",
            "database": "./data/research.duckdb",
            "raw_directory": "./data/raw",
            "reports_directory": "./reports",
        },
    }), encoding="utf-8")
    root = tmp_path / "custom-data"
    monkeypatch.setenv("HKROCKET_DATA_DIR", str(root))
    monkeypatch.delenv("HKROCKET_DB_PATH", raising=False)
    monkeypatch.delenv("HKROCKET_RAW_DIR", raising=False)
    monkeypatch.delenv("HKROCKET_REPORTS_DIR", raising=False)
    settings = load_settings(config_path)
    assert settings.db_path == root / "research.duckdb"
    assert settings.raw_dir == root / "raw"
    assert settings.reports_dir == root / "reports"



def test_validation_batch_and_manifest_scoped_cli_arguments():
    parser = build_parser()
    batch = parser.parse_args([
        "prepare-validation-batch", "--size", "50", "--seed", "20261222"
    ])
    assert batch.command == "prepare-validation-batch"
    assert batch.size == 50
    assert batch.seed == 20261222

    backfill = parser.parse_args([
        "backfill-bars", "--codes-file", "reports/validation_batch_50.csv",
        "--source", "auto",
    ])
    assert backfill.codes_file == "reports/validation_batch_50.csv"

    audit = parser.parse_args([
        "audit-bars", "--codes-file", "reports/validation_batch_50.csv",
        "--source", "auto",
    ])
    assert audit.codes_file == "reports/validation_batch_50.csv"


def test_phase1_sources_and_cli_subcommands():
    assert _provider_name("yahoo") == "yahoo_finance"
    assert _provider_name("canonical") == "canonical"
    parser = build_parser()
    hkex_args = parser.parse_args([
        "sync-hkex-quotations", "--start", "2026-12-14", "--end", "2026-12-18", "--boards", "main,gem"
    ])
    assert hkex_args.command == "sync-hkex-quotations"
    assert hkex_args.boards == "main,gem"

    reconcile_args = parser.parse_args(["reconcile-bars", "--build-canonical", "--allow-unlisted"])
    assert reconcile_args.command == "reconcile-bars"
    assert reconcile_args.build_canonical
    assert reconcile_args.allow_unlisted

    factor_args = parser.parse_args(["sync-factors", "--limit", "5"])
    assert factor_args.command == "sync-factors"
    assert factor_args.limit == 5


def test_sync_hkex_quotations_cli_defaults_end_date(tmp_path, monkeypatch):
    from datetime import date

    from hkrocket import cli

    captured = []

    def _fake_sync(settings, *, start_date, end_date, **kwargs):
        captured.append((start_date, end_date, kwargs.get("local_dir")))
        return {"files_processed": 0}

    monkeypatch.setenv("HKROCKET_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "hong_kong_today", lambda: date(2026, 12, 24))
    monkeypatch.setattr(cli, "sync_hkex_quotations", _fake_sync)

    parser = build_parser()
    online_args = parser.parse_args(["sync-hkex-quotations", "--start", "2026-12-14"])
    assert cli._run(online_args) == 0
    local_args = parser.parse_args(["sync-hkex-quotations", "--start", "2026-12-14", "--from-dir", str(tmp_path)])
    assert cli._run(local_args) == 0

    assert captured[0] == (date(2026, 12, 14), date(2026, 12, 24), None)
    assert captured[1] == (date(2026, 12, 14), None, str(tmp_path))


def test_build_labels_cli_wires_xhkg_calendar_and_session_gap(tmp_path, monkeypatch):
    from datetime import date

    import pandas as pd

    from hkrocket.cli import _run
    from hkrocket.storage.duckdb_store import DuckDBStore

    monkeypatch.setenv("HKROCKET_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HKROCKET_DB_PATH", raising=False)
    monkeypatch.delenv("HKROCKET_RAW_DIR", raising=False)
    monkeypatch.delenv("HKROCKET_REPORTS_DIR", raising=False)

    # Stock 00700:
    # - 2026-12-14 -> 2026-12-17: 3 calendar days, 3 XHKG sessions (gap=3 > 2 -> flagged)
    # - 2026-12-24 -> 2026-12-28: 4 calendar days across Xmas, 1 XHKG session (gap=1 <= 1 -> valid!)
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        bars = pd.DataFrame([
            {"stock_code": "00700", "trade_date": date(2026, 12, 14), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000, "amount": 100000.0, "turnover_rate": 0.1},
            {"stock_code": "00700", "trade_date": date(2026, 12, 17), "open": 100.0, "high": 110.0, "low": 99.0, "close": 108.0, "volume": 1000, "amount": 108000.0, "turnover_rate": 0.1},
            {"stock_code": "00700", "trade_date": date(2026, 12, 24), "open": 108.0, "high": 110.0, "low": 107.0, "close": 109.0, "volume": 1000, "amount": 109000.0, "turnover_rate": 0.1},
            {"stock_code": "00700", "trade_date": date(2026, 12, 28), "open": 110.0, "high": 121.0, "low": 109.0, "close": 120.0, "volume": 1000, "amount": 120000.0, "turnover_rate": 0.1},
        ])
        store.save_bars(bars, "canonical", "raw", provider_used="tencent_finance", currency="HKD", mirror_provider_table=False)

    parser = build_parser()
    # With --max-entry-session-gap 1:
    # - signal 2026-12-14 -> entry 2026-12-17 has session distance 3 (>1) => suspended_or_gap_entry
    # - signal 2026-12-24 -> entry 2026-12-28 has session distance 1 (<=1, Xmas closed!) => complete_raw_unadjusted
    args = parser.parse_args([
        "build-labels", "--source", "canonical", "--horizons", "1", "--max-entry-session-gap", "1",
    ])
    assert _run(args) == 0

    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        lbl = store.query_df(
            "SELECT signal_date, entry_date, label_status FROM forward_labels ORDER BY signal_date"
        )
        statuses = dict(zip(pd.to_datetime(lbl["signal_date"]).dt.date, lbl["label_status"]))
        assert statuses[date(2026, 12, 14)] == "suspended_or_gap_entry"
        assert statuses[date(2026, 12, 24)] == "complete_raw_unadjusted"
        cal = store.query_df("SELECT COUNT(*) AS n, SUM(CASE WHEN is_approximate THEN 1 ELSE 0 END) AS approx FROM trading_calendar")
        assert int(cal.iloc[0]["n"]) > 0
        assert int(cal.iloc[0]["approx"]) == 0


def test_event_study_cli_uses_xhkg_calendar_and_isolates_policy_version(tmp_path, monkeypatch):
    from datetime import date

    import pandas as pd
    import pytest

    from hkrocket.calendar import HKEXCalendar
    from hkrocket.cli import _run
    from hkrocket.storage.duckdb_store import DuckDBStore

    monkeypatch.setenv("HKROCKET_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HKROCKET_DB_PATH", raising=False)
    monkeypatch.delenv("HKROCKET_RAW_DIR", raising=False)
    monkeypatch.delenv("HKROCKET_REPORTS_DIR", raising=False)

    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2026, 6, 1), date(2026, 6, 30))
    # Drop sessions[5] from ALL securities so feature-derived index compresses gap 10 -> 9!
    kept_sessions = [d for i, d in enumerate(sessions[:11]) if i != 5]
    event_a, event_b = sessions[0], sessions[10]

    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00700"], "name": ["TENCENT"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([100], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 6, 30), "hkex_securities_list", "current_survivors_backfill",
        )
        feats_v1 = pd.DataFrame([
            {"stock_code": "00700", "trade_date": d, "amount_ratio_1d": 3.0 if d in (event_a, event_b) else 1.0, "return_1d": 0.05 if d in (event_a, event_b) else 0.0}
            for d in kept_sessions
        ])
        labels_v1 = pd.DataFrame([
            {
                "stock_code": "00700", "signal_date": d, "horizon": 20, "mfe": 0.40, "mae": -0.05,
                "label_status": "complete_raw_unadjusted", "window_coverage_ratio": 1.0,
            }
            for d in (event_a, event_b)
        ])
        labels_v2 = labels_v1.copy()
        labels_v2["mfe"] = 0.05  # Distinct policy_v2 outcome to verify isolation.
        store.replace_derived_table_scope("daily_features", feats_v1, "canonical", "raw", policy_version="policy_v1")
        store.replace_derived_table_scope("forward_labels", labels_v1, "canonical", "raw", policy_version="policy_v1")
        store.replace_derived_table_scope("daily_features", feats_v1, "canonical", "raw", policy_version="policy_v2")
        store.replace_derived_table_scope("forward_labels", labels_v2, "canonical", "raw", policy_version="policy_v2")

    parser = build_parser()
    # True XHKG session distance between sessions[0] and sessions[10] is 10 >= cooldown 10 -> 2 events!
    args_v1 = parser.parse_args([
        "event-study", "--source", "canonical", "--policy-version", "policy_v1",
        "--horizon", "20", "--cooldown", "10",
    ])
    assert _run(args_v1) == 0
    df_v1 = pd.read_csv(tmp_path / "reports" / "event_study_latest.csv")
    assert int(df_v1.iloc[0]["event_count"]) == 2
    assert float(df_v1.iloc[0]["hit30_rate"]) == 1.0
    md_v1 = (tmp_path / "reports" / "event_study_latest.md").read_text(encoding="utf-8")
    assert "policy_v1" in md_v1
    assert "exchange_calendars:XHKG" in md_v1

    args_v2 = parser.parse_args([
        "event-study", "--source", "canonical", "--policy-version", "policy_v2",
        "--horizon", "20", "--cooldown", "10",
    ])
    assert _run(args_v2) == 0
    df_v2 = pd.read_csv(tmp_path / "reports" / "event_study_latest.csv")
    assert int(df_v2.iloc[0]["event_count"]) == 2
    assert float(df_v2.iloc[0]["hit30_rate"]) == 0.0

    bad = parser.parse_args(["event-study", "--source", "tencent", "--policy-version", "policy_v2"])
    with pytest.raises(SystemExit, match="canonical"):
        _run(bad)
