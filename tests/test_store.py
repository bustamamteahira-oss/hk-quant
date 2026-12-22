import duckdb
import pandas as pd

from hkrocket.storage.duckdb_store import DuckDBStore


def _universe(name="Test Holdings"):
    return pd.DataFrame({
        "stock_code": ["00001"], "name": [name],
        "board": ["unknown"], "instrument_type": ["ordinary_candidate"],
    })


def _bar(day, close=1.1):
    return pd.DataFrame({
        "stock_code": ["00001"], "trade_date": [pd.Timestamp(day).date()],
        "open": [1.0], "high": [1.2], "low": [0.9], "close": [close],
        "volume": [1000], "amount": [1100.0], "turnover_rate": [None],
    })


def test_store_universe_bars_and_ingestion_state(tmp_path):
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.save_universe(_universe(), pd.Timestamp("2024-01-02").date(), "test", "current_survivors_backfill")
        assert store.get_universe() == ["00001"]
        assert store.save_bars(_bar("2024-01-02"), "test") == 1
        assert store.latest_bar_date("00001", "test").isoformat() == "2024-01-02"
        store.set_ingestion_state(
            "00001", "test", "success", rows=1,
            first_date=pd.Timestamp("2024-01-02").date(),
            last_date=pd.Timestamp("2024-01-02").date(),
        )
        assert store.get_ingestion_status("00001", "test") == "success"


def test_partial_historical_upsert_does_not_delete_later_rows(tmp_path):
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.save_bars(pd.concat([
            _bar("2010-01-04", 1.0),
            _bar("2025-01-02", 2.0),
        ], ignore_index=True), "test")
        store.save_bars(_bar("2010-01-04", 1.5), "test")
        rows = store.query_df(
            "SELECT trade_date, close FROM daily_bars WHERE stock_code = '00001' ORDER BY trade_date"
        )
        assert rows.trade_date.dt.date.tolist() == [
            pd.Timestamp("2010-01-04").date(), pd.Timestamp("2025-01-02").date()
        ]
        assert rows.close.tolist() == [1.5, 2.0]


def test_universe_snapshot_is_idempotent_for_same_date_and_source(tmp_path):
    snapshot_date = pd.Timestamp("2024-01-02").date()
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.save_universe(_universe("Old Name"), snapshot_date, "test", "current_survivors_backfill")
        store.save_universe(_universe("New Name"), snapshot_date, "test", "current_survivors_backfill")
        result = store.query_df(
            "SELECT name FROM universe_snapshot WHERE snapshot_date = ? AND source = ?",
            [snapshot_date, "test"],
        )
        assert len(result) == 1
        assert result.iloc[0]["name"] == "New Name"


def test_failure_status_preserves_previous_successful_coverage(tmp_path):
    start = pd.Timestamp("2020-01-02").date()
    end = pd.Timestamp("2025-01-02").date()
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.set_ingestion_state("00001", "test", "success", rows=123, first_date=start, last_date=end)
        store.set_ingestion_state("00001", "test", "failed", last_error="temporary error")
        row = store.query_df(
            "SELECT status, rows, first_date, last_date, last_error FROM ingestion_state "
            "WHERE stock_code = '00001' AND source = 'test' AND adjustment_type = 'raw'"
        ).iloc[0]
        assert row.status == "failed"
        assert row.rows == 123
        assert row.first_date.date() == start
        assert row.last_date.date() == end
        assert row.last_error == "temporary error"


def test_default_universe_retains_review_required_but_strict_filter_excludes_it(tmp_path):
    snapshot = pd.DataFrame({
        "stock_code": ["00001", "10001"],
        "name": ["Ordinary", "Unclassified instrument"],
        "board": ["unknown", "unknown"],
        "instrument_type": ["ordinary_candidate", "review_required"],
    })
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.save_universe(snapshot, pd.Timestamp("2024-01-02").date(), "test", "current_survivors_backfill")
        assert store.get_universe(include_unknown=True) == ["00001", "10001"]
        assert store.get_universe(include_unknown=False) == ["00001"]


def test_ingestion_status_is_separate_for_each_adjustment_type(tmp_path):
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.set_ingestion_state("00001", "test", "success", rows=100, adjustment_type="raw")
        store.set_ingestion_state("00001", "test", "failed", rows=0, adjustment_type="qfq")
        assert store.get_ingestion_status("00001", "test", "raw") == "success"
        assert store.get_ingestion_status("00001", "test", "qfq") == "failed"


def test_legacy_ingestion_state_schema_migrates_to_raw_adjustment(tmp_path):
    db_path = tmp_path / "legacy.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute("""
        CREATE TABLE ingestion_state (
            stock_code VARCHAR, source VARCHAR, status VARCHAR, rows BIGINT,
            first_date DATE, last_date DATE, last_error VARCHAR, updated_at TIMESTAMP,
            PRIMARY KEY (stock_code, source)
        )
    """)
    conn.execute(
        "INSERT INTO ingestion_state VALUES ('00001', 'test', 'success', 7, DATE '2020-01-01', DATE '2020-02-01', NULL, TIMESTAMP '2024-01-01 00:00:00')"
    )
    conn.close()

    with DuckDBStore(db_path, tmp_path / "raw") as store:
        assert store.get_ingestion_status("00001", "test", "raw") == "success"
        assert store.get_ingestion_status("00001", "test", "qfq") is None
        columns = store.query_df("PRAGMA table_info('ingestion_state')")["name"].tolist()
        assert "adjustment_type" in columns


def test_universe_persists_optional_hkex_listing_metadata(tmp_path):
    snapshot = pd.DataFrame(
        {
            "stock_code": ["00005"],
            "name": ["HSBC Holdings"],
            "board": ["Main Board"],
            "instrument_type": ["ordinary_candidate"],
            "security_category": ["Equity"],
            "board_lot": pd.Series([400], dtype="Int64"),
            "isin": ["GB0005405286"],
            "currency": ["HKD"],
        }
    )
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.save_universe(
            snapshot, pd.Timestamp("2024-01-02").date(), "hkex", "current_survivors_backfill"
        )
        row = store.query_df(
            "SELECT security_category, board_lot, isin, currency FROM security_master "
            "WHERE stock_code = '00005'"
        ).iloc[0]
        assert row.security_category == "Equity"
        assert row.board_lot == 400
        assert row["isin"] == "GB0005405286"
        assert row.currency == "HKD"


def test_bar_store_tracks_actual_provider_used_by_auto_route(tmp_path):
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.save_bars(
            _bar("2024-01-02"),
            "hk_auto",
            provider_used="tencent_finance",
        )
        result = store.query_df(
            "SELECT source, provider_used FROM daily_bars WHERE stock_code = '00001'"
        ).iloc[0]
        assert result.source == "hk_auto"
        assert result.provider_used == "tencent_finance"


def test_legacy_daily_bars_schema_migrates_with_provider_provenance_column(tmp_path):
    db_path = tmp_path / "legacy_bars.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE daily_bars (
            stock_code VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume BIGINT, amount DOUBLE, turnover_rate DOUBLE, adjustment_type VARCHAR,
            source VARCHAR, pulled_at TIMESTAMP
        )
        """
    )
    conn.close()
    with DuckDBStore(db_path, tmp_path / "raw") as store:
        columns = store.query_df("PRAGMA table_info('daily_bars')")["name"].tolist()
        assert "provider_used" in columns
        assert store.save_bars(
            _bar("2024-01-02"), "hk_auto", provider_used="akshare_sina"
        ) == 1


def test_scalar_reads_release_duckdb_connection_before_next_upsert(tmp_path):
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.set_ingestion_state("00001", "test", "success", rows=1)
        assert store.get_ingestion_status("00001", "test") == "success"

        # The status lookup must not leave an unfinished result on the shared connection.
        assert store.save_bars(_bar("2024-01-02"), "test") == 1

        # The max-date lookup must also fully consume its result before another write.
        assert store.latest_bar_date("00001", "test").isoformat() == "2024-01-02"
        assert store.save_bars(_bar("2024-01-03"), "test") == 1


def test_ingestion_state_requested_range_union_and_disjoint_reset(tmp_path):
    from datetime import date

    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=10,
            first_date=date(2024, 1, 2), last_date=date(2024, 12, 31),
            requested_start_date=date(2024, 1, 1), requested_end_date=date(2024, 12, 31),
        )
        # Contiguous/overlapping expansion merges the covered interval.
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=20,
            first_date=date(2024, 1, 2), last_date=date(2026, 12, 22),
            requested_start_date=date(2024, 12, 1), requested_end_date=date(2026, 12, 22),
        )
        row = store.query_df(
            "SELECT requested_start_date, requested_end_date FROM ingestion_state WHERE stock_code = '00001'"
        ).iloc[0]
        assert pd.Timestamp(row["requested_start_date"]).date() == date(2024, 1, 1)
        assert pd.Timestamp(row["requested_end_date"]).date() == date(2026, 12, 22)

        # Later failure with NULL requested bounds preserves existing coverage.
        store.set_ingestion_state("00001", "tencent_finance", "failed", last_error="boom")
        row2 = store.query_df(
            "SELECT requested_start_date, requested_end_date FROM ingestion_state WHERE stock_code = '00001'"
        ).iloc[0]
        assert pd.Timestamp(row2["requested_start_date"]).date() == date(2024, 1, 1)
        assert pd.Timestamp(row2["requested_end_date"]).date() == date(2026, 12, 22)

        # Disjoint pull (2020) does NOT bridge the 2021..2023 gap.
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=5,
            first_date=date(2020, 1, 2), last_date=date(2020, 12, 31),
            requested_start_date=date(2020, 1, 1), requested_end_date=date(2020, 12, 31),
        )
        row3 = store.query_df(
            "SELECT requested_start_date, requested_end_date FROM ingestion_state WHERE stock_code = '00001'"
        ).iloc[0]
        assert pd.Timestamp(row3["requested_start_date"]).date() == date(2020, 1, 1)
        assert pd.Timestamp(row3["requested_end_date"]).date() == date(2020, 12, 31)


def test_save_provider_bars_500_501_2000_code_join_equivalence(tmp_path):
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        # Seed 5 extra unrelated securities on the same trade_date to confirm JOIN filters properly.
        unrelated = pd.DataFrame([
            {
                "stock_code": f"9{i:04d}", "trade_date": pd.Timestamp("2026-12-21").date(),
                "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0,
                "volume": 100, "amount": 100.0, "turnover_rate": 0.01,
            }
            for i in range(5)
        ])
        assert store.save_provider_bars(unrelated, "hkex_daily_quotations", "raw", currency="HKD") == 5

        for batch_size in (500, 501, 2000):
            batch = pd.DataFrame([
                {
                    "stock_code": f"{i:05d}", "trade_date": pd.Timestamp("2026-12-21").date(),
                    "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                    "volume": 1000, "amount": 10200.0, "turnover_rate": 0.1,
                }
                for i in range(batch_size)
            ])
            inserted_first = store.save_provider_bars(batch, "hkex_daily_quotations", "raw", currency="HKD")
            # 500 inserts 500 new; 501 inserts 00500 + appends revert (10.9->10.2) for 00499;
            # 2000 inserts 1499 new + appends revert (10.9->10.2) for 00500.
            expected_new = {500: 500, 501: 2, 2000: 1500}[batch_size]
            assert inserted_first == expected_new
            # Re-saving identical batch must be a complete no-op on both IN (<=500) and JOIN (>500) paths.
            assert store.save_provider_bars(batch, "hkex_daily_quotations", "raw", currency="HKD") == 0
            # Revising a single code must append exactly 1 new version with incremented version_num.
            revised = batch.copy()
            target_code = f"{batch_size - 1:05d}"
            revised.loc[revised["stock_code"] == target_code, "close"] = 10.9
            assert store.save_provider_bars(revised, "hkex_daily_quotations", "raw", currency="HKD") == 1
            ver = store.query_df(
                "SELECT version_num FROM provider_daily_bars_latest "
                "WHERE provider_name = 'hkex_daily_quotations' AND stock_code = ?",
                [target_code],
            ).iloc[0, 0]
            assert int(ver) == 2
        unrelated_max_ver = store.query_df(
            "SELECT MAX(version_num) FROM provider_daily_bars_latest "
            "WHERE provider_name = 'hkex_daily_quotations' AND stock_code LIKE '9%'"
        ).iloc[0, 0]
        assert int(unrelated_max_ver) == 1


def test_ingestion_state_merges_across_weekend_and_holiday(tmp_path):
    from datetime import date

    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        # Friday 2026-12-18 + Monday 2026-12-21 (weekend only, zero missing XHKG sessions) must merge.
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=10,
            requested_start_date=date(2020, 1, 1), requested_end_date=date(2026, 12, 18),
        )
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=1,
            requested_start_date=date(2026, 12, 21), requested_end_date=date(2026, 12, 21),
        )
        row = store.query_df(
            "SELECT requested_start_date, requested_end_date FROM ingestion_state WHERE stock_code = '00001'"
        ).iloc[0]
        assert pd.Timestamp(row["requested_start_date"]).date() == date(2020, 1, 1)
        assert pd.Timestamp(row["requested_end_date"]).date() == date(2026, 12, 21)

        # Christmas Eve Thu 2026-12-24 + Mon 2026-12-28 (Fri Xmas holiday + weekend) must also merge.
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=3,
            requested_start_date=date(2026, 12, 22), requested_end_date=date(2026, 12, 24),
        )
        store.set_ingestion_state(
            "00001", "tencent_finance", "success", rows=1,
            requested_start_date=date(2026, 12, 28), requested_end_date=date(2026, 12, 28),
        )
        row2 = store.query_df(
            "SELECT requested_start_date, requested_end_date FROM ingestion_state WHERE stock_code = '00001'"
        ).iloc[0]
        assert pd.Timestamp(row2["requested_start_date"]).date() == date(2020, 1, 1)
        assert pd.Timestamp(row2["requested_end_date"]).date() == date(2026, 12, 28)


def test_save_canonical_bars_purge_scope_and_reconcile_over_500_codes(tmp_path):
    from datetime import date

    from hkrocket.ingestion.reconcile import reconcile_bars

    codes_505 = [f"{i + 1:05d}" for i in range(505)]
    purge_501 = codes_505[:501]
    settings = type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
        },
    )()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": codes_505,
                "name": [f"S{c}" for c in codes_505],
                "board": ["Main Board"] * len(codes_505),
                "instrument_type": ["ordinary_candidate"] * len(codes_505),
                "currency": ["HKD"] * len(codes_505),
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        bars = pd.DataFrame([
            {
                "stock_code": c, "trade_date": date(2026, 12, 18),
                "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                "volume": 1000, "amount": 10200.0, "turnover_rate": 0.1,
            }
            for c in codes_505
        ])
        store.save_bars(bars, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")

    # Reconcile all 505 (>500) using both requested_codes=None and explicit >500 list.
    s_all = reconcile_bars(settings, build_canonical=True, report_tag="all505")
    assert s_all["canonical_rows"] == 505
    s_sub = reconcile_bars(settings, stock_codes=purge_501, build_canonical=True, report_tag="sub501")
    assert s_sub["canonical_rows"] == 501

    # Purge 501 codes via empty save_canonical_bars; remaining 4 codes must stay intact.
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_canonical_bars(
            pd.DataFrame(), sync_to_daily_bars=True, policy_version="policy_v1",
            purge_scope=(purge_501, None, None, "raw"),
        )
        rem_canon = int(store.query_df("SELECT COUNT(*) FROM canonical_daily_bars").iloc[0, 0])
        rem_daily = int(store.query_df("SELECT COUNT(*) FROM daily_bars WHERE source = 'canonical'").iloc[0, 0])
    assert rem_canon == 4
    assert rem_daily == 4


