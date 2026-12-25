from datetime import date

import pandas as pd

from hkrocket.ingestion.reconcile import reconcile_bars
from hkrocket.providers.sina_factors import parse_sina_factor_js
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


def test_parse_sina_factor_js_preserves_1900_anchor_and_ignores_trailing_comment():
    raw_js = (
        'var hk08218qfq={"total":3,"data":['
        '{"d":"2020-08-03", "f":"1"},'
        '{"d":"2015-07-15", "f":"20"},'
        '{"d":"1900-01-01", "f":"5"}]}\n'
        "/* base64 comment tail */"
    )
    df = parse_sina_factor_js(raw_js, "08218", kind="qfq")
    assert len(df) == 3
    assert df["ex_date"].tolist() == [date(1900, 1, 1), date(2015, 7, 15), date(2020, 8, 3)]
    assert df["action_type"].tolist() == ["qfq_anchor", "qfq_factor", "qfq_factor"]
    assert pd.isna(df.iloc[0]["split_ratio"])
    assert abs(df.iloc[1]["split_ratio"] - 4.0) < 1e-9
    assert abs(df.iloc[2]["split_ratio"] - 0.05) < 1e-9


def test_sync_sina_factors_local_dir_offline(tmp_path):
    from hkrocket.ingestion.reconcile import sync_sina_factors

    settings = _settings(tmp_path)
    factor_dir = tmp_path / "sina_factors"
    factor_dir.mkdir(parents=True)
    (factor_dir / "08218_qfq.js").write_text(
        'var hk08218qfq={"total":3,"data":['
        '{"d":"2020-08-03","f":"1"},'
        '{"d":"2015-07-15","f":"20"},'
        '{"d":"1900-01-01","f":"5"}]}\n/* tail */',
        encoding="utf-8",
    )
    (factor_dir / "08218_hfq.js").write_text(
        'var hk08218hfq={"total":2,"data":['
        '{"d":"2020-08-03","f":"0.2","c":"0"},'
        '{"d":"1900-01-01","f":"1","c":"0"}]}',
        encoding="utf-8",
    )
    (factor_dir / "00700_qfq.js").write_text(
        'var hk00700qfq={"total":1,"data":[{"d":"1900-01-01","f":"1"}]}',
        encoding="utf-8",
    )
    (factor_dir / "ignore_me.js").write_text("var x=1;", encoding="utf-8")

    dry = sync_sina_factors(settings, local_dir=factor_dir, dry_run=True)
    assert dry["files_matched"] == 3 and dry["securities"] == 2

    res = sync_sina_factors(settings, stock_codes=["08218"], local_dir=factor_dir)
    assert res["mode"] == "local_dir"
    assert res["securities"] == 1
    assert res["files_processed"] == 2
    assert res["events_saved"] == 5
    assert res["failed"] == 0

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        ca = store.query_df(
            "SELECT stock_code, action_type, raw_factor FROM corporate_action_events ORDER BY stock_code, action_type, ex_date"
        )
        assert set(ca["stock_code"]) == {"08218"}
        assert sorted(ca["action_type"].tolist()) == [
            "hfq_anchor", "hfq_factor", "qfq_anchor", "qfq_factor", "qfq_factor",
        ]


def test_reconcile_blocks_zero_volume_non_positive_ohlc_fallback_placeholder(tmp_path):
    settings = _settings(tmp_path)
    d_bad = date(2026, 1, 5)
    d_bad_posvol = date(2026, 1, 8)
    d_hkex = date(2026, 1, 6)
    d_good = date(2026, 1, 7)

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00864"], "name": ["WING LEE"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([2000], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        sn_bars = pd.DataFrame([
            # Classic Sina placeholder row: O=H=L=0, close>0, volume=0 -> must be blocked.
            {"stock_code": "00864", "trade_date": d_bad, "open": 0.0, "high": 0.0, "low": 0.0, "close": 0.43, "volume": 0, "amount": 0.0, "turnover_rate": None},
            # Positive-volume Sina glitch row (like 01712 2021-03-31): O=H=L=0, close>0, volume>0 -> must be blocked.
            {"stock_code": "00864", "trade_date": d_bad_posvol, "open": 0.0, "high": 0.0, "low": 0.0, "close": 1.99, "volume": 1250000, "amount": 2375000.0, "turnover_rate": None},
            # Day where Sina has placeholder, but HKEX official has close>0 and NULL O/H/L (valid nominal day).
            {"stock_code": "00864", "trade_date": d_hkex, "open": 0.0, "high": 0.0, "low": 0.0, "close": 0.43, "volume": 0, "amount": 0.0, "turnover_rate": None},
            # Normal valid day.
            {"stock_code": "00864", "trade_date": d_good, "open": 0.43, "high": 0.45, "low": 0.42, "close": 0.44, "volume": 4000, "amount": 1760.0, "turnover_rate": None},
        ])
        hk_bars = pd.DataFrame([
            {"stock_code": "00864", "trade_date": d_hkex, "open": None, "high": None, "low": None, "close": 0.43, "volume": 0, "amount": 0.0, "turnover_rate": None},
        ])
        store.save_bars(sn_bars, "akshare_sina", "raw", provider_used="akshare_sina", currency="HKD")
        store.save_bars(hk_bars, "hkex_daily_quotations", "raw", provider_used="hkex_daily_quotations", currency="HKD")

    reconcile_bars(settings, stock_codes=["00864"], policy_version="policy_v2", build_canonical=True, report_tag="ph")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        canon = store.query_df(
            "SELECT trade_date, primary_provider, close FROM canonical_daily_bars WHERE policy_version='policy_v2' ORDER BY trade_date"
        )
        canon["trade_date"] = pd.to_datetime(canon["trade_date"]).dt.date
        assert canon["trade_date"].tolist() == [d_hkex, d_good]
        assert canon.iloc[0]["primary_provider"] == "hkex_daily_quotations"
        assert canon.iloc[1]["primary_provider"] == "akshare_sina"


def test_reconcile_quarantines_invalid_ohlc_and_non_hkex_nominal_close(tmp_path):
    settings = _settings(tmp_path)
    d_bad_hl = date(2026, 2, 2)
    d_nom_vendor = date(2026, 2, 3)
    d_nom_hkex = date(2026, 2, 4)

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00999"], "name": ["STRICT TEST"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([1000], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        tc_bars = pd.DataFrame([
            # Broken OHLC (open > high, high < low) -> MUST be quarantined, NOT admitted via lenient fallback!
            {"stock_code": "00999", "trade_date": d_bad_hl, "open": 5.0, "high": 3.0, "low": 4.0, "close": 3.5, "volume": 1000, "amount": 3500.0, "turnover_rate": None},
            # Non-HKEX vendor with close outside [low, high] -> MUST NOT use HKEX nominal exception!
            {"stock_code": "00999", "trade_date": d_nom_vendor, "open": 4.0, "high": 4.1, "low": 3.9, "close": 4.8, "volume": 1000, "amount": 4800.0, "turnover_rate": None},
        ])
        d_nom_posvol = date(2026, 2, 5)
        hk_bars = pd.DataFrame([
            # Official HKEX nominal close outside [low, high] with valid open inside [low, high] -> allowed!
            {"stock_code": "00999", "trade_date": d_nom_hkex, "open": 4.0, "high": 4.1, "low": 3.9, "close": 4.3, "volume": 1000, "amount": 4000.0, "turnover_rate": None},
            # Official HKEX nominal-only (O/H/L=NULL) WITH positive board-lot volume -> MUST be quarantined!
            {"stock_code": "00999", "trade_date": d_nom_posvol, "open": None, "high": None, "low": None, "close": 4.3, "volume": 50000, "amount": 215000.0, "turnover_rate": None},
        ])
        store.save_bars(tc_bars, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")
        store.save_bars(hk_bars, "hkex_daily_quotations", "raw", provider_used="hkex_daily_quotations", currency="HKD")

    reconcile_bars(settings, stock_codes=["00999"], policy_version="policy_v2", build_canonical=True, report_tag="strict")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        canon = store.query_df(
            "SELECT trade_date, primary_provider, selection_reason FROM canonical_daily_bars WHERE policy_version='policy_v2' ORDER BY trade_date"
        )
        canon["trade_date"] = pd.to_datetime(canon["trade_date"]).dt.date
        assert canon["trade_date"].tolist() == [d_nom_hkex]
        assert canon.iloc[0]["primary_provider"] == "hkex_daily_quotations"


def test_provider_daily_bars_are_immutable_across_providers_and_reconcile_conflicts(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["08218"],
                "name": ["ECHO INT HOLD"],
                "board": ["GEM"],
                "instrument_type": ["ordinary_candidate"],
                "board_lot": pd.Series([12000], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21),
            "hkex_securities_list",
            "current_survivors_backfill",
        )
        # Day 1 (2025-12-04): odd-lot rounding (400 shares in Tencent, amount=0 vs Yahoo vol=0)
        # Day 2 (2026-03-17): consistent active trade across Tencent and Yahoo
        # Day 3 (2026-03-19): nominal close outside [low, high]
        # Day 4 (2026-05-12): zero-vs-positive activity conflict (288000 vs 0)
        # Day 5 (2026-12-18): official HKEX TRADING SUSPENDED
        tx_bars = pd.DataFrame([
            {"stock_code": "08218", "trade_date": date(2025, 12, 4), "open": 0.118, "high": 0.118, "low": 0.118, "close": 0.118, "volume": 400, "amount": 0.0, "turnover_rate": 0.0},
            {"stock_code": "08218", "trade_date": date(2026, 3, 17), "open": 0.120, "high": 0.249, "low": 0.120, "close": 0.198, "volume": 750800, "amount": 135000.0, "turnover_rate": 0.11},
            {"stock_code": "08218", "trade_date": date(2026, 3, 19), "open": 0.132, "high": 0.132, "low": 0.130, "close": 0.125, "volume": 60000, "amount": 7800.0, "turnover_rate": 0.01},
            {"stock_code": "08218", "trade_date": date(2026, 5, 12), "open": 0.120, "high": 0.120, "low": 0.102, "close": 0.103, "volume": 288000, "amount": 30900.0, "turnover_rate": 0.04},
            {"stock_code": "08218", "trade_date": date(2026, 12, 18), "open": 0.070, "high": 0.070, "low": 0.070, "close": 0.070, "volume": 0, "amount": 0.0, "turnover_rate": 0.0},
        ])
        yh_bars = pd.DataFrame([
            {"stock_code": "08218", "trade_date": date(2025, 12, 4), "open": 0.118, "high": 0.118, "low": 0.118, "close": 0.118, "volume": 0, "amount": None, "turnover_rate": None},
            {"stock_code": "08218", "trade_date": date(2026, 3, 17), "open": 0.120, "high": 0.249, "low": 0.120, "close": 0.198, "volume": 750800, "amount": None, "turnover_rate": None},
            {"stock_code": "08218", "trade_date": date(2026, 3, 19), "open": 0.132, "high": 0.132, "low": 0.130, "close": 0.125, "volume": 60000, "amount": None, "turnover_rate": None},
            {"stock_code": "08218", "trade_date": date(2026, 5, 12), "open": 0.120, "high": 0.120, "low": 0.120, "close": 0.103, "volume": 0, "amount": None, "turnover_rate": None},
            {"stock_code": "08218", "trade_date": date(2026, 12, 18), "open": 0.070, "high": 0.070, "low": 0.070, "close": 0.070, "volume": 0, "amount": None, "turnover_rate": None},
        ])
        store.save_bars(tx_bars, "tencent_finance", "raw", provider_used="tencent_finance")
        store.save_bars(yh_bars, "yahoo_finance", "raw", provider_used="yahoo_finance")
        store.save_hkex_official_quotes(pd.DataFrame([
            {
                "trade_date": date(2026, 12, 18), "board": "GEM", "stock_code": "08218",
                "stock_name": "ECHO INT HOLD", "currency": "HKD", "suspended": True,
                "prev_close": None, "open": None, "high": None, "low": None, "close": None,
                "bid": None, "ask": None, "volume": 0, "odd_lot_volume": 0, "amount": 0.0,
                "raw_file_path": "raw/e_G261218.htm",
            }
        ]))
        # Both providers must coexist in provider_daily_bars without overwriting.
        pcounts = store.query_df(
            "SELECT provider_name, COUNT(*) AS n FROM provider_daily_bars GROUP BY provider_name ORDER BY provider_name"
        )
        assert dict(zip(pcounts["provider_name"], pcounts["n"])) == {
            "tencent_finance": 5,
            "yahoo_finance": 5,
        }

    summary = reconcile_bars(settings, stock_codes=["08218"], build_canonical=True, report_tag="unit")
    assert summary["rows_audited"] == 5
    assert summary["canonical_rows"] == 5
    counts = summary["conflict_counts"]
    assert counts["odd_lot_or_sub50hkd_rounding"] == 1
    assert counts["consistent_active"] == 1
    assert counts["nominal_close_vs_trade_range"] == 1
    assert counts["activity_conflict_zero_vs_positive"] == 1
    assert counts["confirmed_suspended"] == 1

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        canon = store.query_df(
            "SELECT trade_date, primary_provider, amount_provider, suspended, is_odd_lot_only, nominal_close_outside_hl "
            "FROM canonical_daily_bars ORDER BY trade_date"
        )
        assert len(canon) == 5
        assert bool(canon.iloc[0]["is_odd_lot_only"])
        assert bool(canon.iloc[2]["nominal_close_outside_hl"])
        assert bool(canon.iloc[4]["suspended"])
        # Confirmed suspended day must NOT leak into daily_bars canonical research view.
        canon_daily = store.query_df(
            "SELECT trade_date FROM daily_bars WHERE source = 'canonical' ORDER BY trade_date"
        )
        assert len(canon_daily) == 4


def test_provider_daily_bars_append_only_versions_and_legacy_migration(tmp_path):
    import hashlib
    import time

    db_path = tmp_path / "legacy.duckdb"
    raw_dir = tmp_path / "raw"
    raw_file = raw_dir / "tencent_finance" / "bars" / "00700.json"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = b'{"code":0,"v":1}'
    raw_file.write_bytes(raw_bytes)
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()

    # Create a legacy provider_daily_bars table without observation_id to verify migration.
    import duckdb

    conn = duckdb.connect(str(db_path))
    conn.execute("""
        CREATE TABLE provider_daily_bars (
            provider_name VARCHAR NOT NULL,
            stock_code VARCHAR NOT NULL,
            trade_date DATE NOT NULL,
            adjustment_type VARCHAR NOT NULL DEFAULT 'raw',
            currency VARCHAR DEFAULT 'HKD',
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, adj_close DOUBLE,
            volume BIGINT, amount DOUBLE, turnover_rate DOUBLE, suspended BOOLEAN,
            raw_file_path VARCHAR, logical_source VARCHAR, pulled_at TIMESTAMP NOT NULL,
            PRIMARY KEY (provider_name, stock_code, trade_date, adjustment_type)
        )
    """)
    conn.execute("""
        INSERT INTO provider_daily_bars VALUES (
            'tencent_finance', '00700', DATE '2026-03-17', 'raw', 'HKD',
            100.0, 102.0, 99.0, 101.0, NULL, 1000, 101000.0, 0.1, FALSE,
            ?, 'tencent_finance', TIMESTAMP '2026-03-18 00:00:00'
        )
    """, [str(raw_file)])
    conn.close()

    with DuckDBStore(db_path, raw_dir) as store:
        mig = store.query_df(
            "SELECT version_num, close, raw_file_sha256, pulled_at FROM provider_daily_bars"
        )
        assert len(mig) == 1
        assert int(mig.iloc[0]["version_num"]) == 1
        assert mig.iloc[0]["raw_file_sha256"] == expected_sha
        orig_pulled = mig.iloc[0]["pulled_at"]

        # Re-saving identical observation must be a no-op and preserve original pulled_at.
        same = pd.DataFrame([{
            "stock_code": "00700", "trade_date": date(2026, 3, 17),
            "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0,
            "volume": 1000, "amount": 101000.0, "turnover_rate": 0.1, "suspended": False,
        }])
        assert store.save_provider_bars(
            same, "tencent_finance", "raw", currency="HKD", raw_file_path=str(raw_file)
        ) == 0
        after_same = store.query_df("SELECT version_num, pulled_at FROM provider_daily_bars")
        assert len(after_same) == 1
        assert after_same.iloc[0]["pulled_at"] == orig_pulled

        # Revised value appends version 2 without deleting version 1.
        time.sleep(0.01)
        rev = same.copy()
        rev["close"] = 101.5
        assert store.save_provider_bars(
            rev, "tencent_finance", "raw", currency="HKD", raw_file_path=str(raw_file)
        ) == 1

        # Reverting back to 101.0 appends version 3 (history preserved).
        assert store.save_provider_bars(
            same, "tencent_finance", "raw", currency="HKD", raw_file_path=str(raw_file)
        ) == 1

        hist = store.query_df(
            "SELECT version_num, close FROM provider_daily_bars ORDER BY version_num"
        )
        assert hist["version_num"].tolist() == [1, 2, 3]
        assert hist["close"].tolist() == [101.0, 101.5, 101.0]
        latest = store.query_df("SELECT version_num, close FROM provider_daily_bars_latest")
        assert len(latest) == 1
        assert int(latest.iloc[0]["version_num"]) == 3


def test_canonical_active_to_suspended_and_currency_exclusions(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["08218", "80700", "00700", "00005"],
                "name": ["ECHO", "TENCENT-R", "TENCENT", "HSBC"],
                "board": ["GEM", "Main Board", "Main Board", "Main Board"],
                "instrument_type": ["ordinary_candidate"] * 4,
                "board_lot": pd.Series([12000, 100, 100, 400], dtype="Int64"),
                "currency": ["HKD", "RMB", "HKD", "HKD"],
            }),
            date(2026, 12, 21),
            "hkex_securities_list",
            "current_survivors_backfill",
        )
        # Active HKD bars for 08218, 00700, 00005; non-HKD RMB bar for 80700.
        bars_tx = pd.DataFrame([
            {"stock_code": "08218", "trade_date": date(2026, 12, 18), "open": 0.07, "high": 0.07, "low": 0.07, "close": 0.07, "volume": 12000, "amount": 800.0, "turnover_rate": 0.01},
            {"stock_code": "00700", "trade_date": date(2026, 12, 18), "open": 400.0, "high": 405.0, "low": 398.0, "close": 402.0, "volume": 100000, "amount": 40200000.0, "turnover_rate": 0.1},
            {"stock_code": "00005", "trade_date": date(2026, 12, 18), "open": 70.0, "high": 71.0, "low": 69.5, "close": 70.5, "volume": 50000, "amount": 3525000.0, "turnover_rate": 0.05},
        ])
        store.save_bars(bars_tx, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")
        rmb_bar = pd.DataFrame([
            {"stock_code": "80700", "trade_date": date(2026, 12, 18), "open": 360.0, "high": 365.0, "low": 358.0, "close": 362.0, "volume": 1000, "amount": 362000.0, "turnover_rate": 0.01},
        ])
        store.save_bars(rmb_bar, "tencent_finance", "raw", provider_used="tencent_finance", currency="RMB")

    # Initial build: 08218, 00700, 00005 enter canonical; 80700 (RMB) must be excluded.
    s1 = reconcile_bars(settings, build_canonical=True, report_tag="step1")
    assert s1["skipped_non_hkd"] == 1
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        c1 = store.query_df("SELECT stock_code, currency FROM canonical_daily_bars ORDER BY stock_code")
        assert c1["stock_code"].tolist() == ["00005", "00700", "08218"]
        d1 = store.query_df("SELECT stock_code, currency FROM daily_bars WHERE source = 'canonical' ORDER BY stock_code")
        assert d1["stock_code"].tolist() == ["00005", "00700", "08218"]
        assert set(d1["currency"].tolist()) == {"HKD"}

        # Now: 08218 becomes officially SUSPENDED, 00700 gains a conflicting USD quote,
        # and 00005 has an official HKEX RMB currency mismatch.
        store.save_hkex_official_quotes(pd.DataFrame([
            {
                "trade_date": date(2026, 12, 18), "board": "GEM", "stock_code": "08218",
                "stock_name": "ECHO", "currency": "HKD", "suspended": True,
                "prev_close": None, "open": None, "high": None, "low": None, "close": None,
                "bid": None, "ask": None, "volume": 0, "odd_lot_volume": 0, "amount": 0.0,
                "raw_file_path": "raw/e_G261218.htm",
            },
            {
                "trade_date": date(2026, 12, 18), "board": "Main Board", "stock_code": "00005",
                "stock_name": "HSBC", "currency": "RMB", "suspended": False,
                "prev_close": 70.0, "open": 70.0, "high": 71.0, "low": 69.5, "close": 70.5,
                "bid": 70.4, "ask": 70.5, "volume": 50000, "odd_lot_volume": 0, "amount": 3525000.0,
                "raw_file_path": "raw/d261218e.htm",
            },
        ]))
        usd_conflict = pd.DataFrame([
            {"stock_code": "00700", "trade_date": date(2026, 12, 18), "open": 51.0, "high": 52.0, "low": 50.5, "close": 51.5, "volume": 100000, "amount": None, "turnover_rate": None},
        ])
        store.save_bars(usd_conflict, "yahoo_finance", "raw", provider_used="yahoo_finance", currency="USD")

    s2 = reconcile_bars(settings, build_canonical=True, report_tag="step2")
    assert s2["skipped_non_hkd"] == 3
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        c2 = store.query_df("SELECT stock_code, suspended FROM canonical_daily_bars ORDER BY stock_code")
        assert c2["stock_code"].tolist() == ["08218"]
        assert bool(c2.iloc[0]["suspended"]) is True
        # Stale active rows for 08218, 00700, 00005 must all be purged from daily_bars.
        d2 = store.query_df("SELECT stock_code FROM daily_bars WHERE source = 'canonical'")
        assert d2.empty


def test_save_canonical_bars_direct_transition_to_suspended_clears_daily_bar(tmp_path):
    with DuckDBStore(tmp_path / "direct.duckdb", tmp_path / "raw") as store:
        active = pd.DataFrame([{
            "stock_code": "08218", "trade_date": date(2026, 12, 18), "adjustment_type": "raw",
            "currency": "HKD", "open": 0.07, "high": 0.07, "low": 0.07, "close": 0.07,
            "volume": 12000, "amount": 840.0, "turnover_rate": 0.01, "suspended": False,
            "is_zero_trade": False, "is_odd_lot_only": False, "nominal_close_outside_hl": False,
            "primary_provider": "tencent_finance", "amount_provider": "tencent_finance",
            "selection_reason": "policy_v1:priority_tencent_finance",
        }])
        store.save_canonical_bars(active)
        assert len(store.query_df("SELECT * FROM daily_bars WHERE source = 'canonical'")) == 1

        suspended = active.copy()
        suspended["open"] = None
        suspended["high"] = None
        suspended["low"] = None
        suspended["close"] = None
        suspended["volume"] = 0
        suspended["suspended"] = True
        store.save_canonical_bars(suspended)
        assert store.query_df("SELECT * FROM daily_bars WHERE source = 'canonical'").empty
        canon = store.query_df("SELECT suspended FROM canonical_daily_bars")
        assert len(canon) == 1 and bool(canon.iloc[0]["suspended"]) is True


def test_cross_source_audit_isolated_by_adjustment_type(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00700"], "name": ["TENCENT"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([100], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        raw_bar = pd.DataFrame([{
            "stock_code": "00700", "trade_date": date(2026, 12, 18),
            "open": 400.0, "high": 405.0, "low": 398.0, "close": 402.0,
            "volume": 10000, "amount": 4020000.0, "turnover_rate": 0.1,
        }])
        qfq_bar = raw_bar.copy()
        qfq_bar["close"] = 380.0
        store.save_bars(raw_bar, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")
        store.save_bars(qfq_bar, "tencent_finance", "qfq", provider_used="tencent_finance", currency="HKD")

    reconcile_bars(settings, stock_codes=["00700"], adjustment_type="raw", build_canonical=True, report_tag="r")
    reconcile_bars(settings, stock_codes=["00700"], adjustment_type="qfq", build_canonical=True, report_tag="q")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        aud = store.query_df(
            "SELECT adjustment_type, close_min FROM cross_source_audit ORDER BY adjustment_type"
        )
        assert aud["adjustment_type"].tolist() == ["qfq", "raw"]
        assert aud["close_min"].tolist() == [380.0, 402.0]


def test_zero_amount_vs_positive_amount_conflict_and_upgrade(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["08218"], "name": ["ECHO"], "board": ["GEM"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([12000], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        # Sina (primary priority) reports suspicious amount=0 on positive board-lot volume;
        # Tencent reports matching volume with positive amount=2000.
        sina_bad = pd.DataFrame([{
            "stock_code": "08218", "trade_date": date(2026, 12, 18),
            "open": 0.10, "high": 0.10, "low": 0.10, "close": 0.10,
            "volume": 20000, "amount": 0.0, "turnover_rate": 0.01,
        }])
        tc_good = pd.DataFrame([{
            "stock_code": "08218", "trade_date": date(2026, 12, 18),
            "open": 0.10, "high": 0.10, "low": 0.10, "close": 0.10,
            "volume": 20000, "amount": 2000.0, "turnover_rate": 0.01,
        }])
        store.save_bars(sina_bad, "akshare_sina", "raw", provider_used="akshare_sina", currency="HKD")
        store.save_bars(tc_good, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")

    summary = reconcile_bars(settings, stock_codes=["08218"], build_canonical=True, report_tag="amt")
    assert summary["conflict_counts"].get("amount_conflict_zero_vs_positive") == 1
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        canon = store.query_df(
            "SELECT primary_provider, amount_provider, amount, primary_observation_id, amount_observation_id, selection_reason "
            "FROM canonical_daily_bars"
        )
        row = canon.iloc[0]
        assert row["primary_provider"] == "akshare_sina"
        assert row["amount_provider"] == "tencent_finance"
        assert float(row["amount"]) == 2000.0
        assert row["primary_observation_id"] != row["amount_observation_id"]
        assert "amount_upgrade_from_tencent_finance" in row["selection_reason"]


def test_canonical_preserves_multiple_policy_versions_and_observation_ids(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00700"], "name": ["TENCENT"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([100], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        bar = pd.DataFrame([{
            "stock_code": "00700", "trade_date": date(2026, 12, 18),
            "open": 400.0, "high": 405.0, "low": 398.0, "close": 402.0,
            "volume": 10000, "amount": 4020000.0, "turnover_rate": 0.1,
        }])
        store.save_bars(bar, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")
        obs_id = store.query_df("SELECT observation_id FROM provider_daily_bars_latest").iloc[0, 0]

    reconcile_bars(settings, stock_codes=["00700"], policy_version="policy_v1", build_canonical=True, report_tag="v1")
    reconcile_bars(settings, stock_codes=["00700"], policy_version="policy_v2", build_canonical=True, report_tag="v2")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        canon = store.query_df(
            "SELECT policy_version, primary_observation_id, primary_version_num "
            "FROM canonical_daily_bars ORDER BY policy_version"
        )
        assert canon["policy_version"].tolist() == ["policy_v1", "policy_v2"]
        assert canon["primary_observation_id"].tolist() == [obs_id, obs_id]
        assert canon["primary_version_num"].tolist() == [1, 1]
        dbars = store.query_df(
            "SELECT policy_version FROM daily_bars WHERE source = 'canonical' ORDER BY policy_version"
        )
        assert dbars["policy_version"].tolist() == ["policy_v1", "policy_v2"]
        f_v1 = pd.DataFrame([{"stock_code": "00700", "trade_date": date(2026, 12, 18), "return_1d": 0.05}])
        f_v2 = pd.DataFrame([{"stock_code": "00700", "trade_date": date(2026, 12, 18), "return_1d": 0.09}])
        store.replace_derived_table_scope("daily_features", f_v1, "canonical", "raw", policy_version="policy_v1")
        store.replace_derived_table_scope("daily_features", f_v2, "canonical", "raw", policy_version="policy_v2")
        feats = store.query_df("SELECT policy_version, return_1d FROM daily_features ORDER BY policy_version")
        assert feats["policy_version"].tolist() == ["policy_v1", "policy_v2"]
        assert feats["return_1d"].tolist() == [0.05, 0.09]


def test_raw_file_sha_change_appends_version_and_migration_handles_nan(tmp_path):
    import duckdb

    db_path = tmp_path / "nan_legacy.duckdb"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    conn.execute("""
        CREATE TABLE provider_daily_bars (
            provider_name VARCHAR NOT NULL,
            stock_code VARCHAR NOT NULL,
            trade_date DATE NOT NULL,
            adjustment_type VARCHAR NOT NULL DEFAULT 'raw',
            currency VARCHAR,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, adj_close DOUBLE,
            volume BIGINT, amount DOUBLE, turnover_rate DOUBLE, suspended BOOLEAN,
            raw_file_path VARCHAR, logical_source VARCHAR, pulled_at TIMESTAMP NOT NULL,
            PRIMARY KEY (provider_name, stock_code, trade_date, adjustment_type)
        )
    """)
    conn.execute("""
        INSERT INTO provider_daily_bars VALUES (
            'tencent_finance', '00700', DATE '2026-12-18', 'raw', NULL,
            400.0, 405.0, 398.0, 402.0, NULL, 1000, 402000.0, 0.1, FALSE,
            NULL, 'tencent_finance', TIMESTAMP '2026-12-18 09:00:00'
        )
    """)
    conn.close()

    file_v1 = raw_dir / "v1.json"
    file_v2 = raw_dir / "v2.json"
    file_v1.write_bytes(b'{"payload":"v1"}')
    file_v2.write_bytes(b'{"payload":"v2"}')

    with DuckDBStore(db_path, raw_dir) as store:
        mig = store.query_df("SELECT currency, raw_file_path, raw_file_sha256 FROM provider_daily_bars")
        assert len(mig) == 1
        assert pd.isna(mig.iloc[0]["currency"])
        assert pd.isna(mig.iloc[0]["raw_file_sha256"])

        same_bar = pd.DataFrame([{
            "stock_code": "00700", "trade_date": date(2026, 12, 18),
            "open": 400.0, "high": 405.0, "low": 398.0, "close": 402.0,
            "volume": 1000, "amount": 402000.0, "turnover_rate": 0.1, "suspended": False,
        }])
        # Same normalized OHLCV with v1 raw file SHA appends version 2 (raw SHA changed NULL -> v1).
        assert store.save_provider_bars(same_bar, "tencent_finance", "raw", raw_file_path=str(file_v1)) == 1
        # Exact same normalized OHLCV and exact same raw file SHA is a no-op.
        assert store.save_provider_bars(same_bar, "tencent_finance", "raw", raw_file_path=str(file_v1)) == 0
        # Same normalized OHLCV with DIFFERENT raw file SHA appends version 3.
        assert store.save_provider_bars(same_bar, "tencent_finance", "raw", raw_file_path=str(file_v2)) == 1
        hist = store.query_df("SELECT version_num, raw_file_path FROM provider_daily_bars ORDER BY version_num")
        assert hist["version_num"].tolist() == [1, 2, 3]
        assert hist.iloc[2]["raw_file_path"] == str(file_v2)


def test_reconcile_purges_missing_or_empty_codes_and_blocks_unknown_currency(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        # Unknown currency security (no security_master entry, currency=None everywhere).
        unk_bar = pd.DataFrame([{
            "stock_code": "09998", "trade_date": date(2026, 12, 18),
            "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0,
            "volume": 1000, "amount": 1000.0, "turnover_rate": 0.01,
        }])
        store.save_bars(unk_bar, "tencent_finance", "raw", provider_used="tencent_finance", currency=None)

        # Seed a stale canonical bar for 09999 (which has NO provider observations).
        stale_canon = pd.DataFrame([{
            "stock_code": "09999", "trade_date": date(2026, 12, 18), "adjustment_type": "raw",
            "policy_version": "policy_v1", "currency": "HKD", "open": 2.0, "high": 2.1, "low": 1.9,
            "close": 2.0, "volume": 5000, "amount": 10000.0, "turnover_rate": 0.01,
            "suspended": False, "is_zero_trade": False, "is_odd_lot_only": False,
            "nominal_close_outside_hl": False, "primary_provider": "tencent_finance",
            "amount_provider": "tencent_finance", "selection_reason": "seed",
        }])
        store.save_canonical_bars(stale_canon, policy_version="policy_v1")

    # Partial missing code (09999 absent from provider_daily_bars) + unknown currency (09998).
    res = reconcile_bars(settings, stock_codes=["09998", "09999"], build_canonical=True, report_tag="unk")
    assert res["skipped_non_hkd"] == 1
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        assert store.query_df("SELECT * FROM canonical_daily_bars").empty
        assert store.query_df("SELECT * FROM daily_bars WHERE source = 'canonical'").empty

        # Re-seed 09999 and reconcile when pbars is completely empty.
        store.save_canonical_bars(stale_canon, policy_version="policy_v1")
        assert len(store.query_df("SELECT * FROM canonical_daily_bars")) == 1
    res_empty = reconcile_bars(settings, stock_codes=["09999"], build_canonical=True, report_tag="emp")
    assert res_empty["rows_audited"] == 0
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        assert store.query_df("SELECT * FROM canonical_daily_bars").empty
        assert store.query_df("SELECT * FROM daily_bars WHERE source = 'canonical'").empty


def test_reconcile_excludes_non_session_dates_from_canonical(tmp_path):
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00700"], "name": ["TENCENT"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([100], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        # 2026-12-19 is a Saturday (non-XHKG session); 2026-12-21 is a valid Monday session.
        bars = pd.DataFrame([
            {
                "stock_code": "00700", "trade_date": date(2026, 12, 19),
                "open": 400.0, "high": 405.0, "low": 398.0, "close": 402.0,
                "volume": 10000, "amount": 4020000.0, "turnover_rate": 0.1,
            },
            {
                "stock_code": "00700", "trade_date": date(2026, 12, 21),
                "open": 402.0, "high": 406.0, "low": 400.0, "close": 404.0,
                "volume": 10000, "amount": 4040000.0, "turnover_rate": 0.1,
            },
        ])
        store.save_bars(bars, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")
        stale_sat = pd.DataFrame([{
            "stock_code": "00700", "trade_date": date(2026, 12, 19), "adjustment_type": "raw",
            "policy_version": "policy_v1", "currency": "HKD", "open": 400.0, "high": 405.0,
            "low": 398.0, "close": 402.0, "volume": 10000, "amount": 4020000.0, "turnover_rate": 0.1,
            "suspended": False, "is_zero_trade": False, "is_odd_lot_only": False,
            "nominal_close_outside_hl": False, "primary_provider": "tencent_finance",
            "amount_provider": "tencent_finance", "selection_reason": "stale_seed",
        }])
        store.save_canonical_bars(stale_sat, policy_version="policy_v1")

    res = reconcile_bars(settings, stock_codes=["00700"], build_canonical=True, report_tag="nonsess")
    assert res["skipped_non_session"] == 1
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        audit = store.query_df(
            "SELECT trade_date, is_hkex_session, conflict_type FROM cross_source_audit ORDER BY trade_date"
        )
        audit["trade_date"] = pd.to_datetime(audit["trade_date"]).dt.date
        assert audit.loc[audit["trade_date"] == date(2026, 12, 19), "conflict_type"].iloc[0] == "non_session_date"
        assert not bool(audit.loc[audit["trade_date"] == date(2026, 12, 19), "is_hkex_session"].iloc[0])
        canon_dates = pd.to_datetime(
            store.query_df("SELECT trade_date FROM canonical_daily_bars")["trade_date"]
        ).dt.date.tolist()
        daily_dates = pd.to_datetime(
            store.query_df("SELECT trade_date FROM daily_bars WHERE source = 'canonical'")["trade_date"]
        ).dt.date.tolist()
        assert canon_dates == [date(2026, 12, 21)]
        assert daily_dates == [date(2026, 12, 21)]


def test_policy_v2_prefers_tencent_on_price_mismatch_and_preserves_policy_v1(tmp_path):
    settings = _settings(tmp_path)
    d_shifted = date(2021, 4, 27)
    d_inrange = date(2021, 3, 26)
    d_nominal = date(2021, 6, 1)
    d_hkex = date(2026, 12, 14)

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["08191", "08402"],
                "name": ["HONG WEI ASIA", "PLATEAU TL"],
                "board": ["GEM", "GEM"],
                "instrument_type": ["ordinary_candidate", "ordinary_candidate"],
                "board_lot": pd.Series([6000, 5000], dtype="Int64"),
                "currency": ["HKD", "HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        tc_bars = pd.DataFrame([
            # 08191 2021-04-27: Tencent valid O=H=L=C=0.199; Sina stale close=0.167 outside H/L.
            {"stock_code": "08191", "trade_date": d_shifted, "open": 0.199, "high": 0.199, "low": 0.199, "close": 0.199, "volume": 12000, "amount": 2400.0, "turnover_rate": 0.1},
            # 08402 2021-03-26: Tencent close=1.79; Sina close=1.37 (both inside [1.37, 1.79]).
            {"stock_code": "08402", "trade_date": d_inrange, "open": 1.39, "high": 1.79, "low": 1.37, "close": 1.79, "volume": 4145000, "amount": 6349800.0, "turnover_rate": 1.0},
            # Genuine nominal close outside H/L where BOTH providers agree on close=0.125.
            {"stock_code": "08191", "trade_date": d_nominal, "open": 0.132, "high": 0.132, "low": 0.125, "close": 0.125, "volume": 20000, "amount": 2600.0, "turnover_rate": 0.1},
            # Day with complete HKEX official quote AND price_mismatch between Sina and Tencent.
            {"stock_code": "08402", "trade_date": d_hkex, "open": 1.00, "high": 1.05, "low": 0.95, "close": 1.02, "volume": 10000, "amount": 10000.0, "turnover_rate": 0.1},
        ])
        sn_bars = pd.DataFrame([
            {"stock_code": "08191", "trade_date": d_shifted, "open": 0.199, "high": 0.199, "low": 0.199, "close": 0.167, "volume": 12000, "amount": 2388.0, "turnover_rate": None},
            {"stock_code": "08402", "trade_date": d_inrange, "open": 1.39, "high": 1.79, "low": 1.37, "close": 1.37, "volume": 4145000, "amount": 6349810.0, "turnover_rate": None},
            {"stock_code": "08191", "trade_date": d_nominal, "open": 0.132, "high": 0.132, "low": 0.130, "close": 0.125, "volume": 20000, "amount": 2620.0, "turnover_rate": None},
            {"stock_code": "08402", "trade_date": d_hkex, "open": 1.00, "high": 1.05, "low": 0.95, "close": 0.90, "volume": 10000, "amount": 9900.0, "turnover_rate": None},
        ])
        hk_bars = pd.DataFrame([
            {"stock_code": "08402", "trade_date": d_hkex, "open": 1.00, "high": 1.06, "low": 0.95, "close": 1.03, "volume": 10000, "amount": 10100.0, "turnover_rate": None},
        ])
        store.save_bars(tc_bars, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")
        store.save_bars(sn_bars, "akshare_sina", "raw", provider_used="akshare_sina", currency="HKD")
        store.save_bars(hk_bars, "hkex_daily_quotations", "raw", provider_used="hkex_daily_quotations", currency="HKD")

    reconcile_bars(settings, policy_version="policy_v1", build_canonical=True, report_tag="v1")
    reconcile_bars(settings, policy_version="policy_v2", build_canonical=True, report_tag="v2")

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        c = store.query_df(
            "SELECT policy_version, stock_code, trade_date, primary_provider, close, selection_reason "
            "FROM canonical_daily_bars ORDER BY policy_version, stock_code, trade_date"
        )
        c["trade_date"] = pd.to_datetime(c["trade_date"]).dt.date

        def pick(pv, code, td):
            return c[(c["policy_version"] == pv) & (c["stock_code"] == code) & (c["trade_date"] == td)].iloc[0]

        # Strict OHLC validation rejects Sina's stale price_mismatch close=0.167 outside [0.199, 0.199] even in policy_v1;
        # d_inrange (where both providers satisfy low <= O/C <= high) stays akshare_sina in policy_v1.
        assert pick("policy_v1", "08191", d_shifted)["primary_provider"] == "tencent_finance"
        assert pick("policy_v1", "08402", d_inrange)["primary_provider"] == "akshare_sina"

        # policy_v2 selects valid Tencent OHLC on both price_mismatch rows.
        r1 = pick("policy_v2", "08191", d_shifted)
        assert r1["primary_provider"] == "tencent_finance"
        assert abs(r1["close"] - 0.199) < 1e-9
        assert r1["selection_reason"] == "policy_v2:price_mismatch_prefer_tencent_finance"

        r2 = pick("policy_v2", "08402", d_inrange)
        assert r2["primary_provider"] == "tencent_finance"
        assert abs(r2["close"] - 1.79) < 1e-9

        # policy_v2 still preserves Sina's executed [low, high] when close agrees (nominal_close_vs_trade_range).
        r3 = pick("policy_v2", "08191", d_nominal)
        assert r3["primary_provider"] == "akshare_sina"

        # policy_v2 still prefers complete HKEX official quote #1 even during price_mismatch.
        r4 = pick("policy_v2", "08402", d_hkex)
        assert r4["primary_provider"] == "hkex_daily_quotations"
        assert abs(r4["close"] - 1.03) < 1e-9


def test_reconcile_and_cli_ordinary_only_excludes_non_ordinary_securities(tmp_path, monkeypatch):
    from hkrocket.cli import _run, build_parser

    settings = _settings(tmp_path)
    monkeypatch.setenv("HKROCKET_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HKROCKET_DB_PATH", raising=False)
    monkeypatch.delenv("HKROCKET_RAW_DIR", raising=False)
    monkeypatch.delenv("HKROCKET_REPORTS_DIR", raising=False)

    td = date(2026, 12, 14)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00700", "12345", "04338", "02977", "00080"],
                "name": ["TENCENT", "WARRANT", "MICROSOFT-T", "CIL GROUP-4K", "CAI CORP"],
                "board": ["Main Board", "Main Board", "Trading Only Securities", "Main Board", "Investment Companies"],
                "instrument_type": ["ordinary_candidate", "warrant_or_cbbc", "trading_only", "temporary_counter", "investment_company"],
                "board_lot": pd.Series([100, 10000, 10, 4000, 1000], dtype="Int64"),
                "currency": ["HKD"] * 5,
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        bars = pd.DataFrame([
            {
                "stock_code": code, "trade_date": td,
                "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
                "volume": 10000, "amount": 102000.0, "turnover_rate": 0.1,
            }
            for code in ["00700", "12345", "04338", "02977", "00080"]
        ])
        store.save_bars(bars, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")

    parser = build_parser()
    assert _run(parser.parse_args(["reconcile-bars", "--policy-version", "policy_v2", "--build-canonical", "--ordinary-only"])) == 0
    assert _run(parser.parse_args(["build-features", "--source", "canonical", "--policy-version", "policy_v2", "--ordinary-only"])) == 0
    assert _run(parser.parse_args(["build-labels", "--source", "canonical", "--policy-version", "policy_v2", "--ordinary-only", "--horizons", "10"])) == 0

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        assert store.query_df("SELECT DISTINCT stock_code FROM canonical_daily_bars WHERE policy_version='policy_v2'")["stock_code"].tolist() == ["00700"]
        assert store.query_df("SELECT DISTINCT stock_code FROM daily_bars WHERE source='canonical' AND policy_version='policy_v2'")["stock_code"].tolist() == ["00700"]
        assert store.query_df("SELECT DISTINCT stock_code FROM daily_features WHERE source='canonical' AND policy_version='policy_v2'")["stock_code"].tolist() == ["00700"]
        assert store.query_df("SELECT DISTINCT stock_code FROM forward_labels WHERE source='canonical' AND policy_version='policy_v2'")["stock_code"].tolist() == ["00700"]


def test_reconcile_detects_corporate_action_boundary_from_qfq_factor_only(tmp_path):
    settings = _settings(tmp_path)
    d_change = date(2026, 12, 1)
    d_noop = date(2026, 12, 15)

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00700"], "name": ["TENCENT"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([100], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        # Only qfq_factor exists (no hfq_factor and no Tencent corporate action events).
        store.save_corporate_actions(pd.DataFrame([
            {
                "provider_name": "sina_finance", "stock_code": "00700", "ex_date": d_change,
                "action_type": "qfq_factor", "split_ratio": 0.5, "cash_dividend": None,
                "raw_factor": 0.5, "description": "qfq change",
            },
            {
                "provider_name": "sina_finance", "stock_code": "00700", "ex_date": d_noop,
                "action_type": "qfq_factor", "split_ratio": 1.0, "cash_dividend": None,
                "raw_factor": 1.0, "description": "qfq unchanged",
            },
        ]))
        tc_bars = pd.DataFrame([
            {"stock_code": "00700", "trade_date": d_change, "open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 10000, "amount": 1000000.0, "turnover_rate": 0.1},
            {"stock_code": "00700", "trade_date": d_noop, "open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 10000, "amount": 1000000.0, "turnover_rate": 0.1},
        ])
        sn_bars = tc_bars.copy()
        sn_bars["close"] = 120.0
        store.save_bars(tc_bars, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")
        store.save_bars(sn_bars, "akshare_sina", "raw", provider_used="akshare_sina", currency="HKD")

    reconcile_bars(settings, stock_codes=["00700"], policy_version="policy_v2", build_canonical=True, report_tag="qfq_ca")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        aud = store.query_df(
            "SELECT trade_date, conflict_type FROM cross_source_audit WHERE adjustment_type='raw' ORDER BY trade_date"
        )
        aud["trade_date"] = pd.to_datetime(aud["trade_date"]).dt.date
        assert aud.loc[aud["trade_date"] == d_change, "conflict_type"].iloc[0] == "corporate_action_boundary"
        assert aud.loc[aud["trade_date"] == d_noop, "conflict_type"].iloc[0] == "price_mismatch"


def test_hkex_nominal_only_rejects_nonzero_row_volume_and_reconcile_rejects_out_of_horizon_date(tmp_path):
    import pytest

    from hkrocket.ingestion.reconcile import _is_hkex_nominal_only

    # Row with volume=5000 and missing O/H/L must NOT be accepted as nominal-only even if official has odd_lot_volume>0.
    row_nonzero_vol = {"open": None, "high": None, "low": None, "close": 1.25, "volume": 5000, "amount": 6250.0}
    official_odd_only = {"volume": 0, "odd_lot_volume": 100}
    assert _is_hkex_nominal_only(row_nonzero_vol, official=official_odd_only) is False

    # Same row with volume=0 IS accepted as official odd-lot-only nominal row.
    row_zero_vol = {"open": None, "high": None, "low": None, "close": 1.25, "volume": 0, "amount": 0.0}
    assert _is_hkex_nominal_only(row_zero_vol, official=official_odd_only) is True

    # Out-of-horizon date (2040-01-02) must fail closed in reconcile_bars instead of using Mon-Fri approximation.
    settings = _settings(tmp_path)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00700"], "name": ["TENCENT"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([100], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        future_bar = pd.DataFrame([{
            "stock_code": "00700", "trade_date": date(2040, 1, 2),
            "open": 100.0, "high": 102.0, "low": 98.0, "close": 101.0,
            "volume": 1000, "amount": 101000.0, "turnover_rate": 0.01,
        }])
        store.save_bars(future_bar, "tencent_finance", "raw", provider_used="tencent_finance", currency="HKD")

    with pytest.raises(ValueError, match="outside authoritative"):
        reconcile_bars(settings, stock_codes=["00700"], policy_version="policy_v2", build_canonical=True, report_tag="oob")

