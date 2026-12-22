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


def test_parse_sina_factor_js_ignores_trailing_comment_and_1900_anchor():
    raw_js = (
        'var hk08218hfq={"total":3,"data":['
        '{"d":"2020-08-03", "f":"0.2", "c":"0"},'
        '{"d":"2015-07-15", "f":"4", "c":"0"},'
        '{"d":"1900-01-01", "f":"1", "c":"0"}]}\n'
        "/* base64 comment tail */"
    )
    df = parse_sina_factor_js(raw_js, "08218", kind="hfq")
    assert len(df) == 2
    assert df["ex_date"].tolist() == [date(2015, 7, 15), date(2020, 8, 3)]
    assert abs(df.iloc[1]["split_ratio"] - 0.05) < 1e-9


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
