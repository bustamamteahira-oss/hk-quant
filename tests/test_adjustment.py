from datetime import date

import pandas as pd
import pytest

from hkrocket.adjustment import build_adjusted_bars, compute_tr_verified_bars
from hkrocket.cli import _run, build_parser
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


def test_tr_verified_pure_multiplicative_dividend_ignores_additive_hfq():
    raw_bars = pd.DataFrame([
        {"stock_code": "00005", "trade_date": date(2026, 11, 4), "open": 100.0, "high": 102.0, "low": 99.0, "close": 100.0, "volume": 1000, "amount": 100000.0, "turnover_rate": 0.1, "currency": "HKD"},
        {"stock_code": "00005", "trade_date": date(2026, 11, 5), "open": 95.0, "high": 96.0, "low": 94.0, "close": 95.0, "volume": 2000, "amount": 190000.0, "turnover_rate": 0.2, "currency": "HKD"},
    ])
    ca = pd.DataFrame([
        {"provider_name": "sina_finance", "stock_code": "00005", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 0.95, "description": "anchor"},
        {"provider_name": "sina_finance", "stock_code": "00005", "ex_date": date(2026, 11, 5), "action_type": "qfq_factor", "split_ratio": 1.0 / 0.95, "raw_factor": 1.0, "description": "latest"},
        # Additive hfq rows must be completely ignored by compute_tr_verified_bars.
        {"provider_name": "sina_finance", "stock_code": "00005", "ex_date": date(1900, 1, 1), "action_type": "hfq_anchor", "split_ratio": None, "raw_factor": 1.0, "description": "hfq"},
        {"provider_name": "sina_finance", "stock_code": "00005", "ex_date": date(2026, 11, 5), "action_type": "hfq_factor", "split_ratio": 1.0, "raw_factor": 1.0, "description": "hfq+378"},
    ])
    adj, audit = compute_tr_verified_bars(raw_bars, ca)
    assert len(adj) == 2
    assert audit.iloc[0]["tr_status"] == "adjusted_qfq"
    assert abs(adj.iloc[0]["close"] - 95.0) < 1e-9
    assert abs(adj.iloc[1]["close"] - 95.0) < 1e-9
    # Volume and amount must remain raw (unadjusted).
    assert adj["volume"].tolist() == [1000, 2000]
    assert adj["amount"].tolist() == [100000.0, 190000.0]
    assert set(adj["provider_used"]) == {"tr_verified_qfq"}


def test_tr_verified_echo_08218_anchor_split_and_consolidation():
    raw_js = (
        'var hk08218qfq={"total":3,"data":['
        '{"d":"2020-08-03", "f":"1"},'
        '{"d":"2015-07-15", "f":"20"},'
        '{"d":"1900-01-01", "f":"5"}]}'
    )
    qfq_events = parse_sina_factor_js(raw_js, "08218", kind="qfq")
    raw_bars = pd.DataFrame([
        # Pre-split (1900-01-01..2015-07-14 -> f=5): 0.400 * 5 = 2.000
        {"stock_code": "08218", "trade_date": date(2015, 7, 14), "open": 0.400, "high": 0.400, "low": 0.400, "close": 0.400, "volume": 10000, "amount": 4000.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 1-for-4 split ex-date (2015-07-15 -> f=20): 0.100 * 20 = 2.000
        {"stock_code": "08218", "trade_date": date(2015, 7, 15), "open": 0.100, "high": 0.100, "low": 0.100, "close": 0.100, "volume": 40000, "amount": 4000.0, "turnover_rate": 0.1, "currency": "HKD"},
        # Pre-consolidation (2020-07-31 -> f=20): 0.027 * 20 = 0.540
        {"stock_code": "08218", "trade_date": date(2020, 7, 31), "open": 0.027, "high": 0.027, "low": 0.027, "close": 0.027, "volume": 100000, "amount": 2700.0, "turnover_rate": 0.2, "currency": "HKD"},
        # 20-into-1 consolidation ex-date (2020-08-03 -> f=1): 0.540 * 1 = 0.540
        {"stock_code": "08218", "trade_date": date(2020, 8, 3), "open": 0.540, "high": 0.540, "low": 0.540, "close": 0.540, "volume": 5000, "amount": 2700.0, "turnover_rate": 0.2, "currency": "HKD"},
    ])
    adj, audit = compute_tr_verified_bars(raw_bars, qfq_events)
    assert len(adj) == 4
    row = audit.iloc[0]
    assert row["tr_status"] == "adjusted_qfq"
    assert bool(row["has_anchor"]) is True
    # Raw has 3 jumps: split (-75%), 2015->2020 decline (-73%), consolidation (+1900%).
    # tr_verified eliminates both split & consolidation jumps, keeping only the genuine 2015->2020 decline.
    assert int(row["raw_extreme_jumps"]) == 3
    assert int(row["adj_extreme_jumps"]) == 1
    assert adj["close"].round(6).tolist() == [2.0, 2.0, 0.54, 0.54]
    assert adj["volume"].tolist() == [10000, 40000, 100000, 5000]
    assert adj["amount"].tolist() == [4000.0, 4000.0, 2700.0, 2700.0]


def test_tr_verified_fail_closed_statuses():
    d1, d2 = date(2025, 1, 2), date(2025, 1, 3)
    raw_bars = pd.DataFrame([
        # 00001: real Tencent dividend, no Sina qfq -> missing_sina_factor_for_event
        {"stock_code": "00001", "trade_date": d1, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 100, "amount": 1000.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00002: no Sina qfq, only Tencent buyback + legacy bonus_or_rights("回购") -> passthrough
        {"stock_code": "00002", "trade_date": d1, "open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0, "volume": 100, "amount": 500.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00003: bars predate earliest Sina qfq factor -> missing_pre_event_anchor
        {"stock_code": "00003", "trade_date": d1, "open": 8.0, "high": 8.0, "low": 8.0, "close": 8.0, "volume": 100, "amount": 800.0, "turnover_rate": 0.1, "currency": "HKD"},
        {"stock_code": "00003", "trade_date": d2, "open": 8.0, "high": 8.0, "low": 8.0, "close": 8.0, "volume": 100, "amount": 800.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00004: latest qfq factor != 1.0 -> factor_invalid
        {"stock_code": "00004", "trade_date": d1, "open": 2.0, "high": 2.0, "low": 2.0, "close": 2.0, "volume": 100, "amount": 200.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00005: non-positive factor -> factor_invalid
        {"stock_code": "00005", "trade_date": d1, "open": 2.0, "high": 2.0, "low": 2.0, "close": 2.0, "volume": 100, "amount": 200.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00006: anchor-only bogus factor 5.0 -> factor_invalid
        {"stock_code": "00006", "trade_date": d1, "open": 2.0, "high": 2.0, "low": 2.0, "close": 2.0, "volume": 100, "amount": 200.0, "turnover_rate": 0.1, "currency": "HKD"},
    ])
    ca = pd.DataFrame([
        {"provider_name": "tencent_finance", "stock_code": "00001", "ex_date": d1, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "派息"},
        {"provider_name": "tencent_finance", "stock_code": "00002", "ex_date": d1, "action_type": "buyback", "split_ratio": None, "raw_factor": None, "description": "回购1000股"},
        {"provider_name": "tencent_finance", "stock_code": "00002", "ex_date": d2, "action_type": "bonus_or_rights", "split_ratio": None, "raw_factor": None, "description": "股份回购500股"},
        {"provider_name": "sina_finance", "stock_code": "00003", "ex_date": d2, "action_type": "qfq_factor", "split_ratio": 1.0, "raw_factor": 1.0, "description": "no anchor"},
        {"provider_name": "sina_finance", "stock_code": "00004", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 1.0, "description": "a"},
        {"provider_name": "sina_finance", "stock_code": "00004", "ex_date": d1, "action_type": "qfq_factor", "split_ratio": 0.9, "raw_factor": 0.9, "description": "stale"},
        {"provider_name": "sina_finance", "stock_code": "00005", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": -1.0, "description": "neg"},
        {"provider_name": "sina_finance", "stock_code": "00005", "ex_date": d1, "action_type": "qfq_factor", "split_ratio": None, "raw_factor": 1.0, "description": "ok"},
        {"provider_name": "sina_finance", "stock_code": "00006", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 5.0, "description": "bogus"},
    ])
    adj, audit = compute_tr_verified_bars(raw_bars, ca)
    status = dict(zip(audit["stock_code"], audit["tr_status"]))
    assert status == {
        "00001": "missing_sina_factor_for_event",
        "00002": "no_recorded_events_raw_passthrough",
        "00003": "missing_pre_event_anchor",
        "00004": "factor_invalid",
        "00005": "factor_invalid",
        "00006": "factor_invalid",
    }
    assert adj["stock_code"].tolist() == ["00002"]
    assert adj.iloc[0]["provider_used"] == "tr_verified_raw_passthrough"


def test_build_adjusted_bars_replaces_stale_scope_without_touching_raw(tmp_path):
    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match="cannot be 'raw'"):
        build_adjusted_bars(settings, target_adjustment="raw")
    with pytest.raises(ValueError, match="hfq"):
        build_adjusted_bars(settings, target_adjustment="hfq")

    d1 = date(2025, 1, 2)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_bars(
            pd.DataFrame([
                {"stock_code": "00002", "trade_date": d1, "open": 5.0, "high": 5.2, "low": 4.9, "close": 5.1, "volume": 1000, "amount": 5100.0, "turnover_rate": 0.1},
            ]),
            "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2",
        )
        # Seed a stale tr_verified bar for 09999 that should be removed on rebuild.
        stale = pd.DataFrame([
            {"stock_code": "09999", "trade_date": d1, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 100, "amount": 100.0, "turnover_rate": 0.01, "currency": "HKD", "provider_used": "tr_verified_qfq"},
        ])
        assert store.replace_adjusted_daily_bars_scope(stale, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2") == 1
        with pytest.raises(ValueError, match="refuses empty or 'raw'"):
            store.replace_adjusted_daily_bars_scope(stale, adjustment_type="raw", source="canonical", policy_version="policy_v2")

    summary = build_adjusted_bars(settings, policy_version="policy_v2", target_adjustment="tr_verified", report_tag="unit")
    assert summary["saved_rows"] == 1
    assert summary["status_counts"] == {"no_recorded_events_raw_passthrough": 1}
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        raw_df = store.query_df("SELECT stock_code, close FROM daily_bars WHERE source='canonical' AND adjustment_type='raw' AND policy_version='policy_v2'")
        adj_df = store.query_df("SELECT stock_code, close FROM daily_bars WHERE source='canonical' AND adjustment_type='tr_verified' AND policy_version='policy_v2'")
        assert raw_df["stock_code"].tolist() == ["00002"]
        assert adj_df["stock_code"].tolist() == ["00002"]


def test_tr_verified_partial_missing_sina_factor_fails_closed():
    d1, d2, d3 = date(2025, 1, 2), date(2025, 3, 10), date(2025, 6, 2)
    raw_bars = pd.DataFrame([
        # 00010: Sina has ONLY 1900-01-01 qfq_anchor f=1.0, Tencent has dividend on d1 -> fail-closed
        {"stock_code": "00010", "trade_date": d1, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 100, "amount": 1000.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00011: Sina covers d1 & d3, misses Tencent dividend on d2 -> fail-closed
        {"stock_code": "00011", "trade_date": d1, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 100, "amount": 1000.0, "turnover_rate": 0.1, "currency": "HKD"},
        {"stock_code": "00011", "trade_date": d2, "open": 9.8, "high": 9.8, "low": 9.8, "close": 9.8, "volume": 100, "amount": 980.0, "turnover_rate": 0.1, "currency": "HKD"},
        {"stock_code": "00011", "trade_date": d3, "open": 9.5, "high": 9.5, "low": 9.5, "close": 9.5, "volume": 100, "amount": 950.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00012: Sina covers d1 (in scope), Tencent also has future dividend after bar_max (d3) -> adjusted_qfq
        {"stock_code": "00012", "trade_date": d1, "open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0, "volume": 100, "amount": 500.0, "turnover_rate": 0.1, "currency": "HKD"},
        {"stock_code": "00012", "trade_date": d2, "open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0, "volume": 100, "amount": 500.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00013: 1-day date offset between Tencent d2 and Sina d2+1d
        {"stock_code": "00013", "trade_date": d1, "open": 6.0, "high": 6.0, "low": 6.0, "close": 6.0, "volume": 100, "amount": 600.0, "turnover_rate": 0.1, "currency": "HKD"},
        {"stock_code": "00013", "trade_date": d3, "open": 6.0, "high": 6.0, "low": 6.0, "close": 6.0, "volume": 100, "amount": 600.0, "turnover_rate": 0.1, "currency": "HKD"},
    ])
    ca = pd.DataFrame([
        # 00010
        {"provider_name": "sina_finance", "stock_code": "00010", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 1.0, "description": "anchor"},
        {"provider_name": "tencent_finance", "stock_code": "00010", "ex_date": d1, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "派息"},
        # 00011
        {"provider_name": "sina_finance", "stock_code": "00011", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 0.90, "description": "anchor"},
        {"provider_name": "sina_finance", "stock_code": "00011", "ex_date": d1, "action_type": "qfq_factor", "split_ratio": 0.95 / 0.90, "raw_factor": 0.95, "description": "d1"},
        {"provider_name": "sina_finance", "stock_code": "00011", "ex_date": d3, "action_type": "qfq_factor", "split_ratio": 1.0 / 0.95, "raw_factor": 1.0, "description": "d3"},
        {"provider_name": "tencent_finance", "stock_code": "00011", "ex_date": d1, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "d1"},
        {"provider_name": "tencent_finance", "stock_code": "00011", "ex_date": d2, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "d2 missing"},
        {"provider_name": "tencent_finance", "stock_code": "00011", "ex_date": d3, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "d3"},
        # 00012
        {"provider_name": "sina_finance", "stock_code": "00012", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 0.95, "description": "anchor"},
        {"provider_name": "sina_finance", "stock_code": "00012", "ex_date": d1, "action_type": "qfq_factor", "split_ratio": 1.0 / 0.95, "raw_factor": 1.0, "description": "d1"},
        {"provider_name": "tencent_finance", "stock_code": "00012", "ex_date": d1, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "d1"},
        {"provider_name": "tencent_finance", "stock_code": "00012", "ex_date": d3, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "future"},
        # 00013
        {"provider_name": "sina_finance", "stock_code": "00013", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 0.95, "description": "anchor"},
        {"provider_name": "sina_finance", "stock_code": "00013", "ex_date": date(2025, 3, 11), "action_type": "qfq_factor", "split_ratio": 1.0 / 0.95, "raw_factor": 1.0, "description": "d2+1"},
        {"provider_name": "tencent_finance", "stock_code": "00013", "ex_date": d2, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "d2"},
    ])
    adj0, audit0 = compute_tr_verified_bars(raw_bars, ca)
    st0 = dict(zip(audit0["stock_code"], audit0["tr_status"]))
    unm0 = dict(zip(audit0["stock_code"], audit0["unmatched_tc_event_count"]))
    assert st0 == {
        "00010": "missing_sina_factor_for_event",
        "00011": "missing_sina_factor_for_event",
        "00012": "adjusted_qfq",
        "00013": "missing_sina_factor_for_event",
    }
    assert unm0 == {"00010": 1, "00011": 1, "00012": 0, "00013": 1}
    assert adj0["stock_code"].unique().tolist() == ["00012"]
    d11_detail = audit0.loc[audit0["stock_code"] == "00011", "detail"].iloc[0]
    assert "2025-03-10" in d11_detail

    # Explicit +/-1d tolerance allows 00013 while still rejecting 00010 & 00011.
    adj1, audit1 = compute_tr_verified_bars(raw_bars, ca, event_date_tol_days=1)
    st1 = dict(zip(audit1["stock_code"], audit1["tr_status"]))
    assert st1["00013"] == "adjusted_qfq"
    assert st1["00010"] == "missing_sina_factor_for_event"
    assert st1["00011"] == "missing_sina_factor_for_event"
    assert sorted(adj1["stock_code"].unique().tolist()) == ["00012", "00013"]


def test_build_adjusted_bars_empty_raw_input_preserves_existing_slice(tmp_path):
    settings = _settings(tmp_path)
    d1 = date(2025, 1, 2)
    seeded = pd.DataFrame([
        {
            "stock_code": "00002", "trade_date": d1,
            "open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0,
            "volume": 1000, "amount": 5000.0, "turnover_rate": 0.1,
            "currency": "HKD", "provider_used": "tr_verified_qfq",
        }
    ])
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        assert store.replace_adjusted_daily_bars_scope(
            seeded, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2"
        ) == 1
        # Direct empty replacement without allow_empty=True must fail and preserve existing rows.
        with pytest.raises(ValueError, match="refuses empty frame"):
            store.replace_adjusted_daily_bars_scope(
                pd.DataFrame(), adjustment_type="tr_verified", source="canonical", policy_version="policy_v2"
            )

    # build_adjusted_bars with NO canonical/raw rows must refuse and preserve existing tr_verified rows.
    with pytest.raises(ValueError, match="No canonical/raw bars found"):
        build_adjusted_bars(settings, policy_version="policy_v2", target_adjustment="tr_verified")
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        kept = store.query_df(
            "SELECT stock_code FROM daily_bars WHERE source='canonical' AND adjustment_type='tr_verified' AND policy_version='policy_v2'"
        )
        assert kept["stock_code"].tolist() == ["00002"]

        # When raw_bars IS present but all securities fail closed, stale tr_verified rows must be purged.
        store.save_bars(
            pd.DataFrame([{
                "stock_code": "00002", "trade_date": d1, "open": 5.0, "high": 5.0, "low": 5.0,
                "close": 5.0, "volume": 1000, "amount": 5000.0, "turnover_rate": 0.1,
            }]),
            "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2",
        )
        store.save_corporate_actions(pd.DataFrame([{
            "provider_name": "tencent_finance", "stock_code": "00002", "ex_date": d1,
            "action_type": "dividend", "split_ratio": None, "cash_dividend": None,
            "raw_factor": None, "description": "missing sina factor",
        }]))

    res = build_adjusted_bars(settings, policy_version="policy_v2", target_adjustment="tr_verified", report_tag="purge")
    assert res["saved_rows"] == 0
    assert res["status_counts"] == {"missing_sina_factor_for_event": 1}
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        after = store.query_df(
            "SELECT stock_code FROM daily_bars WHERE source='canonical' AND adjustment_type='tr_verified' AND policy_version='policy_v2'"
        )
        assert after.empty


def test_cli_build_adjusted_bars_and_downstream_tr_verified(tmp_path, monkeypatch):
    monkeypatch.setenv("HKROCKET_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HKROCKET_DB_PATH", raising=False)
    monkeypatch.delenv("HKROCKET_RAW_DIR", raising=False)
    monkeypatch.delenv("HKROCKET_REPORTS_DIR", raising=False)

    factor_dir = tmp_path / "factors"
    factor_dir.mkdir(parents=True)
    (factor_dir / "08218_qfq.js").write_text(
        'var hk08218qfq={"total":2,"data":[{"d":"2026-12-08","f":"1"},{"d":"1900-01-01","f":"2"}]}',
        encoding="utf-8",
    )

    sessions = [
        date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3), date(2026, 12, 4),
        date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9), date(2026, 12, 10),
        date(2026, 12, 11), date(2026, 12, 14), date(2026, 12, 15),
    ]
    rows = []
    for td in sessions:
        px = 0.50 if td < date(2026, 12, 8) else 1.00
        rows.append({
            "stock_code": "08218", "trade_date": td,
            "open": px, "high": px * 1.05, "low": px * 0.95, "close": px,
            "volume": 10000, "amount": px * 10000.0, "turnover_rate": 0.1,
        })

    db_path = tmp_path / "research.duckdb"
    raw_dir = tmp_path / "raw"
    with DuckDBStore(db_path, raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["08218"], "name": ["ECHO"], "board": ["GEM"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([12000], dtype="Int64"),
                "currency": ["HKD"],
            }),
            date(2026, 12, 21), "hkex_securities_list", "current_survivors_backfill",
        )
        store.save_bars(pd.DataFrame(rows), "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")

    parser = build_parser()
    assert _run(parser.parse_args(["sync-factors", "--from-dir", str(factor_dir)])) == 0
    assert _run(parser.parse_args(["build-adjusted-bars", "--policy-version", "policy_v2", "--ordinary-only"])) == 0
    assert _run(parser.parse_args(["build-features", "--source", "canonical", "--policy-version", "policy_v2", "--adjustment", "tr_verified", "--ordinary-only"])) == 0
    assert _run(parser.parse_args(["build-labels", "--source", "canonical", "--policy-version", "policy_v2", "--adjustment", "tr_verified", "--ordinary-only", "--horizons", "5"])) == 0
    assert _run(parser.parse_args(["event-study", "--source", "canonical", "--policy-version", "policy_v2", "--adjustment", "tr_verified", "--horizon", "5"])) == 0
    assert _run(parser.parse_args(["audit-bars", "--source", "canonical", "--policy-version", "policy_v2", "--adjustment", "tr_verified"])) == 0

    with DuckDBStore(db_path, raw_dir) as store:
        lbl = store.query_df(
            "SELECT DISTINCT price_basis, label_status FROM forward_labels "
            "WHERE source='canonical' AND adjustment_type='tr_verified' AND policy_version='policy_v2' AND mfe IS NOT NULL"
        )
        assert lbl["price_basis"].tolist() == ["tr_verified"]
        assert lbl["label_status"].tolist() == ["complete_tr_verified"]
        # Continuous flat adjusted close -> all 5d return/MFE around ~5% (from intraday high 1.05x), NOT 100%+ jump.
        mfe_max = store.query_df(
            "SELECT MAX(mfe) AS mx FROM forward_labels "
            "WHERE source='canonical' AND adjustment_type='tr_verified' AND policy_version='policy_v2'"
        ).iloc[0, 0]
        assert abs(float(mfe_max) - 0.05) < 1e-6


def test_tr_verified_tol_days_enforces_one_to_one_and_excludes_future_qfq():
    d1 = date(2025, 3, 10)
    d2 = date(2025, 3, 11)
    d3 = date(2025, 3, 12)
    raw_bars = pd.DataFrame([
        # 00020: two Tencent events (d1, d3) vs ONE Sina qfq_factor (d2) within +/-1d -> 1-to-1 MUST leave 1 unmatched
        {"stock_code": "00020", "trade_date": d1, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 100, "amount": 1000.0, "turnover_rate": 0.1, "currency": "HKD"},
        {"stock_code": "00020", "trade_date": d3, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 100, "amount": 1000.0, "turnover_rate": 0.1, "currency": "HKD"},
        # 00021: bar_max is d2, Tencent event is d2, only Sina qfq_factor is d3 (> bar_max!) -> MUST NOT match
        {"stock_code": "00021", "trade_date": d1, "open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0, "volume": 100, "amount": 500.0, "turnover_rate": 0.1, "currency": "HKD"},
        {"stock_code": "00021", "trade_date": d2, "open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0, "volume": 100, "amount": 500.0, "turnover_rate": 0.1, "currency": "HKD"},
    ])
    ca = pd.DataFrame([
        {"provider_name": "sina_finance", "stock_code": "00020", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 0.9, "description": "a"},
        {"provider_name": "sina_finance", "stock_code": "00020", "ex_date": d2, "action_type": "qfq_factor", "split_ratio": 1.0 / 0.9, "raw_factor": 1.0, "description": "single"},
        {"provider_name": "tencent_finance", "stock_code": "00020", "ex_date": d1, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "e1"},
        {"provider_name": "tencent_finance", "stock_code": "00020", "ex_date": d3, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "e2"},
        {"provider_name": "sina_finance", "stock_code": "00021", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 0.9, "description": "a"},
        {"provider_name": "sina_finance", "stock_code": "00021", "ex_date": d3, "action_type": "qfq_factor", "split_ratio": 1.0 / 0.9, "raw_factor": 1.0, "description": "future"},
        {"provider_name": "tencent_finance", "stock_code": "00021", "ex_date": d2, "action_type": "dividend", "split_ratio": None, "raw_factor": None, "description": "in_scope"},
    ])
    adj, audit = compute_tr_verified_bars(raw_bars, ca, event_date_tol_days=1)
    assert adj.empty
    assert dict(zip(audit["stock_code"], audit["tr_status"])) == {
        "00020": "missing_sina_factor_for_event",
        "00021": "missing_sina_factor_for_event",
    }
    assert dict(zip(audit["stock_code"], audit["unmatched_tc_event_count"])) == {
        "00020": 1,
        "00021": 1,
    }


def test_tr_verified_quarantines_stale_raw_on_ex_date_like_02473():
    # Exact reproduction of 02473 2024-12-05 3-for-1 split where raw carried stale close=14.26 at vol=0.
    raw_bars = pd.DataFrame([
        {"stock_code": "02473", "trade_date": date(2024, 12, 4), "open": 14.26, "high": 14.50, "low": 14.00, "close": 14.26, "volume": 395000, "amount": 5600000.0, "turnover_rate": 0.2, "currency": "HKD"},
        {"stock_code": "02473", "trade_date": date(2024, 12, 5), "open": 14.26, "high": 14.26, "low": 14.26, "close": 14.26, "volume": 0, "amount": 0.0, "turnover_rate": 0.0, "currency": "HKD"},
        {"stock_code": "02473", "trade_date": date(2024, 12, 6), "open": 4.90, "high": 4.90, "low": 4.90, "close": 4.90, "volume": 0, "amount": 0.0, "turnover_rate": 0.0, "currency": "HKD"},
        # 01536 active ex-rights day (huge volume, close changed 0.465 -> 0.505) must NOT be quarantined.
        {"stock_code": "01536", "trade_date": date(2026, 9, 15), "open": 0.72, "high": 0.93, "low": 0.44, "close": 0.465, "volume": 79770000, "amount": 47159000.0, "turnover_rate": 10.0, "currency": "HKD"},
        {"stock_code": "01536", "trade_date": date(2026, 9, 16), "open": 0.46, "high": 0.55, "low": 0.45, "close": 0.505, "volume": 91194000, "amount": 45000000.0, "turnover_rate": 11.0, "currency": "HKD"},
    ])
    ca = pd.DataFrame([
        {"provider_name": "sina_finance", "stock_code": "02473", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 1.0 / 3.0, "description": "a"},
        {"provider_name": "sina_finance", "stock_code": "02473", "ex_date": date(2024, 12, 5), "action_type": "qfq_factor", "split_ratio": 3.0, "raw_factor": 1.0, "description": "split"},
        {"provider_name": "sina_finance", "stock_code": "01536", "ex_date": date(1900, 1, 1), "action_type": "qfq_anchor", "split_ratio": None, "raw_factor": 0.41129, "description": "a"},
        {"provider_name": "sina_finance", "stock_code": "01536", "ex_date": date(2026, 9, 16), "action_type": "qfq_factor", "split_ratio": 1.0 / 0.41129, "raw_factor": 1.0, "description": "rights"},
    ])
    adj, audit = compute_tr_verified_bars(raw_bars, ca)
    st = dict(zip(audit["stock_code"], audit["tr_status"]))
    assert st == {"02473": "stale_raw_on_ex_date", "01536": "adjusted_qfq"}
    assert "2024-12-05" in audit.loc[audit["stock_code"] == "02473", "detail"].iloc[0]
    assert adj["stock_code"].unique().tolist() == ["01536"]

