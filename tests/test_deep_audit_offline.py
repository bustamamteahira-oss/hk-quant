from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from hkrocket.calendar import HKEXCalendar
from hkrocket.storage.duckdb_store import DuckDBStore

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "deep_audit_offline.py"


def _load_deep_audit_module():
    spec = importlib.util.spec_from_file_location("deep_audit_offline", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_hkex_archive(raw_dir: Path, name: str, payload: bytes, *, tamper_bytes: bytes | None = None) -> Path:
    hkex_dir = raw_dir / "hkex_daily_quotations" / "2026"
    hkex_dir.mkdir(parents=True, exist_ok=True)
    htm_path = hkex_dir / name
    htm_path.write_bytes(payload if tamper_bytes is None else tamper_bytes)
    meta = {
        "source_url": f"https://www.hkex.com.hk/eng/stat/smstat/dayquot/{name}",
        "board": "Main Board",
        "trade_date": "2026-12-14",
        "filename": name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "retrieved_at": "2026-12-22T00:00:00+00:00",
        "bytes": len(payload),
    }
    Path(f"{htm_path}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return htm_path


def _seed_clean_db(db_path: Path, raw_dir: Path) -> None:
    cal = HKEXCalendar()
    d1, d2, d3 = date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)
    now = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    with DuckDBStore(db_path, raw_dir) as store:
        store.save_trading_calendar(cal.build_calendar_frame(d1, d3))
        store.conn.execute(
            """
            INSERT INTO security_master
              (stock_code, name, board, instrument_type, first_seen, last_seen, source, updated_at, security_category, board_lot, isin, currency)
            VALUES
              ('00001', 'CLEAN CO', 'Main Board', 'ordinary_candidate', ?, ?, 'hkex_securities_list', ?, 'Equity', 500, 'HK0001', 'HKD')
            """,
            [d1, d3, now],
        )
        for i, (td, o, h, lo, c, v, amt) in enumerate(
            [
                (d1, 1.00, 1.05, 0.98, 1.02, 10000, 10200.0),
                (d2, 1.02, 1.08, 1.01, 1.06, 12000, 12600.0),
                (d3, 1.06, 1.10, 1.04, 1.08, 11000, 11800.0),
            ],
            start=1,
        ):
            obs_id = f"obs-clean-{i}"
            store.conn.execute(
                """
                INSERT INTO provider_daily_bars
                  (observation_id, provider_name, stock_code, trade_date, adjustment_type, version_num,
                   content_hash, currency, open, high, low, close, adj_close, volume, amount,
                   turnover_rate, suspended, raw_file_path, raw_file_sha256, logical_source, pulled_at)
                VALUES (?, 'tencent_finance', '00001', ?, 'raw', 1, ?, 'HKD', ?, ?, ?, ?, NULL, ?, ?, NULL, FALSE, NULL, NULL, 'tencent_finance', ?)
                """,
                [obs_id, td, f"hash-{i}", o, h, lo, c, v, amt, now],
            )
            store.conn.execute(
                """
                INSERT INTO canonical_daily_bars
                  (stock_code, trade_date, adjustment_type, policy_version, currency, open, high, low, close,
                   volume, amount, turnover_rate, suspended, is_zero_trade, is_odd_lot_only, nominal_close_outside_hl,
                   primary_provider, primary_observation_id, primary_version_num,
                   amount_provider, amount_observation_id, amount_version_num, selection_reason, built_at)
                VALUES ('00001', ?, 'raw', 'policy_v1', 'HKD', ?, ?, ?, ?, ?, ?, NULL, FALSE, FALSE, FALSE, FALSE,
                        'tencent_finance', ?, 1, 'tencent_finance', ?, 1, 'single_provider', ?)
                """,
                [td, o, h, lo, c, v, amt, obs_id, obs_id, now],
            )
            store.conn.execute(
                """
                INSERT INTO daily_bars
                  (stock_code, trade_date, open, high, low, close, volume, amount, turnover_rate,
                   adjustment_type, source, pulled_at, provider_used, currency, policy_version)
                VALUES ('00001', ?, ?, ?, ?, ?, ?, ?, NULL, 'raw', 'canonical', ?, 'tencent_finance', 'HKD', 'policy_v1')
                """,
                [td, o, h, lo, c, v, amt, now],
            )
            store.conn.execute(
                """
                INSERT INTO daily_features
                  (stock_code, trade_date, feature_version, source, adjustment_type, policy_version)
                VALUES ('00001', ?, 'v1', 'canonical', 'raw', 'policy_v1')
                """,
                [td],
            )
            store.conn.execute(
                """
                INSERT INTO cross_source_audit
                  (stock_code, trade_date, adjustment_type, is_hkex_session, providers_present, provider_count,
                   official_suspended, close_min, close_max, close_rel_spread, volume_min, volume_max,
                   amount_min, amount_max, amount_rel_spread, conflict_type, conflict_detail, audited_at)
                VALUES ('00001', ?, 'raw', TRUE, 'tencent_finance', 1, FALSE, ?, ?, 0.0, ?, ?, ?, ?, 0.0,
                        'single_provider_only', '', ?)
                """,
                [td, c, c, v, v, amt, amt, now],
            )
        store.conn.execute(
            """
            INSERT INTO forward_labels
              (stock_code, signal_date, horizon, entry_date, entry_price, mfe, mae,
               label_status, price_basis, source, adjustment_type, window_end_date,
               window_obs_count, window_span_sessions, window_mode, window_coverage_ratio,
               window_coverage_status, policy_version)
            VALUES
              ('00001', ?, 10, ?, 1.02, 0.15, -0.02, 'complete_raw_unadjusted', 'next_open',
               'canonical', 'raw', ?, 10, 10, 'xhkg_fixed_sessions', 1.0, 'complete', 'policy_v1'),
              ('00001', ?, 10, NULL, NULL, NULL, NULL, 'incomplete_horizon', 'next_open',
               'canonical', 'raw', NULL, 2, 10, 'xhkg_fixed_sessions', 0.2, 'incomplete_window_coverage', 'policy_v1')
            """,
            [d1, d2, date(2026, 12, 29), d2],
        )
        store.conn.execute(
            """
            INSERT INTO corporate_action_events
              (provider_name, stock_code, ex_date, action_type, split_ratio, cash_dividend, raw_factor, description, pulled_at)
            VALUES
              ('sina_finance', '00001', ?, 'qfq_factor', 1.0, NULL, 1.0, 'qfq=1', ?)
            """,
            [d1, now],
        )
        store.conn.execute(
            """
            INSERT INTO ingestion_state
              (stock_code, source, adjustment_type, status, rows, first_date, last_date, last_error, updated_at, requested_start_date, requested_end_date)
            VALUES ('00001', 'tencent_finance', 'raw', 'success', 3, ?, ?, NULL, ?, ?, ?)
            """,
            [d1, d3, now, d1, d3],
        )
    _write_hkex_archive(raw_dir, "d261214e.htm", b"<html>ok hkex quotation</html>")


def test_deep_audit_passes_on_clean_db_and_valid_hkex_archive(tmp_path):
    mod = _load_deep_audit_module()
    db_path = tmp_path / "research.duckdb"
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "audit_out"
    _seed_clean_db(db_path, raw_dir)

    summary = mod.run_deep_audit(
        db_path=db_path,
        raw_dir=raw_dir,
        out_dir=out_dir,
        policy_version="policy_v1",
        adjustment="raw",
    )

    assert summary["exit_code"] == 0
    assert summary["hard_failures"] == 0
    assert len(summary["invariants"]) == 11
    assert all(item["status"] == "PASS" for item in summary["invariants"])
    assert (out_dir / "offline_deep_audit.md").exists()
    assert (out_dir / "deep_audit_summary.json").exists()
    for csv_name, expected_cols in mod.CSV_SCHEMAS.items():
        csv_path = out_dir / csv_name
        assert csv_path.exists(), f"missing {csv_name}"
        df = pd.read_csv(csv_path)
        assert list(df.columns) == expected_cols


def test_deep_audit_detects_invariants_and_anomalies(tmp_path):
    mod = _load_deep_audit_module()
    db_path = tmp_path / "research.duckdb"
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "audit_bad"
    cal = HKEXCalendar()
    # Trading days: Mon Dec 14, Tue Dec 15 (missing!), Wed Dec 16, Thu Dec 17
    d1, _d2, d3, d4 = date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16), date(2026, 12, 17)
    now = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

    with DuckDBStore(db_path, raw_dir) as store:
        store.save_trading_calendar(cal.build_calendar_frame(d1, d4))
        store.conn.execute(
            """
            INSERT INTO security_master
              (stock_code, name, board, instrument_type, first_seen, last_seen, source, updated_at, security_category, board_lot, isin, currency)
            VALUES
              ('00002', 'ANOMALY CO', 'Main Board', 'ordinary_candidate', ?, ?, 'hkex_securities_list', ?, 'Equity', 1000, 'HK0002', 'HKD')
            """,
            [d1, d4, now],
        )
        # d1: valid baseline (close=1.0)
        # d2 (Dec 15): intentionally missing XHKG session
        # d3 (Dec 16): +150% jump with nearby Tencent buyback + valid nominal close outside H/L (O=2.4, H=2.45, L=2.35, C=2.50)
        # d4 (Dec 17): genuine invalid OHLC (O=H=L=0, C=1.0) + dangling primary_observation_id
        rows = [
            (d1, 1.00, 1.02, 0.98, 1.00, 5000, 5000.0, "obs-1", True),
            (d3, 2.40, 2.45, 2.35, 2.50, 8000, 19600.0, "obs-3", True),
            (d4, 0.00, 0.00, 0.00, 1.00, 500, 500.0, "obs-DANGLING", False),
        ]
        for td, o, h, lo, c, v, amt, obs_id, insert_obs in rows:
            if insert_obs:
                store.conn.execute(
                    """
                    INSERT INTO provider_daily_bars
                      (observation_id, provider_name, stock_code, trade_date, adjustment_type, version_num,
                       content_hash, currency, open, high, low, close, adj_close, volume, amount,
                       turnover_rate, suspended, raw_file_path, raw_file_sha256, logical_source, pulled_at)
                    VALUES (?, 'tencent_finance', '00002', ?, 'raw', 1, ?, 'HKD', ?, ?, ?, ?, NULL, ?, ?, NULL, FALSE, NULL, NULL, 'tencent_finance', ?)
                    """,
                    [obs_id, td, f"h-{obs_id}", o, h, lo, c, v, amt, now],
                )
            store.conn.execute(
                """
                INSERT INTO canonical_daily_bars
                  (stock_code, trade_date, adjustment_type, policy_version, currency, open, high, low, close,
                   volume, amount, turnover_rate, suspended, is_zero_trade, is_odd_lot_only, nominal_close_outside_hl,
                   primary_provider, primary_observation_id, primary_version_num,
                   amount_provider, amount_observation_id, amount_version_num, selection_reason, built_at)
                VALUES ('00002', ?, 'raw', 'policy_v1', 'HKD', ?, ?, ?, ?, ?, ?, NULL, FALSE, FALSE, FALSE, FALSE,
                        'tencent_finance', ?, 1, 'tencent_finance', ?, 1, 'single_provider', ?)
                """,
                [td, o, h, lo, c, v, amt, obs_id, obs_id, now],
            )
            store.conn.execute(
                """
                INSERT INTO daily_bars
                  (stock_code, trade_date, open, high, low, close, volume, amount, turnover_rate,
                   adjustment_type, source, pulled_at, provider_used, currency, policy_version)
                VALUES ('00002', ?, ?, ?, ?, ?, ?, ?, NULL, 'raw', 'canonical', ?, 'tencent_finance', 'HKD', 'policy_v1')
                """,
                [td, o, h, lo, c, v, amt, now],
            )
            store.conn.execute(
                """
                INSERT INTO daily_features
                  (stock_code, trade_date, feature_version, source, adjustment_type, policy_version)
                VALUES ('00002', ?, 'v1', 'canonical', 'raw', 'policy_v1')
                """,
                [td],
            )
        # Tencent buyback near d3 MUST NOT mask the +150% jump
        store.conn.execute(
            """
            INSERT INTO corporate_action_events
              (provider_name, stock_code, ex_date, action_type, split_ratio, cash_dividend, raw_factor, description, pulled_at)
            VALUES
              ('tencent_finance', '00002', ?, 'bonus_or_rights', NULL, NULL, NULL, '回购10.00万股', ?)
            """,
            [d3, now],
        )

    # Tampered HKEX archive file (bytes differ from meta.json sha256)
    _write_hkex_archive(
        raw_dir,
        "d261214e.htm",
        b"<html>original bytes</html>",
        tamper_bytes=b"<html>tampered bytes</html>",
    )

    summary = mod.run_deep_audit(
        db_path=db_path,
        raw_dir=raw_dir,
        out_dir=out_dir,
        policy_version="policy_v1",
        adjustment="raw",
    )

    assert summary["exit_code"] == 1
    assert summary["hard_failures"] >= 2
    inv_by_id = {item["id"]: item for item in summary["invariants"]}
    assert inv_by_id[7]["status"] == "FAIL"
    assert inv_by_id[7]["bad_count"] >= 1
    assert inv_by_id[11]["status"] == "FAIL"
    assert len(summary["invariant_meta"]["hkex_archive"]["sha_mismatches"]) == 1

    jumps_df = pd.read_csv(out_dir / "deep_audit_unmatched_price_jumps.csv", dtype={"stock_code": str})
    assert "00002" in jumps_df["stock_code"].tolist()
    row_d3 = jumps_df[jumps_df["trade_date"] == "2026-12-16"].iloc[0]
    assert int(row_d3["nearby_buyback_count"]) == 1

    assert summary["ohlc_summary"]["genuine_invalid_ohlc"] == 1
    assert summary["ohlc_summary"]["nominal_close_outside_hl"] == 1
    invalid_df = pd.read_csv(out_dir / "deep_audit_genuine_invalid_ohlc.csv", dtype={"stock_code": str})
    assert len(invalid_df) == 1
    assert invalid_df.iloc[0]["issue_reason"] == "non_positive_price"

    assert summary["gap_summary"]["total_missing_exchange_sessions"] >= 1
    gaps_df = pd.read_csv(out_dir / "deep_audit_missing_sessions_top.csv", dtype={"stock_code": str})
    assert len(gaps_df) == 1
    assert gaps_df.iloc[0]["stock_code"] == "00002"
    assert int(gaps_df.iloc[0]["missing_exchange_sessions"]) == 1


def test_deep_audit_is_strictly_read_only(tmp_path):
    mod = _load_deep_audit_module()
    db_path = tmp_path / "research.duckdb"
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "audit_ro"
    _seed_clean_db(db_path, raw_dir)

    before_sha = _sha256_file(db_path)
    before_size = db_path.stat().st_size

    summary = mod.run_deep_audit(
        db_path=db_path,
        raw_dir=raw_dir,
        out_dir=out_dir,
        policy_version="policy_v1",
        adjustment="raw",
    )

    assert summary["exit_code"] == 0
    assert _sha256_file(db_path) == before_sha
    assert db_path.stat().st_size == before_size
    assert not Path(f"{db_path}.wal").exists()
