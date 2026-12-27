from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hkrocket.calendar import HKEXCalendar
from hkrocket.cli import _run, build_parser
from hkrocket.config import load_settings
from hkrocket.data_product import export_data_product
from hkrocket.research.daily_monitor import run_daily_scan, update_paper_track
from hkrocket.research.surge_study import build_unified_surge_features
from hkrocket.storage.duckdb_store import DuckDBStore


def _make_monitor_bundle(tmp_path: Path, n_sessions: int = 110) -> tuple[Path, list[date]]:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""
data:
  directory: "{tmp_path / 'data'}"
  reports_directory: "{tmp_path / 'reports'}"
provider:
  name: canonical
  adjustment: raw
""",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2026, 6, 30))[:n_sessions]

    def _bars_for(code: str, scenario: str) -> list[dict]:
        rows = []
        for i, d in enumerate(sessions):
            px = 2.0 + 0.002 * i
            o, h, low, c = px, px * 1.01, px * 0.99, px * 1.005
            vol, amt = 1_000_000, 2_000_000.0
            # Persistent tight volume ignition on i == 70, 71, 72 (breakout 40 + persist >= 3 + range <= 0.40)
            if i in (68, 69):
                vol, amt = 2_000_000, 4_000_000.0
            if i == 70:
                o, h, low, c = 2.15, 2.30, 2.14, 2.29
                vol, amt = 3_500_000, 8_000_000.0
            if scenario == "upper_hit":
                if i == 71:
                    o, h, low, c = 2.32, 2.40, 2.30, 2.38
                    vol, amt = 3_200_000, 7_600_000.0
                elif i == 73:
                    # Hits +30% above entry_open=2.32 (target 3.016)
                    o, h, low, c = 2.50, 3.10, 2.48, 3.05
                    vol, amt = 5_000_000, 15_000_000.0
                elif i > 73:
                    o, h, low, c = 3.05, 3.10, 3.00, 3.06
            elif scenario == "gap_down":
                if i == 71:
                    o, h, low, c = 2.30, 2.35, 2.28, 2.32
                    vol, amt = 3_200_000, 7_400_000.0
                elif i == 72:
                    # Direct opening gap below -15% stop (2.30 * 0.85 = 1.955) -> actual open exit!
                    o, h, low, c = 1.70, 1.75, 1.65, 1.72
                    vol, amt = 4_000_000, 6_800_000.0
                elif i > 72:
                    o, h, low, c = 1.72, 1.75, 1.68, 1.70
            elif scenario == "timeout":
                if i >= 71:
                    o, h, low, c = 2.30, 2.45, 2.22, 2.38
                    vol, amt = 1_500_000, 3_500_000.0
            rows.append({
                "stock_code": code, "trade_date": d,
                "open": o, "high": h, "low": low, "close": c,
                "volume": vol, "amount": amt, "turnover_rate": 0.2,
            })
        return rows

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001", "00002", "00003"],
                "name": ["UP", "GAPDN", "TOUT"],
                "board": ["Main Board", "Main Board", "Main Board"],
                "currency": ["HKD", "HKD", "HKD"],
                "board_lot": pd.Series([1000, 1000, 1000], dtype="Int64"),
                "instrument_type": ["ordinary", "ordinary", "ordinary"],
            }),
            sessions[-1],
            "hkex_securities_list",
            "current_survivors_backfill",
        )
        store.save_trading_calendar(cal.build_calendar_frame(sessions[0], sessions[-1]))
        all_rows = _bars_for("00001", "upper_hit") + _bars_for("00002", "gap_down") + _bars_for("00003", "timeout")
        df_all = pd.DataFrame(all_rows)
        store.save_bars(df_all, "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")
        tr_df = df_all.copy()
        tr_df["currency"] = "HKD"
        tr_df["provider_used"] = "tr_verified_qfq"
        store.replace_adjusted_daily_bars_scope(tr_df, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2")
    res = export_data_product(settings, output_dir=tmp_path / "dist", version="v_mon", policy_version="policy_v2")
    return Path(res["bundle_dir"]), sessions


def test_daily_scan_tail_matches_full_features(tmp_path):
    bdir, sessions = _make_monitor_bundle(tmp_path, n_sessions=110)
    as_of = sessions[70]
    out_dir = tmp_path / "daily_out"

    scan_res = run_daily_scan(bdir, output_dir=out_dir, as_of=as_of, lookback_calendar_days=140)
    assert scan_res["scan_date"] == str(as_of)
    assert scan_res["g_count"] == 3
    assert scan_res["i_top5_count"] == 3
    assert (out_dir / "daily_scan_latest.md").exists()
    assert (out_dir / f"daily_scan_{as_of.isoformat()}.csv").exists()

    full_feat = build_unified_surge_features(bdir)
    full_d = full_feat[full_feat["trade_date"] == as_of].set_index("stock_code")
    tail_c = pd.read_csv(out_dir / "daily_scan_latest.csv", dtype={"stock_code": str}).set_index("stock_code")

    for code in ("00001", "00002", "00003"):
        for col in ("vr20_mean", "vr40_mean", "ar20_med", "ret_5d", "rv_20_prev", "range_20_prev", "persist_amt_5d"):
            np.testing.assert_allclose(float(tail_c.loc[code, col]), float(full_d.loc[code, col]), rtol=1e-12, atol=1e-12)


def test_paper_track_idempotent_and_forward_backfill(tmp_path):
    bdir, sessions = _make_monitor_bundle(tmp_path, n_sessions=110)
    ledger = tmp_path / "monitor" / "paper_track_ledger.csv"
    sig_date = sessions[70]

    # 1) On signal day: entry pending
    r0 = update_paper_track(bdir, ledger_path=ledger, as_of=sig_date, rules=("G_HYBRID_FRESH_IGNITION",))
    assert r0["added_rows"] == 3
    df0 = pd.read_csv(ledger, dtype={"stock_code": str})
    assert (df0["tb_status"] == "pending_entry").all()
    assert (df0["record_mode"] == "live_recorded").all()

    # 2) Idempotent re-run on same date adds 0 rows
    r0_dup = update_paper_track(bdir, ledger_path=ledger, as_of=sig_date, rules=("G_HYBRID_FRESH_IGNITION",))
    assert r0_dup["added_rows"] == 0
    assert r0_dup["total_rows"] == 3

    # 3) Advance 5 sessions: 00001 hit +30%, 00002 gapped down at open (1.70/2.30-1), 00003 still open!
    r1 = update_paper_track(bdir, ledger_path=ledger, as_of=sessions[75], rules=("G_HYBRID_FRESH_IGNITION",))
    assert r1["total_rows"] == 3
    df1 = pd.read_csv(ledger, dtype={"stock_code": str}).set_index("stock_code")
    assert df1.loc["00001", "tb_status"] == "complete_upper_hit"
    assert abs(float(df1.loc["00001", "tb_exit_ret"]) - 0.30) < 1e-9
    assert df1.loc["00002", "tb_status"] == "complete_lower_hit"
    assert abs(float(df1.loc["00002", "tb_exit_ret"]) - (1.70 / 2.30 - 1.0)) < 1e-9
    assert df1.loc["00003", "tb_status"] == "open"
    assert pd.notna(df1.loc["00003", "ret_3d_fwd"])
    assert pd.notna(df1.loc["00003", "ret_5d_fwd"])
    assert pd.isna(df1.loc["00003", "ret_20d_fwd"])

    # 4) Advance past horizon (session 95): 00003 resolves complete_timeout
    update_paper_track(bdir, ledger_path=ledger, as_of=sessions[95], rules=("G_HYBRID_FRESH_IGNITION",))
    df2 = pd.read_csv(ledger, dtype={"stock_code": str}).set_index("stock_code")
    assert df2.loc["00003", "tb_status"] == "complete_timeout"
    assert int(df2.loc["00003", "tb_holding_sessions"]) == 20
    assert pd.notna(df2.loc["00003", "ret_20d_fwd"])
    assert (tmp_path / "monitor" / "paper_track_summary.csv").exists()
    assert (tmp_path / "monitor" / "paper_track_summary.md").exists()


def test_daily_scan_and_paper_track_cli_backfill(tmp_path):
    bdir, sessions = _make_monitor_bundle(tmp_path, n_sessions=100)
    out_dir = tmp_path / "cli_mon"
    ledger = out_dir / "ledger.csv"
    rc1 = _run(build_parser().parse_args([
        "paper-track", "--bundle", str(bdir), "--ledger", str(ledger),
        "--as-of", str(sessions[72]), "--backfill-sessions", "5",
    ]))
    assert rc1 == 0
    df = pd.read_csv(ledger, dtype={"stock_code": str})
    assert not df.empty
    assert (df["record_mode"] == "seeded_replay").all()

    rc2 = _run(build_parser().parse_args([
        "daily-scan", "--bundle", str(bdir), "--output-dir", str(out_dir),
        "--ledger", str(ledger), "--as-of", str(sessions[92]), "--update-ledger",
    ]))
    assert rc2 == 0
    assert (out_dir / "daily_scan_latest.csv").exists()
    assert (out_dir / "paper_track_summary.md").exists()


def test_paper_track_independent_rule_cooldown_and_provenance(tmp_path):
    bdir, sessions = _make_monitor_bundle(tmp_path, n_sessions=110)
    ledger = tmp_path / "monitor" / "paper_track_ledger.csv"
    prior_date = sessions[68]
    sig_date = sessions[70]

    # Seed an earlier F-only fresh signal on session 68 (2 sessions before G fires on session 70).
    ledger.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "signal_date": prior_date,
        "stock_code": "00001",
        "board": "Main Board",
        "record_mode": "live_recorded",
        "rules_triggered": "F_PVB_40D_CLEAN",
        "fresh_rules": "F_PVB_40D_CLEAN",
        "in_cooldown_10s": False,
        "dataset_version": "old_bundle",
        "policy_version": "policy_v2",
        "code_commit": "abc1234",
        "data_as_of_date": str(prior_date),
        "calculated_at": "2026-01-01T00:00:00+00:00",
        "tr_close_sig": 2.1,
        "profit_take": 0.30,
        "stop_loss": -0.15,
        "horizon": 20,
    }]).to_csv(ledger, index=False)

    update_paper_track(
        bdir,
        ledger_path=ledger,
        as_of=sig_date,
        rules=("G_HYBRID_FRESH_IGNITION", "F_PVB_40D_CLEAN"),
    )
    df = pd.read_csv(ledger, dtype={"stock_code": str})
    row_70 = df[(df["stock_code"] == "00001") & (pd.to_datetime(df["signal_date"]).dt.date == sig_date)].iloc[0]
    row_68 = df[(df["stock_code"] == "00001") & (pd.to_datetime(df["signal_date"]).dt.date == prior_date)].iloc[0]

    # F is in cooldown from session 68, while G MUST stay fresh!
    assert "F_PVB_40D_CLEAN" in str(row_70["rules_triggered"])
    assert "G_HYBRID_FRESH_IGNITION" in str(row_70["rules_triggered"])
    assert str(row_70["fresh_rules"]) == "G_HYBRID_FRESH_IGNITION"
    assert not bool(row_70["in_cooldown_10s"])

    # Provenance stamped on new rows and preserved on old rows.
    assert row_70["dataset_version"] == bdir.name
    assert row_70["policy_version"] == "policy_v2"
    assert str(row_70["code_commit"])
    assert str(row_70["data_as_of_date"]) == str(sig_date)
    assert str(row_70["calculated_at"])
    assert row_68["dataset_version"] == "old_bundle"
    assert row_68["code_commit"] == "abc1234"

    # Per-rule summary counts G_FRESH separately from F_FRESH for 00001.
    sum_df = pd.read_csv(tmp_path / "monitor" / "paper_track_summary.csv").set_index("slice")
    assert int(sum_df.loc["G_HYBRID_FRESH_IGNITION_FRESH", "total_rows"]) == 3
    assert int(sum_df.loc["F_PVB_40D_CLEAN_FRESH", "total_rows"]) == 3  # 00001@68 + 00002@70 + 00003@70


def test_parallel_h30_exit_profiles_and_mc2m_rule(tmp_path):
    cfg = tmp_path / "config_p.yaml"
    cfg.write_text(
        f"""
data:
  directory: "{tmp_path / 'data_p'}"
  reports_directory: "{tmp_path / 'reports_p'}"
provider:
  name: canonical
  adjustment: raw
""",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2026, 9, 30))[:140]
    sig_idx = 90
    sig_date = sessions[sig_idx]

    rows = []
    for code, mode in (("00001", "g_dual_only"), ("00002", "mc_2m_hit")):
        for i, d in enumerate(sessions):
            px = 2.0 + 0.002 * i
            o, h, low, c = px, px * 1.01, px * 0.99, px * 1.005
            vol, amt = 1_000_000, 2_000_000.0
            if mode == "g_dual_only" and i in (sig_idx - 2, sig_idx - 1):
                vol, amt = 2_000_000, 4_000_000.0
            if mode == "mc_2m_hit" and i in (sig_idx - 3, sig_idx - 2, sig_idx - 1):
                vol, amt = 1_800_000, 3_600_000.0
            if i == sig_idx:
                o, h, low, c = px + 0.02, px + 0.16, px + 0.01, px + 0.15
                vol, amt = 5_000_000, 11_500_000.0
            elif i > sig_idx:
                # Sideways drift post-signal so both 20d and 30d resolve cleanly via timeout.
                o, h, low, c = 2.33, 2.45, 2.25, 2.38
                vol, amt = 1_200_000, 2_800_000.0
            rows.append({
                "stock_code": code, "trade_date": d,
                "open": o, "high": h, "low": low, "close": c,
                "volume": vol, "amount": amt, "turnover_rate": 0.2,
            })

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001", "00002"],
                "name": ["GDUAL", "MC2M"],
                "board": ["Main Board", "Main Board"],
                "currency": ["HKD", "HKD"],
                "board_lot": pd.Series([1000, 1000], dtype="Int64"),
                "instrument_type": ["ordinary", "ordinary"],
            }),
            sessions[-1],
            "hkex_securities_list",
            "current_survivors_backfill",
        )
        store.save_trading_calendar(cal.build_calendar_frame(sessions[0], sessions[-1]))
        df_all = pd.DataFrame(rows)
        store.save_bars(df_all, "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")
        tr_df = df_all.copy()
        tr_df["currency"] = "HKD"
        tr_df["provider_used"] = "tr_verified_qfq"
        store.replace_adjusted_daily_bars_scope(tr_df, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2")
    bdir = Path(export_data_product(settings, output_dir=tmp_path / "dist_p", version="v_par", policy_version="policy_v2")["bundle_dir"])

    out_dir = tmp_path / "parallel_mon"
    ledger = out_dir / "paper_track_ledger.csv"

    scan = run_daily_scan(bdir, output_dir=out_dir, as_of=sig_date, lookback_calendar_days=220, update_ledger=True, ledger_path=ledger)
    assert scan["g_dual_h30_count"] == 2
    assert scan["mc_2m_h30_count"] == 1  # Only 00002 has persist_amt_5d >= 4!
    scan_df = pd.read_csv(out_dir / "daily_scan_latest.csv", dtype={"stock_code": str}).set_index("stock_code")
    for col in ("vr10_med", "ar10_med", "tr_close", "high_max_10_prev", "G_DUAL_RV6_H30_P50_S20", "MC_2M_BRK10_P4_H30_P50_S20"):
        assert col in scan_df.columns
    assert bool(scan_df.loc["00001", "G_DUAL_RV6_H30_P50_S20"])
    assert not bool(scan_df.loc["00001", "MC_2M_BRK10_P4_H30_P50_S20"])
    assert bool(scan_df.loc["00002", "MC_2M_BRK10_P4_H30_P50_S20"])

    # Ledger keeps separate parallel rows for 20d (+30/-15) and 30d (+50/-20) on same (signal_date, stock_code).
    df_sig = pd.read_csv(ledger, dtype={"stock_code": str})
    s002 = df_sig[(df_sig["stock_code"] == "00002") & (pd.to_datetime(df_sig["signal_date"]).dt.date == sig_date)]
    assert sorted(s002["horizon"].astype(int).tolist()) == [20, 30]
    row_20 = s002[s002["horizon"].astype(int) == 20].iloc[0]
    row_30 = s002[s002["horizon"].astype(int) == 30].iloc[0]
    assert "G_HYBRID_FRESH_IGNITION" in str(row_20["rules_triggered"])
    assert "G_DUAL_RV6_H30_P50_S20" in str(row_30["rules_triggered"])
    assert "MC_2M_BRK10_P4_H30_P50_S20" in str(row_30["rules_triggered"])
    assert float(row_30["profit_take"]) == 0.50 and float(row_30["stop_loss"]) == -0.20

    # Idempotent re-run adds 0 duplicate rows across either exit profile.
    dup = update_paper_track(bdir, ledger_path=ledger, as_of=sig_date, lookback_calendar_days=220)
    assert dup["added_rows"] == 0

    # Advance past 20d (session 112): 20d row resolves complete_timeout while 30d row stays open!
    update_paper_track(bdir, ledger_path=ledger, as_of=sessions[sig_idx + 22], lookback_calendar_days=220)
    df_mid = pd.read_csv(ledger, dtype={"stock_code": str})
    s002_mid = df_mid[(df_mid["stock_code"] == "00002") & (pd.to_datetime(df_mid["signal_date"]).dt.date == sig_date)].set_index("horizon")
    assert s002_mid.loc[20, "tb_status"] == "complete_timeout"
    assert s002_mid.loc[30, "tb_status"] == "open"

    # Advance past 30d (session 125): 30d row resolves complete_timeout with ret_30d_fwd populated.
    update_paper_track(bdir, ledger_path=ledger, as_of=sessions[sig_idx + 35], lookback_calendar_days=220)
    df_end = pd.read_csv(ledger, dtype={"stock_code": str})
    s002_end = df_end[(df_end["stock_code"] == "00002") & (pd.to_datetime(df_end["signal_date"]).dt.date == sig_date)].set_index("horizon")
    assert s002_end.loc[30, "tb_status"] == "complete_timeout"
    assert int(s002_end.loc[30, "tb_holding_sessions"]) == 30
    assert pd.notna(s002_end.loc[30, "ret_30d_fwd"])
    assert pd.isna(s002_end.loc[20, "ret_30d_fwd"])

    sum_df = pd.read_csv(out_dir / "paper_track_summary.csv").set_index("slice")
    assert int(sum_df.loc["G_DUAL_RV6_H30_P50_S20_FRESH", "total_rows"]) == 2
    assert int(sum_df.loc["MC_2M_BRK10_P4_H30_P50_S20_FRESH", "total_rows"]) == 1


def test_touch_star_rules_zero_miss_scan_and_live_ledger(tmp_path: Path) -> None:
    cfg = tmp_path / "config_t.yaml"
    cfg.write_text(
        f"""
data:
  directory: "{tmp_path / 'data_t'}"
  database: "{tmp_path / 'data_t' / 'research.duckdb'}"
  raw_directory: "{tmp_path / 'data_t' / 'raw'}"
  reports_directory: "{tmp_path / 'reports_t'}"
provider:
  name: canonical
  adjustment: raw
""",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2026, 9, 30))[:140]
    sig_idx = 90
    sig_date = sessions[sig_idx]

    rows = []
    for code, mode in (("00010", "all_3"), ("00011", "vr5_only"), ("00012", "ca_blocked")):
        for i, d in enumerate(sessions):
            px = 2.0 + 0.004 * i
            o, h, low, c = px, px * 1.01, px * 0.99, px * 1.005
            vol, amt = 1_000_000, 2_000_000.0
            if mode in ("all_3", "ca_blocked"):
                if i in (sig_idx - 3, sig_idx - 2, sig_idx - 1):
                    vol, amt = 1_600_000, 3_200_000.0
                if i == sig_idx:
                    o, h, low, c = px + 0.02, px + 0.20, px + 0.01, px + 0.18
                    vol, amt = 8_000_000, 16_000_000.0
            else:
                # 00011: elevated historical volume on -20..-10 keeps vr20_mean < 2.0
                # and high > sig close prevents breakout_40 while vr5_mean >= 4.0.
                if sig_idx - 20 <= i <= sig_idx - 10:
                    vol, amt = 4_000_000, 1_000_000.0
                    h = px * 1.25
                elif sig_idx - 9 <= i <= sig_idx - 6:
                    vol, amt = 1_000_000, 1_000_000.0
                elif i in (sig_idx - 5, sig_idx - 4):
                    vol, amt = 200_000, 400_000.0
                elif i in (sig_idx - 3, sig_idx - 2, sig_idx - 1):
                    vol, amt = 800_000, 1_600_000.0
                if i == sig_idx:
                    o, h, low, c = px + 0.01, px + 0.12, px, px + 0.10
                    vol, amt = 3_000_000, 4_500_000.0
            rows.append({
                "stock_code": code, "trade_date": d,
                "open": o, "high": h, "low": low, "close": c,
                "volume": vol, "amount": amt, "turnover_rate": 0.2,
            })

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00010", "00011", "00012"],
                "name": ["ALL3", "VR5ONLY", "CABLOCK"],
                "board": ["Main Board", "Main Board", "Main Board"],
                "currency": ["HKD", "HKD", "HKD"],
                "board_lot": pd.Series([1000, 1000, 1000], dtype="Int64"),
                "instrument_type": ["ordinary", "ordinary", "ordinary"],
            }),
            sessions[-1],
            "hkex_securities_list",
            "current_survivors_backfill",
        )
        store.save_trading_calendar(cal.build_calendar_frame(sessions[0], sessions[-1]))
        df_all = pd.DataFrame(rows)
        store.save_bars(df_all, "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")
        tr_df = df_all.copy()
        tr_df["currency"] = "HKD"
        tr_df["provider_used"] = "tr_verified_qfq"
        store.replace_adjusted_daily_bars_scope(tr_df, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2")
        store.conn.execute(
            """
            INSERT INTO corporate_action_events
              (provider_name, stock_code, ex_date, action_type, split_ratio, cash_dividend, raw_factor, description, pulled_at)
            VALUES ('sina_finance', '00012', ?, 'qfq_factor', NULL, 0.10, 1.0, 'test CA', TIMESTAMP '2026-12-24 00:00:00')
            """,
            [sig_date],
        )

    bdir = Path(export_data_product(settings, output_dir=tmp_path / "dist_t", version="v_touch", policy_version="policy_v2")["bundle_dir"])
    out_dir = tmp_path / "touch_mon"
    ledger = out_dir / "paper_track_ledger.csv"

    scan = run_daily_scan(bdir, output_dir=out_dir, as_of=sig_date, lookback_calendar_days=220, update_ledger=True, ledger_path=ledger)
    assert scan["touch_10d_p15_count"] == 1
    assert scan["touch_15d_p15_count"] == 3
    assert scan["touch_15d_p30_count"] == 1

    scan_df = pd.read_csv(out_dir / "daily_scan_latest.csv", dtype={"stock_code": str}).set_index("stock_code")
    # 00010 triggers all 3.
    assert bool(scan_df.loc["00010", "TOUCH_10D_P15_VR5_P3"])
    assert bool(scan_df.loc["00010", "TOUCH_15D_P15_VR4_P4"])
    assert bool(scan_df.loc["00010", "TOUCH_15D_P30_VR5_P4"])
    # 00011 has vr20_mean < 2.0 (misses A/B/C/D/F/G/MC200) yet is still scanned via TOUCH_15D_P15_VR4_P4!
    assert float(scan_df.loc["00011", "vr20_mean"]) < 2.0
    assert float(scan_df.loc["00011", "vr5_mean"]) >= 4.0
    assert not bool(scan_df.loc["00011", "A_VAS_VR20_AMT"])
    assert not bool(scan_df.loc["00011", "F_PVB_40D_CLEAN"])
    assert bool(scan_df.loc["00011", "TOUCH_15D_P15_VR4_P4"])
    assert not bool(scan_df.loc["00011", "TOUCH_10D_P15_VR5_P3"])
    assert not bool(scan_df.loc["00011", "TOUCH_15D_P30_VR5_P4"])
    # 00012 is blocked from clean_only rules (10d+15%, 15d+30%) by ca_prev_5s, passes 15d+15%.
    assert bool(scan_df.loc["00012", "ca_prev_5s"])
    assert not bool(scan_df.loc["00012", "TOUCH_10D_P15_VR5_P3"])
    assert not bool(scan_df.loc["00012", "TOUCH_15D_P30_VR5_P4"])
    assert bool(scan_df.loc["00012", "TOUCH_15D_P15_VR4_P4"])

    # Paper ledger separates (10, +0.15, -0.15), (15, +0.15, -0.15), (15, +0.30, -0.15) as live_recorded.
    led = pd.read_csv(ledger, dtype={"stock_code": str})
    s010 = led[led["stock_code"] == "00010"]
    assert set(zip(s010["horizon"].astype(int), s010["profit_take"].round(2), s010["stop_loss"].round(2))) >= {
        (10, 0.15, -0.15),
        (15, 0.15, -0.15),
        (15, 0.30, -0.15),
    }
    assert (led["record_mode"] == "live_recorded").all()

    sum_df = pd.read_csv(out_dir / "paper_track_summary.csv").set_index("slice")
    assert int(sum_df.loc["TOUCH_10D_P15_VR5_P3_FRESH", "total_rows"]) == 1
    assert int(sum_df.loc["TOUCH_15D_P15_VR4_P4_FRESH", "total_rows"]) == 3
    assert int(sum_df.loc["TOUCH_15D_P30_VR5_P4_FRESH", "total_rows"]) == 1

    # hit_reason is populated on both daily scan and paper ledger with exact threshold explanations.
    assert "【10天冲+15%】" in str(scan_df.loc["00010", "hit_reason"])
    assert "【15天冲+15%】" in str(scan_df.loc["00011", "hit_reason"])
    r10 = s010[s010["horizon"].astype(int) == 10].iloc[0]
    assert "【10天冲+15%】" in str(r10["hit_reason"])
    assert "5日量比" in str(r10["hit_reason"])
    assert pd.notna(r10["vr5_mean"]) and float(r10["vr5_mean"]) >= 5.0

    # Legacy ledger rows missing hit_reason get enriched while keeping record_mode == live_recorded.
    legacy = led.copy()
    legacy["hit_reason"] = ""
    legacy["vr5_mean"] = float("nan")
    legacy.to_csv(ledger, index=False)
    update_paper_track(bdir, ledger_path=ledger, as_of=sig_date, lookback_calendar_days=220)
    enriched = pd.read_csv(ledger, dtype={"stock_code": str})
    assert (enriched["record_mode"] == "live_recorded").all()
    e10 = enriched[(enriched["stock_code"] == "00010") & (enriched["horizon"].astype(int) == 10)].iloc[0]
    assert "【10天冲+15%】" in str(e10["hit_reason"])
    assert pd.notna(e10["vr5_mean"]) and float(e10["vr5_mean"]) >= 5.0

    # Custom parameter evaluation (5d, +5%, no stop-loss / -15% stop-loss) never mutates the CSV on disk.
    from hkrocket.research.daily_monitor import evaluate_ledger_custom_params

    before_bytes = ledger.read_bytes()
    ce_nostop = evaluate_ledger_custom_params(bdir, ledger, horizon=5, profit_take=0.05, stop_loss=None)
    assert ce_nostop["horizon"] == 5 and ce_nostop["stop_loss"] is None
    assert ce_nostop["evaluated_count"] == len(enriched)
    k10 = f"{sig_date.isoformat()}|00010|10|0.1500|-0.1500"
    k15_15 = f"{sig_date.isoformat()}|00010|15|0.1500|-0.1500"
    k15_30 = f"{sig_date.isoformat()}|00010|15|0.3000|-0.1500"
    assert k10 in ce_nostop["rows"]
    assert k15_15 in ce_nostop["rows"] and k15_30 in ce_nostop["rows"]
    assert ce_nostop["rows"][k10]["horizon"] == 5
    assert ce_nostop["rows"][k10]["stop_loss"] is None
    assert ce_nostop["rows"][k10]["tb_status"] in ("complete_upper_hit", "complete_timeout", "open")
    ce_stop = evaluate_ledger_custom_params(bdir, ledger, horizon=5, profit_take=0.05, stop_loss=-0.15)
    assert ce_stop["rows"][k10]["stop_loss"] == -0.15
    assert ledger.read_bytes() == before_bytes


def test_ledger_forward_gap_and_invalid_ohlc_semantics():
    from datetime import timedelta

    from hkrocket.research.daily_monitor import _evaluate_ledger_row_forward, _summarize_paper_ledger

    dates = [date(2025, 3, 3) + timedelta(days=i) for i in range(10)]
    date_to_sidx = {d: i for i, d in enumerate(dates)}
    base_row = {
        "signal_date": dates[0],
        "profit_take": 0.15,
        "stop_loss": -0.15,
        "horizon": 5,
        "tr_close_sig": 10.0,
    }

    def _bar(i: int, o=10.0, h=10.2, low=9.9, c=10.1, vol=1000.0):
        return {
            "session_index": i, "trade_date": dates[i],
            "raw_open": o, "raw_volume": vol,
            "tr_open": o, "tr_high": h, "tr_low": low, "tr_close": c,
        }

    # (a) Missing session 2 BEFORE session 3 hits +15% -> MUST return suspended_or_gap_window!
    bars_gap_before = pd.DataFrame([_bar(1), _bar(3, o=10.5, h=12.0, low=10.4, c=11.8), _bar(4), _bar(5)])
    r_a = _evaluate_ledger_row_forward(base_row, bars_gap_before, date_to_sidx, dates[6])
    assert r_a["tb_status"] == "suspended_or_gap_window"

    # (b) Invalid OHLC on session 2 BEFORE session 3 hits +15% -> MUST return invalid_future_prices!
    bars_bad_before = pd.DataFrame([_bar(1), _bar(2, o=10.0, h=9.0, low=11.0, c=10.0), _bar(3, o=10.5, h=12.0, low=10.4, c=11.8)])
    r_b = _evaluate_ledger_row_forward(base_row, bars_bad_before, date_to_sidx, dates[6])
    assert r_b["tb_status"] == "invalid_future_prices"

    # (c) Upper hit cleanly resolved on session 2 BEFORE session 4 gap -> stays complete_upper_hit!
    bars_gap_after = pd.DataFrame([_bar(1), _bar(2, o=10.2, h=11.8, low=10.1, c=11.6), _bar(4)])
    r_c = _evaluate_ledger_row_forward(base_row, bars_gap_after, date_to_sidx, dates[6])
    assert r_c["tb_status"] == "complete_upper_hit"
    assert abs(float(r_c["tb_exit_ret"]) - 0.15) < 1e-9

    # (d) Suspension gap followed by resume gap-up past upper barrier -> still suspended_or_gap_window!
    bars_resume = pd.DataFrame([_bar(1), _bar(5, o=14.0, h=14.5, low=13.5, c=14.2)])
    r_d = _evaluate_ledger_row_forward(base_row, bars_resume, date_to_sidx, dates[6])
    assert r_d["tb_status"] == "suspended_or_gap_window"

    # Summary slices separate live_recorded and seeded_replay cleanly.
    led_df = pd.DataFrame([
        {
            "record_mode": "live_recorded", "in_cooldown_10s": False,
            "rules_triggered": "G_HYBRID_FRESH_IGNITION", "fresh_rules": "G_HYBRID_FRESH_IGNITION",
            "tb_status": "complete_upper_hit", "tb_exit_ret": 0.30,
            "upper_hit_any_so_far": True, "mfe_so_far": 0.32, "mae_so_far": -0.02,
            "tb_holding_sessions": 4, "entry_gap_pct": 0.01, "latest_ret": 0.30,
        },
        {
            "record_mode": "seeded_replay", "in_cooldown_10s": False,
            "rules_triggered": "G_HYBRID_FRESH_IGNITION", "fresh_rules": "G_HYBRID_FRESH_IGNITION",
            "tb_status": "complete_lower_hit", "tb_exit_ret": -0.15,
            "upper_hit_any_so_far": False, "mfe_so_far": 0.03, "mae_so_far": -0.16,
            "tb_holding_sessions": 3, "entry_gap_pct": 0.02, "latest_ret": -0.15,
        },
    ])
    sm = _summarize_paper_ledger(led_df, ("G_HYBRID_FRESH_IGNITION",)).set_index("slice")
    assert "LIVE_RECORDED_FRESH" in sm.index
    assert "SEEDED_REPLAY_FRESH" in sm.index
    assert "G_HYBRID_FRESH_IGNITION_REPLAY_FRESH" in sm.index
    assert float(sm.loc["LIVE_RECORDED_FRESH", "closed_gross_ret_mean"]) == 0.30
    assert float(sm.loc["SEEDED_REPLAY_FRESH", "closed_gross_ret_mean"]) == -0.15


def test_paper_track_records_evaluation_provenance_columns(tmp_path):
    bdir, sessions = _make_monitor_bundle(tmp_path, n_sessions=100)
    ledger = tmp_path / "monitor" / "ledger_prov.csv"
    update_paper_track(bdir, ledger_path=ledger, as_of=sessions[70], rules=("G_HYBRID_FRESH_IGNITION",))
    update_paper_track(bdir, ledger_path=ledger, as_of=sessions[75], rules=("G_HYBRID_FRESH_IGNITION",))
    df = pd.read_csv(ledger, dtype={"stock_code": str})
    for col in ("evaluation_dataset_version", "evaluation_policy_version", "evaluation_code_commit", "evaluation_as_of_date"):
        assert col in df.columns
        assert df[col].notna().all()
    assert (df["evaluation_as_of_date"].astype(str) == str(sessions[75])).all()
    assert (df["data_as_of_date"].astype(str) == str(sessions[70])).all()


def test_ledger_exit_truncated_mae_mfe_and_entry_timing():
    from datetime import timedelta

    from hkrocket.research.daily_monitor import _evaluate_ledger_row_forward

    dates = [date(2025, 4, 1) + timedelta(days=i) for i in range(12)]
    date_to_sidx = {d: i for i, d in enumerate(dates)}
    base_row = {
        "signal_date": dates[0],
        "profit_take": 0.15,
        "stop_loss": -0.15,
        "horizon": 5,
        "tr_close_sig": 10.0,
    }

    def _bar(i: int, o=10.0, h=10.2, low=9.9, c=10.1, vol=1000.0):
        return {
            "session_index": i, "trade_date": dates[i],
            "raw_open": o, "raw_volume": vol,
            "tr_open": o, "tr_high": h, "tr_low": low, "tr_close": c,
        }

    # 1) Stop-loss on day 2, then massive rally +30% on day 4 -> upper_hit_any_so_far MUST stay False!
    bars_sl_then_rally = pd.DataFrame([
        _bar(1, o=10.0, h=10.1, low=9.8, c=9.9),
        _bar(2, o=9.9, h=10.0, low=8.3, c=8.5),   # hits -15% (8.5)
        _bar(3, o=8.6, h=9.5, low=8.5, c=9.4),
        _bar(4, o=9.5, h=13.0, low=9.4, c=12.8),  # +30% post-exit rally!
        _bar(5, o=12.8, h=13.2, low=12.5, c=13.0),
    ])
    r1 = _evaluate_ledger_row_forward(base_row, bars_sl_then_rally, date_to_sidx, dates[6])
    assert r1["tb_status"] == "complete_lower_hit"
    assert r1["entry_timing"] == "next_session_entry"
    assert r1["upper_hit_any_so_far"] is False
    assert r1["upper_hit_any_full_window"] is True
    assert abs(float(r1["mfe_until_exit"]) - 0.01) < 1e-9
    assert abs(float(r1["mfe_full_window"]) - 0.32) < 1e-9

    # 2) Profit-take on day 2 (H=11.8 > PT=11.5), then crash -40% on day 4 ->
    #    mfe_until_exit MUST cap at confirmed PT (+0.15, NOT +0.18!), mae_until_exit stays -0.01, ambiguous=True!
    bars_pt_then_crash = pd.DataFrame([
        _bar(1, o=10.0, h=10.2, low=9.9, c=10.1),
        _bar(2, o=10.2, h=11.8, low=10.1, c=11.6),  # hits +15% (11.5), then overshoots to 11.8
        _bar(3, o=11.0, h=11.1, low=9.0, c=9.2),
        _bar(4, o=9.0, h=9.1, low=6.0, c=6.1),      # -40% post-exit crash!
        _bar(5, o=6.1, h=6.5, low=6.0, c=6.2),
    ])
    r2 = _evaluate_ledger_row_forward(base_row, bars_pt_then_crash, date_to_sidx, dates[6])
    assert r2["tb_status"] == "complete_upper_hit"
    assert r2["exit_day_path_ambiguous"] is True
    assert abs(float(r2["mfe_until_exit"]) - 0.15) < 1e-9
    assert abs(float(r2["mae_until_exit"]) - (-0.01)) < 1e-9
    assert abs(float(r2["mae_full_window"]) - (-0.40)) < 1e-9

    # 2b) Intraday PT bar with low=-8% and high=+22% (O=+1%, C=+16%, PT=+15%):
    #     neither -8% nor +22% may leak into until_exit!
    bars_pt_exit_bar_both = pd.DataFrame([
        _bar(1, o=10.0, h=10.1, low=9.9, c=10.0),
        _bar(2, o=10.1, h=12.2, low=9.2, c=11.6),
    ])
    r2b = _evaluate_ledger_row_forward(base_row, bars_pt_exit_bar_both, date_to_sidx, dates[6])
    assert r2b["tb_status"] == "complete_upper_hit"
    assert r2b["exit_day_path_ambiguous"] is True
    assert abs(float(r2b["mfe_until_exit"]) - 0.15) < 1e-9
    assert abs(float(r2b["mae_until_exit"]) - (-0.01)) < 1e-9
    assert abs(float(r2b["mfe_full_window"]) - 0.22) < 1e-9
    assert abs(float(r2b["mae_full_window"]) - (-0.08)) < 1e-9

    # 2c) Intraday SL bar plunging to -30% and spiking to +5% (SL=-15%):
    #     until_exit MUST cap at -15% / +1% (NOT -30% / +5%!).
    bars_sl_exit_bar = pd.DataFrame([
        _bar(1, o=10.0, h=10.1, low=9.9, c=10.0),
        _bar(2, o=9.9, h=10.5, low=7.0, c=7.5),
    ])
    r2c = _evaluate_ledger_row_forward(base_row, bars_sl_exit_bar, date_to_sidx, dates[6])
    assert r2c["tb_status"] == "complete_lower_hit"
    assert r2c["exit_day_path_ambiguous"] is True
    assert abs(float(r2c["mae_until_exit"]) - (-0.15)) < 1e-9
    assert abs(float(r2c["mfe_until_exit"]) - 0.01) < 1e-9
    assert abs(float(r2c["mae_full_window"]) - (-0.30)) < 1e-9
    assert abs(float(r2c["mfe_full_window"]) - 0.05) < 1e-9

    # 3) Open-gap stop-loss on day 2 (open=8.0, low=6.0) -> mae_until_exit MUST be -0.20 (NOT -0.40)!
    bars_gap_sl = pd.DataFrame([
        _bar(1, o=10.0, h=10.1, low=9.9, c=10.0),
        _bar(2, o=8.0, h=8.5, low=6.0, c=6.5),
        _bar(3, o=6.5, h=7.0, low=6.2, c=6.8),
    ])
    r3 = _evaluate_ledger_row_forward(base_row, bars_gap_sl, date_to_sidx, dates[6])
    assert r3["tb_status"] == "complete_lower_hit"
    assert r3["exit_day_path_ambiguous"] is False
    assert abs(float(r3["tb_exit_ret"]) - (-0.20)) < 1e-9
    assert abs(float(r3["mae_until_exit"]) - (-0.20)) < 1e-9
    assert abs(float(r3["mae_full_window"]) - (-0.40)) < 1e-9

    # 4) Zero-volume future bar before exit -> MUST return suspended_or_gap_window!
    bars_zero_vol = pd.DataFrame([
        _bar(1, o=10.0, h=10.1, low=9.9, c=10.0, vol=1000.0),
        _bar(2, o=10.0, h=12.0, low=9.9, c=11.9, vol=0.0),
        _bar(3, o=11.9, h=12.1, low=11.5, c=12.0, vol=1000.0),
    ])
    r4 = _evaluate_ledger_row_forward(base_row, bars_zero_vol, date_to_sidx, dates[6])
    assert r4["tb_status"] == "suspended_or_gap_window"

    # 4b) Invalid OHLC (open > high or close < low) -> MUST return invalid_future_prices!
    bars_bad_oc = pd.DataFrame([
        _bar(1, o=10.0, h=10.1, low=9.9, c=10.0, vol=1000.0),
        _bar(2, o=12.0, h=11.0, low=9.9, c=10.5, vol=1000.0),
    ])
    r4b = _evaluate_ledger_row_forward(base_row, bars_bad_oc, date_to_sidx, dates[6])
    assert r4b["tb_status"] == "invalid_future_prices"

    # 5) Default strict T+1 rejects day-3 delayed entry as gap_entry; explicit max_entry_session_gap=5 allows delayed_resume_entry.
    bars_delayed = pd.DataFrame([_bar(3, o=10.0, h=10.2, low=9.9, c=10.1)])
    r5_strict = _evaluate_ledger_row_forward(base_row, bars_delayed, date_to_sidx, dates[9])
    assert r5_strict["entry_timing"] == "gap_entry"
    r5 = _evaluate_ledger_row_forward(base_row, bars_delayed, date_to_sidx, dates[9], max_entry_session_gap=5)
    assert r5["entry_timing"] == "delayed_resume_entry"
    assert r1["full_window_status"] == "complete"

    # 6) Bad bar and missing gap AFTER clean exit must stop full_contiguous and flag explicit status.
    bars_bad_after = pd.DataFrame([
        _bar(1, o=10.0, h=10.1, low=9.9, c=10.0),
        _bar(2, o=10.2, h=11.7, low=10.1, c=11.6),  # PT hit on day 2
        _bar(3, o=11.6, h=11.8, low=11.5, c=11.7, vol=0.0),  # zero-vol bad bar AFTER exit
        _bar(4, o=11.7, h=12.0, low=11.5, c=11.9),
    ])
    r6 = _evaluate_ledger_row_forward(base_row, bars_bad_after, date_to_sidx, dates[6])
    assert r6["tb_status"] == "complete_upper_hit"
    assert r6["full_window_status"] == "bad_bar_after_exit"

    bars_gap_after = pd.DataFrame([
        _bar(1, o=10.0, h=10.1, low=9.9, c=10.0),
        _bar(2, o=10.2, h=11.7, low=10.1, c=11.6),  # PT hit on day 2
        _bar(4, o=11.7, h=12.0, low=11.5, c=11.9),  # day 3 missing gap AFTER exit
    ])
    r6b = _evaluate_ledger_row_forward(base_row, bars_gap_after, date_to_sidx, dates[6])
    assert r6b["tb_status"] == "complete_upper_hit"
    assert r6b["full_window_status"] == "gap_after_exit"

    # 7) Split invalid_entry_data (zero-vol / bad open on entry bar) vs gap_entry (entry_gap > max_gap).
    bars_bad_entry = pd.DataFrame([_bar(1, o=10.0, h=10.2, low=9.9, c=10.1, vol=0.0)])
    r7a = _evaluate_ledger_row_forward(base_row, bars_bad_entry, date_to_sidx, dates[6])
    assert r7a["entry_timing"] == "invalid_entry_data"

    bars_gap_entry = pd.DataFrame([_bar(7, o=10.0, h=10.2, low=9.9, c=10.1)])
    r7b = _evaluate_ledger_row_forward(base_row, bars_gap_entry, date_to_sidx, dates[10])
    assert r7b["entry_timing"] == "gap_entry"


def test_chandelier_ledger_evaluator_and_provenance_isolation(tmp_path):
    from hkrocket.research.daily_monitor import _evaluate_ledger_row_chandelier, _summarize_paper_ledger, record_ml_signals_to_ledger

    dates = [date(2026, 3, d) for d in (2, 3, 4, 5, 6, 9, 10, 11, 12)]
    date_to_sidx = {d: i for i, d in enumerate(dates)}

    def _b(i: int, o: float, h: float, low: float, c: float, vol: float = 1000.0) -> dict:
        return {
            "stock_code": "00517", "trade_date": dates[i], "session_index": i,
            "raw_open": o, "raw_volume": vol, "tr_open": o, "tr_high": h, "tr_low": low, "tr_close": c,
        }

    ch_row = {
        "signal_date": dates[0], "stock_code": "00517", "horizon": 5, "stop_loss": -0.15,
        "ratchet_arm": 0.20, "ratchet_lock": 0.05, "trail_arm": 0.30, "trail_pct": 0.12,
        "entry_max_gap": 1, "tr_close_sig": 10.0, "exit_mode": "ratchet_chandelier",
    }
    # Day 1 arms trail (+40% peak=14.0 -> stop=14*0.88=12.32 on Day 2); Day 2 gaps below stop at 11.8 -> gap exit at 11.8!
    # Day 3 has zero-vol bad bar AFTER exit -> realized exit retained, full_window_status=bad_bar_after_exit.
    bars_trail = pd.DataFrame([
        _b(1, 10.0, 14.0, 9.8, 13.5),
        _b(2, 11.8, 12.6, 11.5, 12.2),
        _b(3, 12.2, 12.4, 12.0, 12.1, vol=0.0),
    ])
    r_ch = _evaluate_ledger_row_chandelier(ch_row, bars_trail, date_to_sidx, dates[6])
    assert r_ch["tb_status"] == "complete_chandelier_exit"
    assert r_ch["chandelier_reason"] == "chandelier_gap"
    assert r_ch["tb_exit_ret"] == pytest.approx(0.18)
    assert r_ch["full_window_status"] == "bad_bar_after_exit"
    assert r_ch["mfe_until_exit"] == pytest.approx(0.40)

    # Pre-exit gap aborts without settling past the missing day.
    bars_pre_gap = pd.DataFrame([_b(1, 10.0, 10.2, 9.9, 10.1), _b(3, 8.0, 8.2, 7.8, 8.0)])
    r_gap = _evaluate_ledger_row_chandelier(ch_row, bars_pre_gap, date_to_sidx, dates[6])
    assert r_gap["tb_status"] == "suspended_or_gap_window"
    assert pd.isna(r_gap["tb_exit_ret"])

    # Provenance isolation: existing seeded_replay row MUST NOT swallow a live_recorded ML row!
    import hashlib
    import json
    bdir = tmp_path / "v20261226_p2"
    bdir.mkdir()
    pd.DataFrame([{"exchange": "XHKG", "session_index": i, "trade_date": d} for i, d in enumerate(dates)]).to_parquet(bdir / "trading_calendar.parquet", index=False)
    bdf = pd.DataFrame([{"stock_code": "00517", "trade_date": dates[0], "raw_close": 10.0}])
    bdf.to_parquet(bdir / "daily_bars_tr_verified.parquet", index=False)
    bdf.to_parquet(bdir / "daily_bars_raw.parquet", index=False)
    pd.DataFrame([{"stock_code": "00517", "board": "Main Board"}]).to_parquet(bdir / "securities.parquet", index=False)
    pd.DataFrame(columns=["stock_code", "ex_date"]).to_parquet(bdir / "corporate_actions.parquet", index=False)
    tbls = {
        t: {"file": f"{t}.parquet", "sha256": hashlib.sha256((bdir / f"{t}.parquet").read_bytes()).hexdigest()}
        for t in ("securities", "trading_calendar", "daily_bars_raw", "daily_bars_tr_verified", "corporate_actions")
    }
    (bdir / "manifest.json").write_text(json.dumps({"policy_version": "policy_v2", "ordinary_only": True, "tables": tbls}), encoding="utf-8")

    pdir = tmp_path / "pmon"
    pdir.mkdir()
    pd.DataFrame([
        {
            "signal_date": str(dates[0]), "stock_code": "00517", "record_mode": "seeded_replay",
            "rules_triggered": "G_HYBRID_FRESH_IGNITION", "fresh_rules": "G_HYBRID_FRESH_IGNITION",
            "in_cooldown_10s": False, "exit_mode": "fixed_tb", "horizon": 30, "profit_take": 0.30, "stop_loss": -0.15,
            "tb_status": "pending_entry",
        },
        {
            "signal_date": str(dates[0]), "stock_code": "00939", "record_mode": "live_recorded",
            "rules_triggered": "ML_ENSEMBLE_TOP5", "fresh_rules": "ML_ENSEMBLE_TOP5",
            "in_cooldown_10s": False, "exit_mode": "fixed_tb", "horizon": 30, "profit_take": 0.30, "stop_loss": -0.15,
            "tb_status": "pending_entry",
        },
        {
            # Dual-tagged legacy+TB row (mirrors real v3->v4 merge overlap) MUST stay strictly in ML_LEGACY_FIXED_TB_LIVE.
            "signal_date": str(dates[0]), "stock_code": "01071", "record_mode": "live_recorded",
            "rules_triggered": "ML_ENSEMBLE_TOP5|ML_TB_ENSEMBLE_TOP5", "fresh_rules": "ML_ENSEMBLE_TOP5|ML_TB_ENSEMBLE_TOP5",
            "in_cooldown_10s": False, "exit_mode": "fixed_tb", "horizon": 30, "profit_take": 0.30, "stop_loss": -0.15,
            "tb_status": "insufficient_future_window",
        },
    ]).to_csv(pdir / "paper_track_ledger.csv", index=False)

    latest = pd.DataFrame([{
        "signal_date": dates[0], "stock_code": "00517", "board": "Main Board", "ml_rank": 1,
        "ml_backend": "ensemble", "ml_alpha_score": 2.0, "raw_close": 10.0, "amount": 5e6,
        "vr20_mean": 2.0, "ret_5d": 0.05, "range_20_prev": 0.15, "persist_amt_5d": 3,
        "entry_route": "T+1开盘+移动止盈", "rank_lightgbm": 1,
    }])
    added = record_ml_signals_to_ledger(latest, bundle_dir=bdir, output_dir=pdir, top_k=1)
    assert added == 2  # separate live_recorded ML_CH_* + ML_TB_* rows!

    # Repeat pick 2 sessions later MUST trigger independent 10-session cooldown on BOTH ML_CH_* and ML_TB_*!
    latest_d2 = latest.copy()
    latest_d2["signal_date"] = dates[2]
    added_d2 = record_ml_signals_to_ledger(latest_d2, bundle_dir=bdir, output_dir=pdir, top_k=1)
    assert added_d2 == 2

    led = pd.read_csv(pdir / "paper_track_ledger.csv", dtype={"stock_code": str})
    assert len(led) == 7
    assert set(led["record_mode"]) == {"seeded_replay", "live_recorded"}
    assert set(led["exit_mode"]) == {"fixed_tb", "ratchet_chandelier"}
    d2_ml = led[(led["signal_date"].astype(str) == str(dates[2])) & (led["stock_code"] == "00517")]
    assert len(d2_ml) == 2
    assert bool(d2_ml["in_cooldown_10s"].all()) is True
    assert d2_ml["fresh_rules"].fillna("").astype(str).eq("").all()

    sd = _summarize_paper_ledger(led, ("G_HYBRID_FRESH_IGNITION",))
    slices = set(sd["slice"])
    assert "ML_CH_LIVE_FORWARD" in slices
    assert "ML_CH_LIVE_ALL" in slices
    assert "ML_TB_LIVE_FORWARD" in slices
    assert "ML_LEGACY_FIXED_TB_LIVE" in slices
    assert "ML_CH_ENSEMBLE_TOP5_FRESH" in slices
    assert "ML_TB_ENSEMBLE_TOP5_FRESH" in slices
    assert int(sd.loc[sd["slice"] == "ML_CH_LIVE_FORWARD", "total_rows"].iloc[0]) == 1
    assert int(sd.loc[sd["slice"] == "ML_CH_LIVE_ALL", "total_rows"].iloc[0]) == 2
    # Dual-tagged 01071 row MUST NOT be counted in ML_TB_LIVE_FORWARD / ML_TB_LIVE_ALL!
    assert int(sd.loc[sd["slice"] == "ML_TB_LIVE_FORWARD", "total_rows"].iloc[0]) == 1
    assert int(sd.loc[sd["slice"] == "ML_TB_LIVE_ALL", "total_rows"].iloc[0]) == 2
    assert int(sd.loc[sd["slice"] == "ML_LEGACY_FIXED_TB_LIVE", "total_rows"].iloc[0]) == 2
    assert float(sd.loc[sd["slice"] == "ML_CH_LIVE_ALL", "repeat_10s_rate"].iloc[0]) == pytest.approx(0.5)
    assert int(sd.loc[sd["slice"] == "ML_CH_LIVE_ALL", "unique_stocks"].iloc[0]) == 1

    # Explicitly assert empty index intersection between TB and Legacy classification masks.
    em_s = led["exit_mode"].fillna("fixed_tb").astype(str)
    rt_s = led["rules_triggered"].fillna("").astype(str)
    is_tb_m = rt_s.apply(lambda s: any(p.startswith("ML_TB_") for p in s.split("|")))
    is_leg_m = rt_s.apply(lambda s: any(p in {"ML_ENSEMBLE_TOP5", "ML_LGBM_TOP5", "ML_SKLEARN_TOP5", "ML_LINEAR_TOP5"} for p in s.split("|")))
    idx_tb = led[(em_s != "ratchet_chandelier") & is_tb_m & (~is_leg_m) & (led["record_mode"] == "live_recorded")].index
    idx_leg = led[(em_s != "ratchet_chandelier") & is_leg_m & (led["record_mode"] == "live_recorded")].index
    assert idx_tb.intersection(idx_leg).empty


def test_paper_track_causal_backfill_cooldown_and_as_of_replay_guard(tmp_path):
    bdir, sessions = _make_monitor_bundle(tmp_path, n_sessions=100)
    ledger = tmp_path / "monitor" / "ledger_causal.csv"
    # Seed initial signal at sessions[70], evaluated forward to sessions[85].
    update_paper_track(bdir, ledger_path=ledger, as_of=sessions[70], rules=("G_HYBRID_FRESH_IGNITION",))
    update_paper_track(bdir, ledger_path=ledger, as_of=sessions[85], rules=("G_HYBRID_FRESH_IGNITION",))
    before = pd.read_csv(ledger, dtype={"stock_code": str})
    assert not before.empty
    assert (before["evaluation_as_of_date"].astype(str) == str(sessions[85])).all()

    # Run a historical replay as_of=sessions[72] with backfill_sessions=20:
    # 1) Existing row evaluated at sessions[85] MUST NOT regress to sessions[72]!
    # 2) Causal cooldown uses bisect_left so future fresh signal at sessions[70] cannot suppress earlier signals.
    orig_row = before[before["signal_date"].astype(str) == str(sessions[70])].iloc[0]
    orig_status = orig_row["tb_status"]
    update_paper_track(
        bdir,
        ledger_path=ledger,
        as_of=sessions[72],
        backfill_sessions=20,
        rules=("G_HYBRID_FRESH_IGNITION",),
    )
    after = pd.read_csv(ledger, dtype={"stock_code": str})
    check_row = after[
        (after["signal_date"].astype(str) == str(sessions[70]))
        & (after["stock_code"] == str(orig_row["stock_code"]))
    ].iloc[0]
    assert str(check_row["evaluation_as_of_date"]) == str(sessions[85])
    assert check_row["tb_status"] == orig_status

    # Verify causal cooldown directly with a planted earlier ledger row:
    # future fresh signal at sessions[70] must NOT mark a newly backfilled sessions[65] row as in_cooldown_10s.
    ledger2 = tmp_path / "monitor" / "ledger_cd.csv"
    df_seed = pd.DataFrame([
        {
            "signal_date": str(sessions[70]),
            "stock_code": "00001",
            "rules_triggered": "G_HYBRID_FRESH_IGNITION",
            "fresh_rules": "G_HYBRID_FRESH_IGNITION",
            "in_cooldown_10s": False,
            "record_mode": "live_recorded",
            "horizon": 20,
            "profit_take": 0.30,
            "stop_loss": -0.15,
            "tr_close_sig": 10.0,
        }
    ])
    df_seed.to_csv(ledger2, index=False)
    update_paper_track(
        bdir,
        ledger_path=ledger2,
        as_of=sessions[70],
        backfill_sessions=15,
        rules=("G_HYBRID_FRESH_IGNITION",),
    )
    cd_out = pd.read_csv(ledger2, dtype={"stock_code": str})
    earlier = cd_out[cd_out["signal_date"].astype(str) < str(sessions[70])]
    if not earlier.empty:
        # Earliest newly backfilled signal for any stock must never be suppressed by a FUTURE fresh signal.
        first_by_stock = earlier.sort_values("signal_date").groupby("stock_code").first()
        assert (~first_by_stock["in_cooldown_10s"].astype(bool)).all()


def test_bundle_freshness_halfday_and_failure_boundaries():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from hkrocket.calendar import check_bundle_freshness, get_hkex_calendar

    hk = ZoneInfo("Asia/Hong_Kong")
    cal = get_hkex_calendar()

    # Exact close times from exchange_calendars:XHKG:
    # Full day (Dec 23) closes 16:00 HKT (+10m CAS = 16:10 HKT); half-days (Dec 24, Dec 31) close 12:00 HKT (+10m CAS = 12:10 HKT).
    assert cal.session_close_hkt(date(2026, 12, 23)).hour == 16
    assert cal.session_close_hkt(date(2026, 12, 24)).hour == 12
    assert cal.session_close_hkt(date(2026, 12, 31)).hour == 12

    cases = [
        # (target_date, now_hk, expected_status, expected_latest_closed, expected_missing)
        (date(2026, 12, 22), datetime(2026, 12, 23, 16, 9, tzinfo=hk), "fresh", date(2026, 12, 22), []),
        (date(2026, 12, 22), datetime(2026, 12, 23, 16, 11, tzinfo=hk), "stale", date(2026, 12, 23), ["2026-12-23"]),
        (date(2026, 12, 23), datetime(2026, 12, 24, 12, 9, tzinfo=hk), "fresh", date(2026, 12, 23), []),
        (date(2026, 12, 23), datetime(2026, 12, 24, 12, 11, tzinfo=hk), "stale", date(2026, 12, 24), ["2026-12-24"]),
        (date(2026, 12, 23), datetime(2026, 12, 24, 13, 0, tzinfo=hk), "stale", date(2026, 12, 24), ["2026-12-24"]),
        (date(2026, 12, 23), datetime(2026, 12, 24, 16, 29, tzinfo=hk), "stale", date(2026, 12, 24), ["2026-12-24"]),
        (date(2026, 12, 23), datetime(2026, 12, 24, 16, 30, tzinfo=hk), "stale", date(2026, 12, 24), ["2026-12-24"]),
        (date(2026, 12, 23), datetime(2026, 12, 26, 5, 53, tzinfo=hk), "stale", date(2026, 12, 24), ["2026-12-24"]),
        (date(2026, 12, 30), datetime(2026, 12, 31, 12, 11, tzinfo=hk), "stale", date(2026, 12, 31), ["2026-12-31"]),
    ]
    for tgt, now_dt, exp_st, exp_lc, exp_miss in cases:
        res = check_bundle_freshness(tgt, now_hk=now_dt, calendar=cal)
        assert res["status"] == exp_st, f"{now_dt}: {res}"
        assert res["latest_closed_session"] == exp_lc, f"{now_dt}: {res}"
        assert res["missing_sessions"] == exp_miss, f"{now_dt}: {res}"
        if exp_st == "stale":
            assert res["message"] and res["missing_count"] == len(exp_miss)

    # Lag > 20 trading sessions MUST still warn stale with count, earliest, and latest dates.
    res_old = check_bundle_freshness(date(2026, 10, 30), now_hk=datetime(2026, 12, 26, 5, 53, tzinfo=hk), calendar=cal)
    assert res_old["status"] == "stale"
    assert res_old["missing_count"] > 20
    assert f"共 {res_old['missing_count']} 个" in res_old["message"]
    assert res_old["earliest_missing"] in res_old["message"]
    assert res_old["latest_missing"] in res_old["message"]

    # Future sessions, holidays/weekends, and out-of-horizon dates MUST fail closed as unverified (never fresh).
    unverified_cases = [
        (date(2026, 12, 25), datetime(2026, 12, 26, 5, 53, tzinfo=hk), "not an authoritative XHKG trading session"),
        (date(2026, 12, 28), datetime(2026, 12, 26, 5, 53, tzinfo=hk), "later than latest closed XHKG session"),
        (date(2030, 1, 1), datetime(2026, 12, 26, 5, 53, tzinfo=hk), "outside authoritative"),
        (date(2026, 12, 20), datetime(2026, 12, 26, 5, 53, tzinfo=hk), "not an authoritative XHKG trading session"),
        (date(1999, 1, 1), datetime(2026, 12, 26, 5, 53, tzinfo=hk), "outside authoritative"),
    ]
    for tgt, now_dt, exp_err_sub in unverified_cases:
        res_u = check_bundle_freshness(tgt, now_hk=now_dt, calendar=cal)
        assert res_u["status"] == "unverified", f"{tgt} @ {now_dt}: {res_u}"
        assert res_u["latest_closed_session"] is None
        assert "unverified" in res_u["message"]
        assert exp_err_sub in res_u["error"]

    # Failures MUST return unverified with explicit warning (never silent).
    res_none = check_bundle_freshness(None, now_hk=datetime(2026, 12, 26, 5, 53, tzinfo=hk), calendar=cal)
    assert res_none["status"] == "unverified" and "unverified" in res_none["message"]

    class _BrokenCal:
        def latest_closed_session(self, **_kw):
            raise RuntimeError("calendar unavailable")

    res_err = check_bundle_freshness(date(2026, 12, 23), now_hk=datetime(2026, 12, 26, 5, 53, tzinfo=hk), calendar=_BrokenCal())
    assert res_err["status"] == "unverified"
    assert "calendar unavailable" in res_err["message"]


def test_write_paper_summary_emits_stale_and_unverified_warnings(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from hkrocket.research.daily_monitor import _write_paper_summary_files

    hk = ZoneInfo("Asia/Hong_Kong")
    out_dir = tmp_path / "dm_warn"
    out_dir.mkdir()
    lpath = out_dir / "paper_track_ledger.csv"
    df = pd.DataFrame([{
        "signal_date": date(2026, 12, 23),
        "stock_code": "00517",
        "record_mode": "live_recorded",
        "rules_triggered": "G_HYBRID_FRESH_IGNITION",
        "fresh_rules": "G_HYBRID_FRESH_IGNITION",
        "in_cooldown_10s": False,
        "exit_mode": "fixed_tb",
        "evaluation_code_commit": "a682a81",
        "evaluation_as_of_date": "2026-12-23",
        "tb_status": "pending_entry",
        "entry_gap_pct": np.nan,
        "tb_exit_ret": np.nan,
        "latest_ret": np.nan,
    }])

    _, _, sum_md = _write_paper_summary_files(
        df, out_dir, lpath, date(2026, 12, 23), "v20261224_p2", "policy_v2", "testsha",
        0, ("G_HYBRID_FRESH_IGNITION",), 1,
        now_hk=datetime(2026, 12, 24, 13, 0, tzinfo=hk),
    )
    txt_stale = sum_md.read_text(encoding="utf-8")
    assert "数据时点滞后警告（stale）" in txt_stale
    assert "2026-12-24" in txt_stale
    assert "数据新鲜度：`stale`" in txt_stale
    assert "`a682a81`: 1" in txt_stale

    # Past out-of-horizon, holiday, future session, and future out-of-horizon dates MUST emit unverified.
    for bad_dt in (date(1999, 1, 1), date(2026, 12, 25), date(2026, 12, 28), date(2030, 1, 1)):
        _, _, sum_md_u = _write_paper_summary_files(
            df, out_dir, lpath, bad_dt, "v_bad", "policy_v2", "testsha",
            0, ("G_HYBRID_FRESH_IGNITION",), 1,
            now_hk=datetime(2026, 12, 26, 5, 53, tzinfo=hk),
        )
        txt_unv = sum_md_u.read_text(encoding="utf-8")
        assert "数据时点无法验证（unverified）" in txt_unv, bad_dt
        assert "数据新鲜度：`unverified`" in txt_unv, bad_dt


def test_open_gap_annotation_without_hard_skip():
    from hkrocket.research.daily_monitor import (
        _classify_entry_gap,
        _evaluate_ledger_row_chandelier,
        _evaluate_ledger_row_forward,
    )

    assert _classify_entry_gap(None) == ("", np.nan) or (_classify_entry_gap(None)[0] == "" and pd.isna(_classify_entry_gap(None)[1]))
    assert _classify_entry_gap(-0.06) == ("gap_down_lt_-5pct", False)
    assert _classify_entry_gap(-0.03) == ("gap_down_-5_to_-2pct", False)
    assert _classify_entry_gap(0.01) == ("flat_-2_to_+2pct", False)
    assert _classify_entry_gap(0.04) == ("mild_up_+2_to_+5pct", False)
    assert _classify_entry_gap(0.05) == ("mild_up_+2_to_+5pct", False)
    assert _classify_entry_gap(0.051) == ("high_up_+5_to_+8pct", True)
    assert _classify_entry_gap(0.09) == ("extreme_up_gt_+8pct", True)

    d_to_s = {date(2026, 12, 23): 1, date(2026, 12, 24): 2}
    bars = pd.DataFrame([
        {
            "trade_date": date(2026, 12, 23), "session_index": 1,
            "raw_open": 1.0, "raw_volume": 1000.0,
            "tr_open": 1.0, "tr_high": 1.01, "tr_low": 0.99, "tr_close": 1.0,
        },
        {
            "trade_date": date(2026, 12, 24), "session_index": 2,
            "raw_open": 1.09, "raw_volume": 1500.0,
            "tr_open": 1.09, "tr_high": 1.11, "tr_low": 1.08, "tr_close": 1.10,
        },
    ])
    row = {
        "signal_date": date(2026, 12, 23), "stock_code": "00001",
        "tr_close_sig": 1.0, "profit_take": 0.30, "stop_loss": -0.15, "horizon": 20,
        "entry_max_gap": 1,
    }
    res_tb = _evaluate_ledger_row_forward(row, bars, d_to_s, date(2026, 12, 24))
    res_ch = _evaluate_ledger_row_chandelier(row, bars, d_to_s, date(2026, 12, 24))
    for r in (res_tb, res_ch):
        # MUST still enter (diagnostic-only, NO hard skip at +5%!).
        assert r["entry_status"] == "entered"
        assert abs(r["entry_gap_pct"] - 0.09) < 1e-12
        assert r["entry_gap_bucket"] == "extreme_up_gt_+8pct"
        assert r["entry_gap_warn_5pct"] is True


def test_missing_data_five_state_audit_full_outer_join(tmp_path):
    from hkrocket.research.daily_monitor import (
        MISSING_DATA_DISCLAIMER,
        _evaluate_ledger_row_forward,
        _load_forward_bars,
    )

    bdir = tmp_path / "bundle_5state"
    bdir.mkdir()
    dates = [date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16), date(2026, 12, 17), date(2026, 12, 18), date(2026, 12, 21)]
    pd.DataFrame({
        "exchange": ["XHKG"] * len(dates),
        "trade_date": dates,
        "session_index": list(range(1, len(dates) + 1)),
    }).to_parquet(bdir / "trading_calendar.parquet", index=False)

    # Dec 14: signal (both valid)
    # Dec 15: entry (both valid)
    # Dec 16: raw_missing (tr present, raw absent)
    # Dec 17: tr_verified_missing (raw present, tr absent)
    # Dec 18: both_missing
    # Dec 21: both_present_invalid (raw volume=0)
    pd.DataFrame([
        {"stock_code": "00001", "trade_date": dates[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 1000.0, "currency": "HKD", "provider_used": "tencent_finance", "policy_version": "policy_v2"},
        {"stock_code": "00001", "trade_date": dates[1], "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2, "volume": 1200.0, "currency": "HKD", "provider_used": "tencent_finance", "policy_version": "policy_v2"},
        {"stock_code": "00001", "trade_date": dates[3], "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3, "volume": 900.0, "currency": "HKD", "provider_used": "tencent_finance", "policy_version": "policy_v2"},
        {"stock_code": "00001", "trade_date": dates[5], "open": 10.3, "high": 10.3, "low": 10.3, "close": 10.3, "volume": 0.0, "currency": "HKD", "provider_used": "tencent_finance", "policy_version": "policy_v2"},
    ]).to_parquet(bdir / "daily_bars_raw.parquet", index=False)

    pd.DataFrame([
        {"stock_code": "00001", "trade_date": dates[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "currency": "HKD", "provider_used": "tencent_finance", "policy_version": "policy_v2"},
        {"stock_code": "00001", "trade_date": dates[1], "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2, "currency": "HKD", "provider_used": "tencent_finance", "policy_version": "policy_v2"},
        {"stock_code": "00001", "trade_date": dates[2], "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "currency": "HKD", "provider_used": "tencent_finance", "policy_version": "policy_v2"},
        {"stock_code": "00001", "trade_date": dates[5], "open": 10.3, "high": 10.3, "low": 10.3, "close": 10.3, "currency": "HKD", "provider_used": "tencent_finance", "policy_version": "policy_v2"},
    ]).to_parquet(bdir / "daily_bars_tr_verified.parquet", index=False)

    by_code, d_to_s, s_to_d, eff_max = _load_forward_bars(bdir, ["00001"], dates[0], dates[-1])
    assert eff_max == dates[-1]
    assert len(by_code["00001"]) == 5  # single-sided rows preserved by FULL OUTER JOIN!

    sink: list[dict] = []
    row = {
        "signal_date": dates[0], "stock_code": "00001",
        "tr_close_sig": 10.0, "profit_take": 0.30, "stop_loss": -0.15, "horizon": 10,
        "entry_max_gap": 1,
    }
    res = _evaluate_ledger_row_forward(
        row, by_code["00001"], d_to_s, eff_max, sidx_to_date=s_to_d, missing_audit_sink=sink,
    )
    assert res["entry_status"] == "entered"
    assert res["raw_missing_sessions"] == 1
    assert res["tr_verified_missing_sessions"] == 1
    assert res["both_missing_sessions"] == 1
    assert res["both_present_invalid_sessions"] == 1
    assert res["missing_data_note"] == MISSING_DATA_DISCLAIMER
    assert "2026-12-16:raw_missing:in_position_pre_exit" in res["missing_session_dates"]
    assert "2026-12-17:tr_verified_missing:in_position_pre_exit" in res["missing_session_dates"]
    assert "2026-12-18:both_missing:in_position_pre_exit" in res["missing_session_dates"]
    assert "2026-12-21:both_present_invalid:in_position_pre_exit" in res["missing_session_dates"]
    states = {e["trade_date"]: e["missing_state"] for e in sink}
    assert states == {
        "2026-12-16": "raw_missing",
        "2026-12-17": "tr_verified_missing",
        "2026-12-18": "both_missing",
        "2026-12-21": "both_present_invalid",
    }
    assert all(e["note"] == MISSING_DATA_DISCLAIMER for e in sink)


def test_merge_paper_track_ledgers_fail_closed_and_union(tmp_path):
    from hkrocket.research.daily_monitor import merge_paper_track_ledgers

    def _base(code: str, exit_mode: str, rules: str, fresh: str, eval_dt: str, eval_sha: str, calc: str, brk10: object = True) -> dict:
        return {
            "signal_date": "2026-12-24",
            "stock_code": code,
            "exit_mode": exit_mode,
            "horizon": 20,
            "profit_take": 0.30,
            "stop_loss": -0.15,
            "record_mode": "live_recorded",
            "rules_triggered": rules,
            "fresh_rules": fresh,
            "in_cooldown_10s": (fresh == ""),
            "dataset_version": "v20261224_p2",
            "policy_version": "policy_v2",
            "code_commit": "a682a81",
            "data_as_of_date": "2026-12-24",
            "evaluation_dataset_version": "v20261226_p2",
            "evaluation_policy_version": "policy_v2",
            "evaluation_code_commit": eval_sha,
            "evaluation_as_of_date": eval_dt,
            "calculated_at": calc,
            "raw_close_sig": 1.50,
            "tr_close_sig": 1.50,
            "amount_sig": 2000000.0,
            "breakout_10": brk10,
            "tb_status": "open" if eval_dt > "2026-12-24" else "pending_entry",
        }

    pa = tmp_path / "a.csv"
    pb = tmp_path / "b.csv"
    out = tmp_path / "merged.csv"
    rep = tmp_path / "merge_report.json"

    # Overlapping key 00001 fixed_tb tests: 1.0 vs True bool parity, rule union, origin preserved, newer eval chosen.
    pd.DataFrame([
        _base("00001", "fixed_tb", "R_A", "R_A", "2026-12-24", "a682a81", "2026-12-26T10:00:00+00:00", brk10=1.0),
        _base("00001", "ratchet_chandelier", "ML_CH_ENSEMBLE_TOP5", "ML_CH_ENSEMBLE_TOP5", "2026-12-24", "a682a81", "2026-12-26T10:00:00+00:00", brk10=1.0),
    ]).to_csv(pa, index=False)
    pd.DataFrame([
        _base("00001", "fixed_tb", "R_B", "", "2026-12-26", "a7f546f", "2026-12-26T12:00:00+00:00", brk10=True),
        _base("00002", "fixed_tb", "R_C", "R_C", "2026-12-26", "a7f546f", "2026-12-26T12:00:00+00:00", brk10=False),
    ]).to_csv(pb, index=False)

    out.write_text("old_backup_sentinel\n", encoding="utf-8")
    res = merge_paper_track_ledgers(pa, pb, out, expected_a=2, expected_b=2, expected_overlap=1, expected_total=3, report_path=rep)
    assert res["passed"] is True and res["overlap_count"] == 1 and res["unique_total"] == 3
    assert res["backup_path"] and (tmp_path / res["backup_path"].split("/")[-1]).read_text(encoding="utf-8") == "old_backup_sentinel\n"

    mdf = pd.read_csv(out, dtype={"stock_code": str})
    assert len(mdf) == 3
    row_ov = mdf[(mdf["stock_code"] == "00001") & (mdf["exit_mode"] == "fixed_tb")].iloc[0]
    assert row_ov["rules_triggered"] == "R_A|R_B"
    assert row_ov["fresh_rules"] == "R_A"
    assert bool(row_ov["in_cooldown_10s"]) is False
    assert row_ov["code_commit"] == "a682a81"
    assert row_ov["evaluation_code_commit"] == "a7f546f"
    assert row_ov["tb_status"] == "open"

    # Fail-closed check: conflicting raw_close_sig MUST abort without altering existing output.
    bad_b = tmp_path / "bad_b.csv"
    bad_row = _base("00001", "fixed_tb", "R_B", "", "2026-12-26", "a7f546f", "2026-12-26T12:00:00+00:00", brk10=True)
    bad_row["raw_close_sig"] = 9.99
    pd.DataFrame([bad_row]).to_csv(bad_b, index=False)
    before_bytes = out.read_bytes()
    rep_bad = tmp_path / "bad_report.json"
    with pytest.raises(ValueError, match="fail-closed"):
        merge_paper_track_ledgers(pa, bad_b, out, report_path=rep_bad)
    assert out.read_bytes() == before_bytes
    assert rep_bad.exists() and '"passed": false' in rep_bad.read_text(encoding="utf-8")

    # Fail-closed check: unrecognized bool token ("maybe" vs "false") MUST abort.
    bad_bool = tmp_path / "bad_bool.csv"
    bb_row = _base("00001", "fixed_tb", "R_B", "", "2026-12-26", "a7f546f", "2026-12-26T12:00:00+00:00", brk10="maybe")
    pd.DataFrame([bb_row]).to_csv(bad_bool, index=False)
    with pytest.raises(ValueError, match="fail-closed"):
        merge_paper_track_ledgers(pa, bad_bool, out, dry_run=True)

    # Fail-closed check: wrong expected_overlap MUST abort.
    with pytest.raises(ValueError, match="overlap_count"):
        merge_paper_track_ledgers(pa, pb, out, expected_overlap=9, dry_run=True)

    # Fail-closed check: blank exit_mode MUST abort unless allow_default_exit_mode=True, and emit default JSON report.
    out_def = tmp_path / "merged_def.csv"
    bad_em = tmp_path / "bad_em.csv"
    em_row = _base("00003", "", "R_X", "R_X", "2026-12-26", "a7f546f", "2026-12-26T12:00:00+00:00")
    pd.DataFrame([em_row]).to_csv(bad_em, index=False)
    with pytest.raises(ValueError, match="invalid business keys"):
        merge_paper_track_ledgers(pa, bad_em, out_def, dry_run=True)
    def_rep = tmp_path / "merged_def.merge_report.json"
    assert def_rep.exists() and '"passed": false' in def_rep.read_text(encoding="utf-8")
    ok_em = merge_paper_track_ledgers(pa, bad_em, out_def, dry_run=True, allow_default_exit_mode=True)
    assert ok_em["passed"] is True and ok_em["unique_total"] == 3

    # Fail-closed check: non-integer horizon and missing profit_take MUST abort (no -1/-999 sentinels).
    bad_h = tmp_path / "bad_h.csv"
    h_row = _base("00004", "fixed_tb", "R_Y", "R_Y", "2026-12-26", "a7f546f", "2026-12-26T12:00:00+00:00")
    h_row["horizon"] = 12.5
    pd.DataFrame([h_row]).to_csv(bad_h, index=False)
    with pytest.raises(ValueError, match="invalid business keys"):
        merge_paper_track_ledgers(pa, bad_h, tmp_path / "merged_h.csv", dry_run=True)

    bad_pt = tmp_path / "bad_pt.csv"
    pt_row = _base("00005", "fixed_tb", "R_Z", "R_Z", "2026-12-26", "a7f546f", "2026-12-26T12:00:00+00:00")
    pt_row["profit_take"] = None
    pd.DataFrame([pt_row]).to_csv(bad_pt, index=False)
    with pytest.raises(ValueError, match="invalid business keys"):
        merge_paper_track_ledgers(pa, bad_pt, tmp_path / "merged_pt.csv", dry_run=True)

    # Unreadable CSV must also emit structured JSON report rather than uncaught crash.
    corrupt_b = tmp_path / "corrupt.csv"
    corrupt_b.write_text("", encoding="utf-8")
    out_cor = tmp_path / "merged_cor.csv"
    with pytest.raises(ValueError, match="failed to read ledger_b"):
        merge_paper_track_ledgers(pa, corrupt_b, out_cor, dry_run=True)
    assert (tmp_path / "merged_cor.merge_report.json").exists()

    # Exact Decimal business key: 0.30001 and 0.30004 MUST remain distinct (no silent round(..., 4) collapse).
    from hkrocket.research.daily_monitor import _ledger_business_key

    k1 = _ledger_business_key(_base("00001", "fixed_tb", "R_A", "R_A", "2026-12-24", "a", "2026-12-26T10:00:00+00:00") | {"profit_take": "0.30001"})
    k2 = _ledger_business_key(_base("00001", "fixed_tb", "R_A", "R_A", "2026-12-24", "a", "2026-12-26T10:00:00+00:00") | {"profit_take": "0.30004"})
    k3 = _ledger_business_key(_base("00001", "fixed_tb", "R_A", "R_A", "2026-12-24", "a", "2026-12-26T10:00:00+00:00") | {"profit_take": "0.30"})
    k4 = _ledger_business_key(_base("00001", "fixed_tb", "R_A", "R_A", "2026-12-24", "a", "2026-12-26T10:00:00+00:00") | {"profit_take": "0.3"})
    k5 = _ledger_business_key(_base("00001", "fixed_tb", "R_A", "R_A", "2026-12-24", "a", "2026-12-26T10:00:00+00:00") | {"profit_take": 1.3 - 1.0})
    assert k1 != k2 and k3 == k4 == k5

    # Invalid stock_code, unsupported exit_mode, and out-of-range stop_loss MUST fail closed.
    for bad_patch in (
        {"stock_code": "ABC"},
        {"exit_mode": "unknown_mode"},
        {"profit_take": -0.1},
        {"stop_loss": 0.1},
        {"stop_loss": -1.5},
    ):
        with pytest.raises(ValueError):
            _ledger_business_key(_base("00001", "fixed_tb", "R_A", "R_A", "2026-12-24", "a", "2026-12-26T10:00:00+00:00") | bad_patch)

    # Equal evaluation rank tie MUST deterministically keep ledger_a's evaluation_code_commit (and fail closed on code_commit mismatch).
    ta = tmp_path / "tie_a.csv"
    tb = tmp_path / "tie_b.csv"
    tout = tmp_path / "tie_out.csv"
    row_ta = _base("00001", "fixed_tb", "R_A", "R_A", "2026-12-26", "eval_a", "2026-12-26T12:00:00+00:00")
    row_tb = _base("00001", "fixed_tb", "R_B", "", "2026-12-26", "eval_b", "2026-12-26T12:00:00+00:00")
    pd.DataFrame([row_ta]).to_csv(ta, index=False)
    pd.DataFrame([row_tb]).to_csv(tb, index=False)
    merge_paper_track_ledgers(ta, tb, tout)
    tdf = pd.read_csv(tout, dtype={"stock_code": str})
    assert tdf.iloc[0]["evaluation_code_commit"] == "eval_a"
    row_tb["code_commit"] = "commit_b"
    pd.DataFrame([row_tb]).to_csv(tb, index=False)
    with pytest.raises(ValueError, match="immutable signal field conflicts"):
        merge_paper_track_ledgers(ta, tb, tout, dry_run=True)


def test_missing_audit_statuses_and_loader_duplicate_pk_guard(tmp_path, caplog):
    import logging

    from hkrocket.research.daily_monitor import _build_missing_data_audit, _load_forward_bars

    dates = [date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)]
    d2s = {d: i + 1 for i, d in enumerate(dates)}
    s2d = {i + 1: d for i, d in enumerate(dates)}
    row = {"signal_date": dates[0], "stock_code": "00001", "horizon": 2}
    bars_ok = pd.DataFrame([
        {
            "session_index": 2, "trade_date": dates[1], "raw_present": True, "tr_present": True,
            "raw_open": 10.0, "raw_high": 10.5, "raw_low": 9.8, "raw_close": 10.2, "raw_volume": 1000.0,
            "tr_open": 10.0, "tr_high": 10.5, "tr_low": 9.8, "tr_close": 10.2,
        },
        {
            "session_index": 3, "trade_date": dates[2], "raw_present": True, "tr_present": True,
            "raw_open": 10.2, "raw_high": 10.6, "raw_low": 10.0, "raw_close": 10.4, "raw_volume": 1000.0,
            "tr_open": 10.2, "tr_high": 10.6, "tr_low": 10.0, "tr_close": 10.4,
        },
    ])

    f_none, ev_none = _build_missing_data_audit(
        row, bars_ok, d2s, sig_sidx=1, entry_sidx=None, exit_sidx=None, target_end_sidx=3, max_data_sidx=1, exit_mode="fixed_tb", sidx_to_date=s2d
    )
    assert f_none["missing_data_state_summary"] == "not_observed" and ev_none == []

    f_part, ev_part = _build_missing_data_audit(
        row, bars_ok.iloc[:1], d2s, sig_sidx=1, entry_sidx=2, exit_sidx=None, target_end_sidx=3, max_data_sidx=2, exit_mode="fixed_tb", sidx_to_date=s2d
    )
    assert f_part["missing_data_state_summary"] == "partial_observation" and ev_part == []

    f_clean, ev_clean = _build_missing_data_audit(
        row, bars_ok, d2s, sig_sidx=1, entry_sidx=2, exit_sidx=None, target_end_sidx=3, max_data_sidx=3, exit_mode="fixed_tb", sidx_to_date=s2d
    )
    assert f_clean["missing_data_state_summary"] == "clean_observed" and ev_clean == []

    f_gap, ev_gap = _build_missing_data_audit(
        row, bars_ok.iloc[:1], d2s, sig_sidx=1, entry_sidx=2, exit_sidx=None, target_end_sidx=3, max_data_sidx=3, exit_mode="fixed_tb", sidx_to_date=s2d
    )
    assert f_gap["missing_data_state_summary"] == "data_gap_detected(both_missing:1)" and len(ev_gap) == 1

    # Loader MUST fail closed on duplicate (stock_code, trade_date) and warn on non-HKD rows.
    bdir = tmp_path / "bundle_dup"
    bdir.mkdir()
    pd.DataFrame({"exchange": ["XHKG"] * 2, "trade_date": dates[:2], "session_index": [1, 2]}).to_parquet(
        bdir / "trading_calendar.parquet", index=False
    )
    base_raw = [
        {"stock_code": "00001", "trade_date": dates[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 100.0, "currency": "HKD", "provider_used": "p", "policy_version": "v"},
        {"stock_code": "00001", "trade_date": dates[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 200.0, "currency": "CNY", "provider_used": "p", "policy_version": "v"},
    ]
    base_tr = [
        {"stock_code": "00001", "trade_date": dates[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "currency": "HKD", "provider_used": "p", "policy_version": "v"},
    ]
    pd.DataFrame(base_raw).to_parquet(bdir / "daily_bars_raw.parquet", index=False)
    pd.DataFrame(base_tr).to_parquet(bdir / "daily_bars_tr_verified.parquet", index=False)
    with caplog.at_level(logging.WARNING):
        _load_forward_bars(bdir, ["00001"], dates[0], dates[1])
    assert any("non-HKD" in rec.message for rec in caplog.records)

    dup_raw = base_raw + [
        {"stock_code": "00001", "trade_date": dates[0], "open": 10.1, "high": 10.3, "low": 9.9, "close": 10.1, "volume": 300.0, "currency": "HKD", "provider_used": "p", "policy_version": "v"},
    ]
    pd.DataFrame(dup_raw).to_parquet(bdir / "daily_bars_raw.parquet", index=False)
    with pytest.raises(ValueError, match="Duplicate \\(stock_code, trade_date\\) keys in daily_bars_raw.parquet"):
        _load_forward_bars(bdir, ["00001"], dates[0], dates[1])




