from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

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
data_dir: "{tmp_path / 'data'}"
reports_dir: "{tmp_path / 'reports'}"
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
