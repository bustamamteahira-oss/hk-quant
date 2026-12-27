from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from hkrocket.research.rule_g_study import (
    _benjamini_hochberg,
    _classify_gap_array,
    run_rule_g_study,
)


def _make_synthetic_panel(n_stocks: int = 12, n_days: int = 120) -> tuple[pd.DataFrame, dict[int, date]]:
    rng = np.random.default_rng(7)
    start = date(2024, 1, 2)
    ds = [start + timedelta(days=i) for i in range(n_days)]
    s2d = {i: ds[i] for i in range(n_days)}
    rows = []
    tiers = [1_800_000.0, 5_500_000.0, 18_000_000.0]
    for s_i in range(n_stocks):
        px = 1.0 + 0.5 * (s_i % 4)
        base_amt = tiers[s_i % 3]
        for t in range(n_days):
            r = float(rng.normal(0.002, 0.028))
            o = px * (1.0 + float(rng.normal(0.005, 0.03)))
            c = max(0.2, o * (1.0 + r))
            h = max(o, c) * (1.0 + abs(float(rng.normal(0.015, 0.02))))
            lo = max(0.05, min(o, c) * (1.0 - abs(float(rng.normal(0.01, 0.015)))))
            amt = base_amt * float(rng.uniform(0.6, 1.8))
            vol = amt / max(c, 0.05)
            rows.append({
                "stock_code": f"{s_i + 1:05d}",
                "board": "GEM" if s_i % 5 == 0 else "Main Board",
                "session_index": t,
                "trade_date": ds[t],
                "tr_open": o,
                "tr_high": h,
                "tr_low": lo,
                "tr_close": c,
                "raw_close": c,
                "volume": vol,
                "amount": amt,
                "amount_median_20": base_amt,
                "active_days_20": 20,
                "vr5_mean": float(rng.uniform(0.6, 3.5)),
                "vr10_med": float(rng.uniform(0.6, 3.0)),
                "vr20_mean": float(rng.uniform(0.8, 3.8)),
                "ar20_med": float(rng.uniform(0.7, 3.5)),
                "persist_amt_5d": int(rng.integers(1, 6)),
                "persist_up_amt_5d": int(rng.integers(1, 6)),
                "rv_20_prev": float(rng.uniform(0.015, 0.075)),
                "range_20_prev": float(rng.uniform(0.08, 0.45)),
                "ret_1d": r,
                "ret_5d": float(rng.normal(0.03, 0.12)),
                "ret_20d": float(rng.normal(0.05, 0.18)),
                "close_pos": float(rng.uniform(0.3, 1.0)),
                "brk_20_margin": float(rng.normal(0.0, 0.05)),
                "breakout_20": bool(rng.random() > 0.55),
                "breakout_40": bool(rng.random() > 0.65),
                "above_ma20": bool(rng.random() > 0.40),
                "cmf_10": float(rng.uniform(-0.2, 0.35)),
                "up_amt_ratio_10d": float(rng.uniform(0.35, 0.80)),
                "dist_to_120d_high": float(rng.uniform(-0.30, 0.0)),
                "is_post_resume": False,
                "ca_prev_5s": False,
                "board_lot_notional": 2000.0,
            })
            px = c
    return pd.DataFrame(rows), s2d


def test_gap_bucket_and_bh_helpers():
    arr = np.array([-0.08, -0.05, -0.02, 0.0, 0.02, 0.05, 0.0501, 0.08, 0.11, np.nan])
    b = list(_classify_gap_array(arr))
    assert b == [
        "gap_down_lt_-5pct",
        "gap_down_-5_to_-2pct",
        "flat_-2_to_+2pct",
        "flat_-2_to_+2pct",
        "flat_-2_to_+2pct",
        "mild_up_+2_to_+5pct",
        "high_up_+5_to_+8pct",
        "high_up_+5_to_+8pct",
        "extreme_up_gt_+8pct",
        "",
    ]
    q = _benjamini_hochberg([0.01, 0.04, np.nan, 0.03])
    assert np.isfinite(q[0]) and np.isfinite(q[1]) and np.isnan(q[2]) and np.isfinite(q[3])
    assert 0.0 <= q[0] <= q[3] <= q[1] <= 1.0


def test_run_rule_g_study_outputs_and_purged_split(tmp_path):
    panel, s2d = _make_synthetic_panel(n_stocks=12, n_days=110)
    out_dir = tmp_path / "rgs_out"
    res = run_rule_g_study(
        tmp_path / "synthetic_bundle",
        output_dir=out_dir,
        horizon=10,
        discovery_frac=0.70,
        block_len=5,
        n_boot=100,
        n_random_seeds=20,
        seed=123,
        _panel_override=panel,
        _sidx_to_date_override=s2d,
    )
    for fname in (
        "rule_g_study_report.md",
        "rule_g_study_summary.json",
        "rule_g_gap_buckets.csv",
        "rule_g_condition_ablation.csv",
        "rule_g_interactions.csv",
        "rule_g_liquidity_tiers.csv",
        "rule_g_high_liq_candidates.csv",
    ):
        assert (out_dir / fname).exists(), fname

    summary = json.loads((out_dir / "rule_g_study_summary.json").read_text(encoding="utf-8"))
    assert summary["cost_mode"] == "gross_no_cost"
    assert summary["entry_mode"] == "strict_t_plus_1_open"
    assert summary["tested_hypotheses_n"] > 0
    assert 0.0 < summary["bonferroni_alpha_005"] < 0.05

    liq_df = pd.read_csv(out_dir / "rule_g_liquidity_tiers.csv")
    assert set(liq_df[liq_df["band_type"] == "disjoint"]["liquidity_tier"]) == {"amt_1m_3m", "amt_3m_10m", "amt_>=10m"}

    ab_df = pd.read_csv(out_dir / "rule_g_condition_ablation.csv")
    assert "RULE_G_FULL" in set(ab_df["condition"])
    assert "minus_vr20_ge_2" in set(ab_df["condition"])
    assert "bh_q_value_loo_tb" in ab_df.columns
    assert "bh_q_value_single_tb" in ab_df.columns
    assert "bh_q_value_tb" not in ab_df.columns
    valid_lo = ab_df["lower_hit_rate"].dropna()
    assert ((valid_lo >= 0.0) & (valid_lo <= 1.0)).all()
    # Positive-mean synthetic timeout-heavy series MUST NOT miscount every timeout as a lower stop hit.
    assert valid_lo.mean() < 0.80

    hl_df = pd.read_csv(out_dir / "rule_g_high_liq_candidates.csv")
    assert "H1_VOL_SQUEEZE_BRK20" in set(hl_df["archetype"])
    assert "H3_PULLBACK_UPTREND" in set(hl_df["archetype"])
    assert "selected_on_discovery" in hl_df.columns
    assert "bh_q_value_disc_mid_high_tb" in hl_df.columns

    md = (out_dir / "rule_g_study_report.md").read_text(encoding="utf-8")
    assert "未修改任何实盘/冻结规则" in md
    assert "Stage A：Rule G" in md
    assert res["report_md"].endswith("rule_g_study_report.md")


def test_run_rule_g_study_real_bundle_no_override(tmp_path):
    import pytest

    from hkrocket.calendar import HKEXCalendar
    from hkrocket.config import load_settings
    from hkrocket.data_product import export_data_product
    from hkrocket.research.surge_study import validate_bundle_dir
    from hkrocket.storage.duckdb_store import DuckDBStore

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f'data:\n  directory: "{tmp_path / "data"}"\n  reports_directory: "{tmp_path / "reports"}"\nprovider:\n  name: canonical\n  adjustment: raw\n',
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2026, 6, 30))[:110]
    rows = []
    for code, amt_base in (("00001", 2_000_000.0), ("00002", 6_000_000.0), ("00003", 15_000_000.0)):
        for i, d in enumerate(sessions):
            px = 2.0 + 0.005 * i
            vol = amt_base / px * (3.0 if i in (70, 71, 72) else 1.0)
            amt = amt_base * (3.0 if i in (70, 71, 72) else 1.0)
            c = px * (1.03 if i == 70 else 1.002)
            rows.append({
                "stock_code": code, "trade_date": d,
                "open": px, "high": max(px, c) * 1.01, "low": min(px, c) * 0.99, "close": c,
                "volume": vol, "amount": amt, "turnover_rate": 0.2,
            })
    df_all = pd.DataFrame(rows)
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001", "00002", "00003"],
                "name": ["S1", "S2", "S3"],
                "board": ["Main Board", "Main Board", "Main Board"],
                "currency": ["HKD", "HKD", "HKD"],
                "board_lot": pd.Series([1000, 1000, 1000], dtype="Int64"),
                "instrument_type": ["ordinary", "ordinary", "ordinary"],
            }),
            sessions[-1], "hkex_securities_list", "current_survivors_backfill",
        )
        store.save_trading_calendar(cal.build_calendar_frame(sessions[0], sessions[-1]))
        store.save_bars(df_all, "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")
        tr_df = df_all.copy()
        tr_df["currency"] = "HKD"
        tr_df["provider_used"] = "tr_verified_qfq"
        store.replace_adjusted_daily_bars_scope(tr_df, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2")
    bdir = export_data_product(settings, output_dir=tmp_path / "dist", version="v_rgs", policy_version="policy_v2")["bundle_dir"]

    out_dir = tmp_path / "rgs_bundle_out"
    res = run_rule_g_study(
        bdir, output_dir=out_dir, horizon=10, discovery_frac=0.75,
        block_len=5, n_boot=50, n_random_seeds=10, seed=7,
    )
    assert res["summary"]["dataset_version"] == "v_rgs"
    assert res["summary"]["panel_rows"] == 330
    assert res["summary"]["schema_version"] == "2.2.0"
    assert res["summary"]["sha256_verified"] is True
    assert res["summary"]["reconciliation_ok"] is True
    assert res["summary"]["label_status_reconciliation_ok"] is True
    assert (out_dir / "rule_g_study_report.md").exists()
    assert (out_dir / "rule_g_label_status_audit.csv").exists()
    assert (out_dir / "rule_g_bad_bar_diagnostics.csv").exists()
    assert (out_dir / "rule_g_bad_bar_rows.csv").exists()
    assert (out_dir / "rule_g_adv20_matrix.csv").exists()
    assert (out_dir / "rule_g_cost_sensitivity.csv").exists()
    assert (out_dir / "rule_g_high_liq_candidates.csv").exists()
    assert (out_dir / "rule_g_regime_sensitivity.csv").exists()

    # SHA256 tampering and ordinary_only=False MUST fail closed.
    from pathlib import Path

    bad_manifest = Path(bdir) / "manifest.json"
    orig_m = json.loads(bad_manifest.read_text(encoding="utf-8"))
    m_non_ord = dict(orig_m, ordinary_only=False)
    bad_manifest.write_text(json.dumps(m_non_ord), encoding="utf-8")
    with pytest.raises(ValueError, match="ordinary_only"):
        validate_bundle_dir(bdir, require_ordinary_only=True)
    m_bad_sha = json.loads(json.dumps(orig_m))
    m_bad_sha["tables"]["securities"]["sha256"] = "0" * 64
    bad_manifest.write_text(json.dumps(m_bad_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        validate_bundle_dir(bdir, verify_sha256=True)


def test_rule_g_study_v21_invariants_provenance_and_bootstrap(tmp_path):
    import hashlib
    import stat

    from hkrocket.cli import build_parser
    from hkrocket.research.rule_g_study import _constrained_random_mean_dist, _daily_paired_mbb_diff

    # CLI default n_boot must resolve primary Bonferroni thresholds (>= 10000).
    args = build_parser().parse_args(["rule-g-study", "--bundle", "dummy_bundle"])
    assert args.n_boot == 10000

    # Shared-batch circular bootstrap alignment: null effect gives p=1.0 and CI=[0,0]; shifted signal aligns CI95 with p<0.05.
    ds = np.array([date(2024, 1, 2) + timedelta(days=i) for i in range(60)])
    zeros = np.zeros(60, dtype="float64")
    r_null = _daily_paired_mbb_diff(
        ds, zeros, ds, zeros, calendar_dates=list(ds), block_len=5, n_boot=1000, rng=np.random.default_rng(1)
    )
    assert r_null["ci95_lo"] == 0.0 and r_null["ci95_hi"] == 0.0
    assert r_null["p_two_sided"] == 1.0
    assert r_null["n_boot_valid"] == 1000
    assert abs(r_null["p_min_equal_tailed_actual"] - (2.0 / 1001.0)) < 1e-12

    rng_s = np.random.default_rng(42)
    base_r = rng_s.normal(0.0, 0.01, size=60)
    strong_r = base_r + 0.03
    r_sig = _daily_paired_mbb_diff(
        ds, strong_r, ds, base_r, calendar_dates=list(ds), block_len=5, n_boot=2000, rng=np.random.default_rng(2)
    )
    zero_outside_ci = (0.0 < r_sig["ci95_lo"]) or (0.0 > r_sig["ci95_hi"])
    assert zero_outside_ci == (r_sig["p_two_sided"] < 0.05)
    assert zero_outside_ci is True

    # Cooldown-constrained random baseline returns finite stats and avoids re-picking cooled stock.
    c_dates = np.array([ds[0], ds[1], ds[0], ds[1]])
    c_sidx = np.array([0, 1, 0, 1], dtype="int64")
    c_cid = np.array([0, 0, 1, 1], dtype="int64")
    c_rets = np.array([0.10, 0.10, 0.02, 0.02], dtype="float64")
    cr = _constrained_random_mean_dist(
        np.array([True, True, False, False]),
        np.array([True, True, True, True]),
        c_dates, c_sidx, c_cid, c_rets,
        cooldown_sessions=10, horizon=10, n_seeds=50, seed=5,
    )
    assert np.isfinite(cr["mean"]) and abs(cr["mean"] - 0.06) < 1e-12
    assert cr["overlap_share"] == 0.0
    assert cr["target_valid_n"] == 2
    assert cr["fill_rate"] == 1.0
    assert cr["obs_overlap_share"] == 0.5

    # Inject a pre-Holdout bad bar inside a stock window to verify calendar purge does NOT drop it asymmetrically!
    panel, s2d = _make_synthetic_panel(n_stocks=16, n_days=130)
    panel.loc[(panel["stock_code"] == "00001") & (panel["session_index"] == 30), "volume"] = 0.0
    out_dir = tmp_path / "rgs_v22"
    n_boot = 200
    res = run_rule_g_study(
        tmp_path / "synthetic_bundle",
        output_dir=out_dir,
        horizon=10,
        discovery_frac=0.70,
        block_len=5,
        n_boot=n_boot,
        n_random_seeds=20,
        seed=99,
        _panel_override=panel,
        _sidx_to_date_override=s2d,
    )
    summary = json.loads((out_dir / "rule_g_study_summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == "2.2.0"
    assert summary["reconciliation_ok"] is True
    assert summary["label_status_reconciliation_ok"] is True
    assert summary["seed"] == 99
    assert abs(summary["p_min_centered"] - (1.0 / (n_boot + 1.0))) < 1e-12
    assert abs(summary["p_min_equal_tailed"] - (2.0 / (n_boot + 1.0))) < 1e-12
    assert summary["p_min_resolution"] == summary["p_min_equal_tailed"]
    assert summary["min_n_boot_valid"] > 0
    assert summary["min_n_boot_valid_tb_disc"] > 0
    assert summary["min_n_boot_valid_tb_ho"] > 0
    assert summary["min_n_boot_valid_ch_disc"] > 0
    assert abs(summary["p_min_equal_tailed_worst_case"] - (2.0 / (summary["min_n_boot_valid"] + 1.0))) < 1e-12
    assert "bootstrap_resolves_primary_bonf_actual" in summary
    assert "bad_bar_unique_rows_n" in summary
    assert summary["total_pvalue_cells_emitted"] > 0
    for fam in ("F1_disc_ablation_loo_tb", "F1b_disc_ablation_single_tb", "F2_disc_mid_high_liq_tb", "F3_disc_gap_tb", "F4_holdout_confirm_tb", "F_secondary_chandelier"):
        assert fam in summary["hypothesis_families"]

    # Every CSV must carry run_id provenance, 0o644 permissions, and exact SHA256 digests on disk.
    run_id = summary["run_id"]
    for fname, expected_sha in summary["output_sha256"].items():
        fp = out_dir / fname
        assert fp.exists(), fname
        assert (stat.S_IMODE(fp.stat().st_mode) & 0o444) == 0o444
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"sha mismatch for {fname}"
        if fname.endswith(".csv"):
            df_c = pd.read_csv(fp)
            assert "run_id" in df_c.columns
            if not df_c.empty:
                assert set(df_c["run_id"].astype(str)) == {run_id}

    # Reference flat gap bucket MUST emit NaN p-values (no hardcoded p=1.0 placeholders).
    gap_df = pd.read_csv(out_dir / "rule_g_gap_buckets.csv")
    assert "n_boot_valid_tb" in gap_df.columns
    assert "n_boot_valid_ch" in gap_df.columns
    assert "n_mfe_full" in gap_df.columns
    flat_g = gap_df[gap_df["entry_gap_bucket"] == "flat_-2_to_+2pct"]
    assert flat_g["diff_vs_flat_tb_p"].isna().all()
    assert flat_g["diff_vs_flat_ch_p"].isna().all()

    # Label status audit must conserve n_signals with zero unclassified rows.
    lsa = pd.read_csv(out_dir / "rule_g_label_status_audit.csv")
    assert (lsa["n_tb_unclassified"] == 0).all()
    assert (lsa["n_ch_unclassified"] == 0).all()

    # H8 comparator MUST be excluded from primary F2, selection, and F4.
    hl_df = pd.read_csv(out_dir / "rule_g_high_liq_candidates.csv")
    for col in ("n_mfe_full", "n_boot_valid_tb", "n_boot_valid_ch", "constrained_rand_target_valid_n", "constrained_rand_fill_rate", "arch_overlap_share"):
        assert col in hl_df.columns
    h8 = hl_df[hl_df["archetype"] == "H8_RULE_G_REF"]
    assert h8["is_comparator"].all()
    assert (~h8["in_primary_f2"]).all()
    assert (~h8["selected_on_discovery"]).all()
    assert (~hl_df.loc[hl_df["liquidity_tier"] == "amt_1m_3m", "selected_on_discovery"]).all()
    assert summary["discovery_selected_archetype_tiers"] == int(
        hl_df[(hl_df["split"] == "discovery") & hl_df["selected_on_discovery"]].shape[0]
    )

    cost_df = pd.read_csv(out_dir / "rule_g_cost_sensitivity.csv")
    assert "cost_basis" in cost_df.columns
    assert set(cost_df["cost_basis"]) == {"strategy_only_vs_zero_cost_pool_conservative"}

    md_txt = (out_dir / "rule_g_study_report.md").read_text(encoding="utf-8")
    assert "历史 Holdout 复核（非盲测）" in md_txt
    assert "Holdout 独立确认" not in md_txt
    assert "### 1b. 开盘跳空分档" in md_txt
    assert "### 2b. 单条件反事实归因" in md_txt
    assert "重叠率(G/随机)" in md_txt
    assert "重叠率(模板/随机)" in md_txt
    assert "rule_g_bad_bar_rows.csv" in md_txt

    # Reconciliation: disjoint liquidity tiers sum EXACTLY to RULE_G_FULL and direct dedup count on each split.
    liq_df = pd.read_csv(out_dir / "rule_g_liquidity_tiers.csv")
    for col in ("n_mfe_full", "n_boot_valid_tb", "constrained_rand_target_valid_n", "constrained_rand_fill_rate", "rule_g_overlap_share"):
        assert col in liq_df.columns
    ab_df = pd.read_csv(out_dir / "rule_g_condition_ablation.csv")
    assert "n_mfe_full" in ab_df.columns and "n_boot_valid_tb" in ab_df.columns and "n_boot_valid_ch" in ab_df.columns
    for sp in ("discovery", "holdout"):
        disj_sum = int(liq_df[(liq_df["split"] == sp) & (liq_df["band_type"] == "disjoint")]["rule_g_n"].sum())
        abl_full = int(ab_df[(ab_df["split"] == sp) & (ab_df["condition"] == "RULE_G_FULL")]["n_signals"].iloc[0])
        chk = summary["reconciliation_checks"][sp]
        assert disj_sum == abl_full == chk["direct_rule_g_dedup"]
        loo_sp = ab_df[(ab_df["split"] == sp) & (ab_df["mode"] == "leave_one_out")]
        assert (loo_sp["n_ref_signals"] == abl_full).all()
        assert loo_sp["counterfactual_ref"].str.startswith("rule_g_full_vs_minus_").all()
        assert loo_sp["bh_q_value_single_tb"].isna().all()
        sc_sp = ab_df[(ab_df["split"] == sp) & (ab_df["mode"] == "single_condition")]
        assert sc_sp["counterfactual_ref"].str.contains("_without_").all()
        assert sc_sp["bh_q_value_loo_tb"].isna().all()

    rs_df = pd.read_csv(out_dir / "rule_g_regime_sensitivity.csv")
    assert {"discovery", "holdout", "all"}.issubset(set(rs_df["split"]))
    assert res["summary"]["run_id"] == run_id


def test_diagnose_bad_bars_session_index_and_true_close_clamp():
    from hkrocket.research.rule_g_study import _diagnose_bad_bars
    from hkrocket.research.surge_study import STATUS_BAD_FUTURE

    base_d = date(2025, 1, 2)
    rows = [
        # Stock 00001: signal at sidx=0, then suspension jump from sidx=2 to sidx=50 (bad bar far past horizon=3).
        {"stock_code": "00001", "session_index": 0, "trade_date": base_d, "raw_open": 1.0, "raw_high": 1.02, "raw_low": 0.99, "raw_close": 1.0, "tr_open": 1.0, "tr_high": 1.02, "tr_low": 0.99, "tr_close": 1.0, "volume": 1000.0, "provider_used": "tencent_finance"},
        {"stock_code": "00001", "session_index": 1, "trade_date": base_d + timedelta(days=1), "raw_open": 1.0, "raw_high": 1.05, "raw_low": 0.98, "raw_close": 1.01, "tr_open": 1.0, "tr_high": 1.05, "tr_low": 0.98, "tr_close": 1.01, "volume": 1000.0, "provider_used": "tencent_finance"},
        {"stock_code": "00001", "session_index": 2, "trade_date": base_d + timedelta(days=2), "raw_open": 1.01, "raw_high": 1.04, "raw_low": 0.99, "raw_close": 1.02, "tr_open": 1.01, "tr_high": 1.04, "tr_low": 0.99, "tr_close": 1.02, "volume": 1000.0, "provider_used": "tencent_finance"},
        {"stock_code": "00001", "session_index": 50, "trade_date": base_d + timedelta(days=50), "raw_open": 2.0, "raw_high": 1.5, "raw_low": 1.0, "raw_close": 1.2, "tr_open": 2.0, "tr_high": 1.5, "tr_low": 1.0, "tr_close": 1.2, "volume": 1000.0, "provider_used": "akshare_sina"},
        # Stock 00002: two overlapping Rule G signals (sidx=0 and sidx=1) hitting the SAME bad bars at sidx=2 and sidx=3.
        # Original high=1.29 < 1.30 PT barrier -> MUST NOT trigger +30% PT; timeout uses clamped close=1.29 (+0.29).
        {"stock_code": "00002", "session_index": 0, "trade_date": base_d, "raw_open": 1.0, "raw_high": 1.02, "raw_low": 0.99, "raw_close": 1.0, "tr_open": 1.0, "tr_high": 1.02, "tr_low": 0.99, "tr_close": 1.0, "volume": 1000.0, "provider_used": "tencent_finance"},
        {"stock_code": "00002", "session_index": 1, "trade_date": base_d + timedelta(days=1), "raw_open": 1.0, "raw_high": 1.05, "raw_low": 0.98, "raw_close": 1.01, "tr_open": 1.0, "tr_high": 1.05, "tr_low": 0.98, "tr_close": 1.01, "volume": 1000.0, "provider_used": "tencent_finance"},
        {"stock_code": "00002", "session_index": 2, "trade_date": base_d + timedelta(days=2), "raw_open": 1.01, "raw_high": 1.29, "raw_low": 0.90, "raw_close": 1.302, "tr_open": 1.01, "tr_high": 1.29, "tr_low": 0.90, "tr_close": 1.302, "volume": 1000.0, "provider_used": "akshare_sina"},
        {"stock_code": "00002", "session_index": 3, "trade_date": base_d + timedelta(days=3), "raw_open": 1.05, "raw_high": 1.29, "raw_low": 0.90, "raw_close": 1.302, "tr_open": 1.05, "tr_high": 1.29, "tr_low": 0.90, "tr_close": 1.302, "volume": 1000.0, "provider_used": "akshare_sina"},
    ]
    panel = pd.DataFrame(rows)
    rule_g_dedup = np.array([True, False, False, False, True, True, False, False])
    tb_st = np.array([STATUS_BAD_FUTURE, "", "", "", STATUS_BAD_FUTURE, STATUS_BAD_FUTURE, "", ""], dtype=object)
    ch_st = np.array(["", "", "", "", "", "", "", ""], dtype=object)
    amt = np.full(len(panel), 5_000_000.0, dtype="float64")

    diag_df, bad_rows_df, worst_dates = _diagnose_bad_bars(
        panel, rule_g_dedup, tb_st, ch_st, [("holdout", np.ones(len(panel), dtype=bool))], amt,
        horizon=3, fixed_pt=0.30, fixed_sl=-0.15,
    )
    sub_all = diag_df[(diag_df["split"] == "holdout") & (diag_df["liquidity_tier"] == "all")]
    open_out_row = sub_all[sub_all["bad_bar_reason"] == "open_outside_hl"].iloc[0]
    assert int(open_out_row["bad_bars_encountered"]) == 0
    assert int(open_out_row["unique_bad_bars"]) == 0
    assert int(open_out_row["signals_affected"]) == 0
    assert all("open_outside_hl" not in d["date_and_reason"] for d in worst_dates)

    clamp_row = sub_all[sub_all["bad_bar_reason"] == "close_outside_hl_le_1pct"].iloc[0]
    assert int(clamp_row["signals_affected"]) == 2
    assert int(clamp_row["signals_affected_only_this_reason"]) == 2
    assert int(clamp_row["unique_bad_bars"]) == 2
    assert int(clamp_row["bad_bars_encountered"]) == 4
    assert int(clamp_row["close_clamp_1pct_only_recoverable_n"]) == 1  # sidx=0 has full horizon=3; sidx=1 lacks sidx=4.
    assert abs(float(clamp_row["close_clamp_1pct_only_tb_mean"]) - 0.29) < 1e-12

    assert len(bad_rows_df) == 2
    assert set(bad_rows_df["provider_used"]) == {"akshare_sina"}
    assert (bad_rows_df["rule_g_window_hits"] == 2).all()
    assert all(d["unique_bad_bars"] == 1 and d["bad_bar_hits_in_rule_g"] == 2 for d in worst_dates)

