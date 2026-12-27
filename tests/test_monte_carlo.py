from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hkrocket.calendar import HKEXCalendar
from hkrocket.cli import _run, build_parser
from hkrocket.config import load_settings
from hkrocket.data_product import export_data_product
from hkrocket.research.monte_carlo import (
    ANCHOR_CONFIGS,
    build_exit_grid,
    run_monte_carlo_search,
    sample_signal_configs,
)
from hkrocket.storage.duckdb_store import DuckDBStore


def _make_mc_bundle(tmp_path: Path, n_stocks: int = 12, n_sessions: int = 220) -> Path:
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
    sessions = cal.sessions_in_range(date(2024, 1, 2), date(2026, 6, 30))[:n_sessions]
    rng = np.random.default_rng(7)
    rows = []
    codes = [f"{i:05d}" for i in range(1, n_stocks + 1)]
    for c_i, code in enumerate(codes):
        px = 3.0 + 0.5 * c_i
        for i, d in enumerate(sessions):
            # Periodic volume surges followed by gentle drift.
            surge = (i >= 45) and ((i + c_i * 3) % 9 in (0, 1))
            ret = float(rng.normal(0.004 if surge else 0.0005, 0.016))
            o = max(0.5, px)
            c = max(0.5, o * (1.0 + ret))
            h = max(o, c) * (1.0 + (0.04 if surge else 0.012))
            low = min(o, c) * (1.0 - 0.01)
            vol = 8_000_000 if surge else 2_000_000
            amt = float(vol * c)
            rows.append({
                "stock_code": code, "trade_date": d,
                "open": o, "high": h, "low": low, "close": c,
                "volume": vol, "amount": amt, "turnover_rate": 0.25,
            })
            px = c

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": codes,
                "name": [f"S{c}" for c in codes],
                "board": ["Main Board"] * n_stocks,
                "currency": ["HKD"] * n_stocks,
                "board_lot": pd.Series([1000] * n_stocks, dtype="Int64"),
                "instrument_type": ["ordinary"] * n_stocks,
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

    res = export_data_product(settings, output_dir=tmp_path / "dist", version="v_mc", policy_version="policy_v2")
    return Path(res["bundle_dir"])


def test_build_exit_grid_and_signal_sampler_determinism() -> None:
    g50 = build_exit_grid(50)
    assert len(g50) == 50
    assert any(c["label"] == "h20_pt30_sl15" for c in g50)

    g12 = build_exit_grid(12)
    assert len(g12) == 12
    assert any(c["label"] == "h20_pt30_sl15" for c in g12)

    s1 = sample_signal_configs(120, seed=123)
    s2 = sample_signal_configs(120, seed=123)
    assert len(s1) == 120
    assert s1 == s2
    for cfg in s1:
        assert not (cfg["vr_min"] is None and cfg["ar_min"] is None and cfg["breakout_mode"] == "none")


def test_run_monte_carlo_search_end_to_end(tmp_path: Path) -> None:
    bdir = _make_mc_bundle(tmp_path)
    out_dir = tmp_path / "mc_out"
    res = run_monte_carlo_search(
        bdir,
        output_dir=out_dir,
        n_signals=120,
        n_exits=10,
        seed=9,
        min_train_signals=5,
        top_k=15,
        cooldown_sessions=5,
    )
    assert res["n_trials_total"] == 1200
    assert res["n_trials_evaluated"] > 0
    from statistics import NormalDist

    tail = max(min(0.05 / (2.0 * max(2, res["n_trials_evaluated"])), 0.24), 1e-12)
    expected_z = NormalDist().inv_cdf(1.0 - tail)
    assert res["bonferroni_z_bar"] == pytest.approx(round(expected_z, 4), abs=1e-3)
    assert res["bonferroni_method"] == "heuristic_two_sided_bonferroni_alpha_0.05"
    assert res["baseline_scope"] == "stage1_wide_300k_act8_stage2_matched_z_hkd_active_days_cooldown_deduped"
    assert res["stage2_selection_baseline"] == "matched_z_hkd_active_days_cooldown_deduped"
    assert res["selection_scope"] == "train_val_only_holdout_clean"
    assert res["stage1_deduped"] is True
    assert res["strict_t1_only"] is True
    assert res["n_boot"] == 2000
    assert res["t_stat_method"] == "stage1_overlap_complement_stage2_welch_matched_heuristic"
    assert res["ci_method"] == "paired_moving_block_bootstrap_exact_length"
    assert res["train_end_date"] < res["val_start_date"] <= res["val_end_date"] < res["test_start_date"]

    for fn in ("mc_top_strategies.csv", "mc_exit_frontier.csv", "mc_feature_importance.csv", "mc_summary.json", "mc_report.md"):
        assert (out_dir / fn).exists(), fn

    top_df = pd.read_csv(out_dir / "mc_top_strategies.csv")
    assert not top_df.empty
    assert {
        "train_val_pos_splits", "wide_train_val_pos_splits", "wide_passes_mt_bar",
        "test_boot_se", "test_ci_lo", "test_ci_hi", "test_ci_status",
        "train_matched_baseline_gross", "train_matched_excess_gross",
        "test_matched_baseline_gross", "test_matched_excess_gross",
        "test_matched_ci_lo", "test_matched_ci_hi", "test_matched_ci_status",
    }.issubset(top_df.columns)
    tags = set(top_df["source_tag"])
    for a in ANCHOR_CONFIGS:
        assert a["anchor_name"] in tags

    # Verify exact excess_gross = gross_mean - baseline_gross for both wide and matched baselines when valid.
    tr_ok = top_df[top_df["train_n"] > 0]
    assert not tr_ok.empty
    np.testing.assert_allclose(
        tr_ok["train_excess_gross"].to_numpy(),
        (tr_ok["train_gross_mean"] - tr_ok["train_baseline_gross"]).to_numpy(),
        atol=1e-12,
    )
    tr_mt_ok = tr_ok[tr_ok["train_matched_baseline_gross"].notna()]
    if not tr_mt_ok.empty:
        np.testing.assert_allclose(
            tr_mt_ok["train_matched_excess_gross"].to_numpy(),
            (tr_mt_ok["train_gross_mean"] - tr_mt_ok["train_matched_baseline_gross"]).to_numpy(),
            atol=1e-12,
        )

    meta = json.loads((out_dir / "mc_summary.json").read_text(encoding="utf-8"))
    assert meta["n_trials_total"] == 1200


def test_paired_mbb_exact_length_truncation_and_short_span_guard() -> None:
    from hkrocket.research.monte_carlo import _paired_moving_block_bootstrap_diff

    # n_d=25 is NOT divisible by block_len=10 (2*10 + 5): verify distribution matches explicit slice-to-n_d draws!
    n_d, bl, n_boot = 25, 10, 1500
    rng = np.random.default_rng(123)
    s_sum = rng.normal(0.02, 0.05, size=n_d)
    s_cnt = np.ones(n_d, dtype="float64")
    b_sum = rng.normal(0.00, 0.03, size=n_d)
    b_cnt = np.ones(n_d, dtype="float64")
    se, z, lo, hi = _paired_moving_block_bootstrap_diff(s_sum, s_cnt, b_sum, b_cnt, block_len=bl, n_boot=n_boot, seed=99)
    assert np.isfinite(se) and np.isfinite(z) and lo < hi

    # Brute-force reference: concatenate ceil(n_d/bl) circular blocks and slice [:n_d].
    ref_rng = np.random.default_rng(99)
    n_blk = 3
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([(st + np.arange(bl)) % n_d for st in ref_rng.integers(0, n_d, size=n_blk)])[:n_d]
        assert len(idx) == n_d
        diffs.append((s_sum[idx].sum() / s_cnt[idx].sum()) - (b_sum[idx].sum() / b_cnt[idx].sum()))
    ref_se = float(np.std(diffs, ddof=1))
    ref_lo, ref_hi = np.percentile(diffs, [2.5, 97.5])
    # Same distribution (independent RNG draw order differs slightly): check close agreement within MC noise.
    assert abs(se - ref_se) < 0.003
    assert abs(lo - float(ref_lo)) < 0.01
    assert abs(hi - float(ref_hi)) < 0.01

    # Short span (n_d <= block_len and n_d < 2 * block_len) must return NaN (never a zero-width CI).
    for short_n in (8, 10, 19):
        res_short = _paired_moving_block_bootstrap_diff(
            s_sum[:short_n], s_cnt[:short_n], b_sum[:short_n], b_cnt[:short_n],
            block_len=10, n_boot=200, seed=7,
        )
        assert all(np.isnan(v) for v in res_short), f"Expected all-NaN for n_d={short_n}, got {res_short}"


def test_monte_carlo_cli_parser_and_run(tmp_path: Path) -> None:
    bdir = _make_mc_bundle(tmp_path, n_stocks=4, n_sessions=120)
    out_dir = tmp_path / "mc_cli"
    parser = build_parser()
    assert "monte-carlo" in parser.format_help()
    args = parser.parse_args([
        "monte-carlo", "--bundle", str(bdir), "--output-dir", str(out_dir),
        "--n-signals", "20", "--n-exits", "5", "--min-train-signals", "3", "--top-k", "10",
    ])
    assert _run(args) == 0
    assert (out_dir / "mc_report.md").exists()
