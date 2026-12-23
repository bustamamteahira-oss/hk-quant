from datetime import date

import numpy as np
import pandas as pd

from hkrocket.calendar import HKEXCalendar
from hkrocket.cli import _run, build_parser
from hkrocket.data_product import export_data_product
from hkrocket.labels.triple_barrier import build_triple_barrier_labels
from hkrocket.research.surge_study import (
    OUTCOME_NAMES,
    compute_vectorized_triple_barrier_and_speed,
    deduplicate_causal_mask,
)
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


def test_vectorized_triple_barrier_matches_reference_exact():
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2025, 5, 30))[:30]
    cal_df = cal.build_calendar_frame(sessions[0], sessions[-1])
    date_to_sidx = dict(zip(cal_df["trade_date"], cal_df["session_index"]))
    sidx_to_date = dict(zip(cal_df["session_index"], cal_df["trade_date"]))

    # Construct 4 stocks exercising upper_hit, lower_hit gap-through, ambiguous_same_day, timeout, suspension gap, and immature tail.
    def _mk(code: str, spec: list[tuple[int, float, float, float, float, int]]) -> list[dict]:
        return [
            {
                "stock_code": code, "trade_date": sessions[i], "session_index": int(date_to_sidx[sessions[i]]),
                "open": o, "high": h, "low": lo, "close": c,
                "tr_open": o, "tr_high": h, "tr_low": lo, "tr_close": c,
                "volume": v,
            }
            for i, o, h, lo, c, v in spec
        ]

    base_a = [(i, 1.00, 1.35 if i == 3 else 1.05, 0.98, 1.02, 10000) for i in range(15)]
    # Gap-down open (-55%) followed by intraday rally (+35%) on bar 2 -> definite lower_hit at open (0.45)
    base_b = [(i, 0.45 if i == 2 else 1.00, 1.35 if i == 2 else 1.05, 0.40 if i == 2 else 0.98, 1.02, 10000) for i in range(15)]
    # Intraday dual touch on bar 2 (open inside bounds) -> ambiguous_same_day
    base_c = [(i, 1.00, 1.35 if i == 2 else 1.05, 0.80 if i == 2 else 0.98, 1.02, 10000) for i in range(15)]
    # Missing session 4 (gap) + zero-volume entry bar 7
    base_d = [(i, 1.00, 1.04, 0.98, 1.01, 0 if i == 7 else 10000) for i in range(15) if i != 4]

    panel = pd.DataFrame(_mk("00001", base_a) + _mk("00002", base_b) + _mk("00003", base_c) + _mk("00004", base_d))
    panel = panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)

    ref = build_triple_barrier_labels(
        panel[["stock_code", "trade_date", "open", "high", "low", "close", "volume"]],
        horizons=(5, 10), profit_take=0.30, stop_loss=-0.15,
        adjustment_type="tr_verified", calendar=cal, min_window_coverage=1.0,
    )
    vec = compute_vectorized_triple_barrier_and_speed(
        panel, sidx_to_date, horizons=(5, 10), profit_take=0.30, stop_loss=-0.15,
    )

    for h in (5, 10):
        r_h = ref[ref["horizon"] == h].sort_values(["stock_code", "trade_date" if "trade_date" in ref.columns else "signal_date"]).reset_index(drop=True)
        v_h = vec[h]
        assert list(v_h["label_status"]) == list(r_h["label_status"])
        assert [OUTCOME_NAMES[int(x)] for x in v_h["outcome_code"]] == list(r_h["barrier_outcome"])
        for i in range(len(r_h)):
            rv = r_h.iloc[i]
            assert (v_h["window_end_date"][i] == rv["window_end_date"]) or (pd.isna(rv["window_end_date"]) and v_h["window_end_date"][i] is None)
            if pd.isna(rv["barrier_label"]):
                assert np.isnan(v_h["barrier_label"][i])
            else:
                assert int(v_h["barrier_label"][i]) == int(rv["barrier_label"])
                assert bool(v_h["upper_hit_any"][i]) == bool(rv["upper_hit_any"])
                assert bool(v_h["is_ambiguous"][i]) == bool(rv["is_ambiguous"])
                assert abs(float(v_h["gross_return"][i]) - float(rv["gross_return"])) < 1e-12
                assert abs(float(v_h["mfe"][i]) - float(rv["mfe"])) < 1e-12
                assert abs(float(v_h["mae"][i]) - float(rv["mae"])) < 1e-12
                assert int(v_h["holding_sessions"][i]) == int(rv["holding_sessions"])


def test_deduplicate_causal_mask_respects_cooldown():
    code_id = np.array([0, 0, 0, 0, 1, 1], dtype="int32")
    sidx = np.array([10, 12, 20, 21, 12, 13], dtype="int64")
    raw = np.array([True, True, True, True, True, True], dtype=bool)
    kept = deduplicate_causal_mask(code_id, sidx, raw, cooldown_sessions=10)
    assert kept.tolist() == [True, False, True, False, True, False]


def test_surge_study_end_to_end_on_parquet_bundle(tmp_path):
    settings = _settings(tmp_path)
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2025, 8, 29))[:100]
    sec_rows = []
    raw_bar_rows = []
    tr_bar_rows = []
    ca_rows = []
    for k, code in enumerate(("00001", "00002", "00003")):
        sec_rows.append({
            "stock_code": code, "name": f"STK{k}", "board": "Main Board",
            "instrument_type": "ordinary_candidate", "board_lot": 1000, "currency": "HKD",
        })
        for i, d in enumerate(sessions):
            is_spike = i == 50 and code in ("00001", "00002")
            is_surge = 51 <= i <= 55 and code in ("00001", "00002")
            base_px = 1.00 + (0.01 * i if is_surge else 0.0)
            if is_surge:
                px = 1.0 + 0.09 * (i - 50)
            elif is_spike:
                px = 1.12
            else:
                px = base_px
            vol = 500_000 if is_spike else 100_000
            amt = 2_000_000.0 if is_spike else 100_000.0
            # Give 00003 a fake unadjusted 2x pre-split drop in raw only (to verify raw_vs_tr_attribution flips).
            raw_mult = 2.0 if (code == "00003" and i < 60) else 1.0
            raw_bar_rows.append({
                "stock_code": code, "trade_date": d,
                "open": px * 0.98 * raw_mult, "high": px * 1.04 * raw_mult,
                "low": px * 0.97 * raw_mult, "close": px * raw_mult,
                "volume": vol, "amount": amt, "turnover_rate": 0.1,
            })
            tr_bar_rows.append({
                "stock_code": code, "trade_date": d,
                "open": px * 0.98, "high": px * 1.04, "low": px * 0.97, "close": px,
                "volume": vol, "amount": amt, "turnover_rate": 0.1,
                "currency": "HKD", "provider_used": "tr_verified_qfq",
            })
        if code == "00002":
            ca_rows.append({
                "provider_name": "tencent_finance", "stock_code": code,
                "ex_date": sessions[51], "action_type": "split",
                "split_ratio": 2.0, "cash_dividend": None, "raw_factor": None, "description": "split",
            })
        if code == "00003":
            ca_rows.append({
                "provider_name": "tencent_finance", "stock_code": code,
                "ex_date": sessions[60], "action_type": "split",
                "split_ratio": 2.0, "cash_dividend": None, "raw_factor": None, "description": "split",
            })

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        sec_df = pd.DataFrame(sec_rows)
        sec_df["board_lot"] = sec_df["board_lot"].astype("Int64")
        store.save_universe(sec_df, sessions[-1], "hkex_securities_list", "current_survivors_backfill")
        store.save_trading_calendar(cal.build_calendar_frame(sessions[0], sessions[-1]))
        store.save_bars(pd.DataFrame(raw_bar_rows), "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")
        store.replace_adjusted_daily_bars_scope(pd.DataFrame(tr_bar_rows), adjustment_type="tr_verified", source="canonical", policy_version="policy_v2")
        store.save_corporate_actions(pd.DataFrame(ca_rows))

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"stock_code": "00001", "tr_status": "adjusted_qfq", "raw_rows": 100, "adjusted_rows": 100}]).to_csv(
        settings.reports_dir / "tr_verified_adjustment_policy_v2.csv", index=False
    )

    bundle_root = tmp_path / "dist" / "hk_market_data"
    export_data_product(settings, output_dir=bundle_root, version="vtest", policy_version="policy_v2")
    out_dir = tmp_path / "reports" / "surge"

    parser = build_parser()
    rc = _run(parser.parse_args([
        "surge-study", "--bundle", str(bundle_root / "vtest"),
        "--output-dir", str(out_dir),
        "--horizons", "10,20", "--primary-horizon", "20",
        "--n-splits", "1", "--min-train-sessions", "30", "--test-sessions", "20",
    ]))
    assert rc == 0
    for fname in (
        "surge_study_latest.md",
        "ablation_abcd.csv",
        "parameter_grid_vas.csv",
        "parameter_grid_pvb.csv",
        "parameter_grid_a2i.csv",
        "surge_score_topk.csv",
        "yearly_stability.csv",
        "liquidity_tier_diagnostics.csv",
        "rv_20_tier_diagnostics.csv",
        "window_coverage_diagnostics.csv",
        "raw_vs_tr_attribution.csv",
        "raw_vs_tr_flip_securities.csv",
        "tr_verified_status_counts.csv",
        "walk_forward_comparison.csv",
        "latest_signals_preview.csv",
        "latest_candidates_full_market.csv",
    ):
        assert (out_dir / fname).exists(), f"Missing {fname}"

    abl = pd.read_csv(out_dir / "ablation_abcd.csv")
    h20_all = abl[(abl["horizon"] == 20) & (abl["scope"] == "all") & (abl["rule"] == "B_VAS_VR20_AR20_AMT")].iloc[0]
    h20_clean = abl[(abl["horizon"] == 20) & (abl["scope"] == "ex_ca_resume_posthoc") & (abl["rule"] == "B_VAS_VR20_AR20_AMT")].iloc[0]
    assert h20_clean["scope_note"] == "posthoc_diagnostic_only"
    assert int(h20_all["signal_count"]) >= 2
    assert int(h20_clean["signal_count"]) < int(h20_all["signal_count"])
    assert abs(float(h20_all["upper_hit_rate"]) - 1.0) < 1e-9
    for col in ("u_over_ul", "barrier_ev_proxy", "gross_return_mean", "gross_return_median"):
        assert col in abl.columns

    # Exploratory parameter grids explicitly separated from fixed-rule OOS Walk-Forward.
    vas = pd.read_csv(out_dir / "parameter_grid_vas.csv")
    assert (vas["evaluation_scope"] == "exploratory_in_sample_full_period").all()

    wf = pd.read_csv(out_dir / "walk_forward_comparison.csv")
    assert not wf.empty
    assert (wf["evaluation_scope"] == "fixed_rule_walk_forward_oos").all()
    assert (wf["embargo_applied"] == False).all()  # noqa: E712
    assert (wf["excluded_immature_count"] > 0).all()
    assert "F_PVB_40D_CLEAN" in set(wf["rule"])
    assert "G_HYBRID_FRESH_IGNITION" in set(wf["rule"])
    assert "H_SURGE_SCORE_V2_TOP20" in set(wf["rule"])

    # Real raw vs tr_verified attribution catches 00003's pre-split 2x raw drop flipping outcomes.
    attr = pd.read_csv(out_dir / "raw_vs_tr_attribution.csv")
    all_attr = attr[attr["slice"] == "all_common_complete"].iloc[0]
    assert int(all_attr["outcome_flip_count"]) > 0
    flips = pd.read_csv(out_dir / "raw_vs_tr_flip_securities.csv", dtype={"stock_code": str})
    assert "00003" in set(flips["stock_code"])


def test_xhkg_range_window_and_missing_score_guard(tmp_path):
    from hkrocket.research.surge_study import build_unified_surge_features, compute_surge_scores

    settings = _settings(tmp_path)
    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2025, 6, 30))[:60]
    # Drop session 45 to simulate a 1-day halt; session 50 has 20+ prior observed bars
    # yet ONLY 19 observed sessions inside the strict XHKG [sidx-20, sidx-1] window.
    bar_rows = [
        {
            "stock_code": "00001", "trade_date": d,
            "open": 1.0, "high": 1.05, "low": 0.98, "close": 1.0 + 0.001 * i,
            "volume": 100_000, "amount": 100_000.0, "turnover_rate": 0.1,
        }
        for i, d in enumerate(sessions) if i != 45
    ]
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        store.save_universe(
            pd.DataFrame({
                "stock_code": ["00001"], "name": ["TST"], "board": ["Main Board"],
                "instrument_type": ["ordinary_candidate"], "board_lot": pd.Series([1000], dtype="Int64"),
                "currency": ["HKD"],
            }),
            sessions[-1], "hkex_securities_list", "current_survivors_backfill",
        )
        store.save_trading_calendar(cal.build_calendar_frame(sessions[0], sessions[-1]))
        raw_df = pd.DataFrame(bar_rows)
        store.save_bars(raw_df, "canonical", "raw", provider_used="tencent_finance", currency="HKD", policy_version="policy_v2")
        tr_df = raw_df.copy()
        tr_df["currency"] = "HKD"
        tr_df["provider_used"] = "tr_verified_qfq"
        store.replace_adjusted_daily_bars_scope(tr_df, adjustment_type="tr_verified", source="canonical", policy_version="policy_v2")
        # Future corporate action at sessions[52] -> on sessions[50], causal ca_prev_5s=False, posthoc=True.
        store.save_corporate_actions(pd.DataFrame([{
            "provider_name": "tencent_finance", "stock_code": "00001",
            "ex_date": sessions[52], "action_type": "split",
            "split_ratio": 2.0, "cash_dividend": None, "raw_factor": None, "description": "split",
        }]))

    bundle_root = tmp_path / "dist" / "hk_market_data"
    export_data_product(settings, output_dir=bundle_root, version="vgap", policy_version="policy_v2")
    feat = build_unified_surge_features(bundle_root / "vgap")
    r50 = feat[feat["trade_date"] == sessions[50]].iloc[0]
    assert int(r50["cnt_v20"]) == 19
    assert r50["win_cov_20_status"] == "partial"
    assert pd.isna(r50["vr20_mean"])
    assert pd.isna(r50["ar20_med"])
    assert pd.isna(r50["ret_5d"])  # exact sidx-5 (sessions[45]) is missing
    assert bool(r50["ca_prev_5s"]) is False
    assert bool(r50["near_ca_5s_posthoc"]) is True

    sc = compute_surge_scores(feat)
    s50 = sc.loc[feat["trade_date"] == sessions[50]].iloc[0]
    assert bool(s50["score_is_complete"]) is False
    assert pd.isna(s50["surge_score"])
    assert pd.isna(s50["surge_rank"])


def test_cli_format_help_all_subcommands_py314_safe():
    parser = build_parser()
    assert parser.format_help()
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            for name, subparser in action.choices.items():
                assert subparser.format_help(), f"Empty help for subcommand {name}"
