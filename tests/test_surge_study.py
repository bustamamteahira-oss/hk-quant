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
    assert np.all(kept <= raw)

    # Same-day cross-stock signals MUST NOT suppress each other; cooldown<=1 keeps adjacent sessions (s-last>=1), cooldown=2 blocks them.
    same_day_cid = np.array([0, 0, 1, 1, 2], dtype="int32")
    same_day_sidx = np.array([5, 6, 5, 6, 5], dtype="int64")
    same_day_raw = np.array([True, True, True, False, True], dtype=bool)
    assert deduplicate_causal_mask(same_day_cid, same_day_sidx, same_day_raw, cooldown_sessions=0).tolist() == [
        True, True, True, False, True
    ]
    kept_c1 = deduplicate_causal_mask(same_day_cid, same_day_sidx, same_day_raw, cooldown_sessions=1)
    assert kept_c1.tolist() == [True, True, True, False, True]
    assert np.all(kept_c1 <= same_day_raw)
    kept_c2 = deduplicate_causal_mask(same_day_cid, same_day_sidx, same_day_raw, cooldown_sessions=2)
    assert kept_c2.tolist() == [True, False, True, False, True]
    assert np.all(kept_c2 <= same_day_raw)


def test_deduplicate_causal_mask_rejects_bad_inputs():
    import pytest

    cid = np.array([0, 0, 1], dtype="int64")
    sidx = np.array([1, 5, 2], dtype="int64")
    raw_ok = np.array([True, False, True], dtype=bool)

    with pytest.raises(TypeError, match="boolean raw_mask"):
        deduplicate_causal_mask(cid, sidx, np.array([1, 0, 1], dtype="int64"), cooldown_sessions=5)
    with pytest.raises(ValueError, match="length mismatch"):
        deduplicate_causal_mask(cid[:2], sidx, raw_ok, cooldown_sessions=5)
    with pytest.raises(ValueError, match="1D arrays"):
        deduplicate_causal_mask(cid.reshape(1, 3), sidx, raw_ok, cooldown_sessions=5)
    with pytest.raises(ValueError, match="cooldown_sessions"):
        deduplicate_causal_mask(cid, sidx, raw_ok, cooldown_sessions=-1)
    with pytest.raises(ValueError, match="sorted"):
        deduplicate_causal_mask(
            np.array([0, 0, 1], dtype="int64"),
            np.array([10, 5, 2], dtype="int64"),
            np.array([True, True, True], dtype=bool),
            cooldown_sessions=5,
        )
    with pytest.raises(ValueError, match="sorted"):
        deduplicate_causal_mask(
            np.array([1, 0], dtype="int64"),
            np.array([1, 2], dtype="int64"),
            np.array([True, True], dtype=bool),
            cooldown_sessions=5,
        )
    with pytest.raises(ValueError, match="sorted"):
        deduplicate_causal_mask(
            np.array([0, 0], dtype="int64"),
            np.array([5, 2], dtype="int64"),
            np.array([True, True], dtype=bool),
            cooldown_sessions=1,
        )
    neg_kept = deduplicate_causal_mask(
        np.array([-1, -1, 0], dtype="int64"),
        np.array([1, 2, 1], dtype="int64"),
        np.array([True, True, True], dtype=bool),
        cooldown_sessions=5,
    )
    assert neg_kept.tolist() == [True, False, True]


def test_build_features_emits_instrument_type_and_strict_bundle_validation(tmp_path):
    import hashlib
    import json

    import pytest

    from hkrocket.research.surge_study import build_unified_surge_features, validate_bundle_dir

    bdir = tmp_path / "b_strict"
    bdir.mkdir()
    pd.DataFrame([{"stock_code": "00001", "name": "S1", "board": "Main Board", "board_lot": 1000, "instrument_type": "ordinary_candidate"}]).to_parquet(bdir / "securities.parquet", index=False)
    pd.DataFrame([{"exchange": "XHKG", "trade_date": date(2025, 1, 2), "session_index": 1}]).to_parquet(bdir / "trading_calendar.parquet", index=False)
    bar = pd.DataFrame([{
        "stock_code": "00001", "trade_date": date(2025, 1, 2),
        "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2, "volume": 1000.0, "amount": 10200.0, "currency": "HKD",
    }])
    bar.to_parquet(bdir / "daily_bars_raw.parquet", index=False)
    bar.to_parquet(bdir / "daily_bars_tr_verified.parquet", index=False)
    pd.DataFrame(columns=["provider_name", "stock_code", "ex_date", "action_type", "split_ratio", "cash_dividend", "raw_factor", "description"]).to_parquet(
        bdir / "corporate_actions.parquet", index=False
    )

    tbls = {
        t: {"file": f"{t}.parquet", "sha256": hashlib.sha256((bdir / f"{t}.parquet").read_bytes()).hexdigest()}
        for t in ("securities", "trading_calendar", "daily_bars_raw", "daily_bars_tr_verified", "corporate_actions")
    }
    good_m = {"policy_version": "policy_v2", "ordinary_only": True, "tables": tbls}
    mp = bdir / "manifest.json"
    mp.write_text(json.dumps(good_m), encoding="utf-8")

    # Default fail-closed validate_bundle_dir passes on intact manifest and build_unified_surge_features emits instrument_type.
    validate_bundle_dir(bdir)
    feats = build_unified_surge_features(bdir)
    assert "instrument_type" in feats.columns
    assert feats["instrument_type"].iloc[0] == "ordinary_candidate"

    # String "false" / "true" ordinary_only MUST fail closed (strict JSON boolean true required).
    for bad_ord in ("false", "true", 1, False, None):
        mp.write_text(json.dumps({**good_m, "ordinary_only": bad_ord}), encoding="utf-8")
        with pytest.raises(ValueError, match="ordinary_only"):
            validate_bundle_dir(bdir)

    # Missing required table entry, missing sha256, non-64-hex sha256, and redirected file MUST all fail closed.
    t_miss = dict(tbls)
    t_miss.pop("corporate_actions")
    mp.write_text(json.dumps({**good_m, "tables": t_miss}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required table SHA256"):
        validate_bundle_dir(bdir)

    t_nosh = json.loads(json.dumps(tbls))
    t_nosh["securities"].pop("sha256")
    mp.write_text(json.dumps({**good_m, "tables": t_nosh}), encoding="utf-8")
    with pytest.raises(ValueError, match="64-hex sha256"):
        validate_bundle_dir(bdir)

    t_badhex = json.loads(json.dumps(tbls))
    t_badhex["securities"]["sha256"] = "not-a-sha"
    mp.write_text(json.dumps({**good_m, "tables": t_badhex}), encoding="utf-8")
    with pytest.raises(ValueError, match="64-hex sha256"):
        validate_bundle_dir(bdir)

    t_redir = json.loads(json.dumps(tbls))
    t_redir["securities"]["file"] = "other_securities.parquet"
    mp.write_text(json.dumps({**good_m, "tables": t_redir}), encoding="utf-8")
    with pytest.raises(ValueError, match="must reference"):
        validate_bundle_dir(bdir)

    t_alias = json.loads(json.dumps(tbls))
    t_alias["extra_alias"] = {"file": "securities.parquet", "sha256": tbls["securities"]["sha256"]}
    mp.write_text(json.dumps({**good_m, "tables": t_alias}), encoding="utf-8")
    with pytest.raises(ValueError, match="reuses filename"):
        validate_bundle_dir(bdir)

    (bdir / "subdir_entry").mkdir()
    t_dir = json.loads(json.dumps(tbls))
    t_dir["extra_dir"] = {"file": "subdir_entry", "sha256": "a" * 64}
    mp.write_text(json.dumps({**good_m, "tables": t_dir}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a regular file"):
        validate_bundle_dir(bdir)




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
        "ignition_ranker_comparison.csv",
        "market_regime_daily.csv",
        "regime_diagnostics.csv",
        "barrier_sensitivity.csv",
        "nested_walk_forward_g.csv",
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
    for rname in ("F_PVB_40D_CLEAN", "F_CALM_POOL", "G_HYBRID_FRESH_IGNITION", "H_SURGE_SCORE_V2_TOP20", "I_IGNITION_RANK_TOP5", "J_IGNITION_RANK_TOP10"):
        assert rname in set(wf["rule"])
    for col in ("test_baseline_upper_rate", "test_baseline_lower_rate", "test_baseline_u_over_ul", "test_baseline_gross_return_mean", "lift_vs_test_baseline"):
        assert col in wf.columns

    rv_df = pd.read_csv(out_dir / "rv_20_tier_diagnostics.csv")
    for col in ("tier_baseline_lower_rate", "tier_baseline_timeout_rate", "tier_baseline_u_over_ul", "tier_baseline_gross_return_mean"):
        assert col in rv_df.columns
    assert "I_IGNITION_RANK_TOP5" in set(rv_df["rule"])

    ig_df = pd.read_csv(out_dir / "ignition_ranker_comparison.csv")
    assert {"F_CALM_POOL", "I_IGNITION_RANK_TOP5", "J_IGNITION_RANK_TOP10", "G_HYBRID_FRESH_IGNITION"} <= set(ig_df["rule"])

    sens_df = pd.read_csv(out_dir / "barrier_sensitivity.csv")
    assert "h5_pt15_sl08" in set(sens_df["config"])
    assert "h20_vol_sym_pt8x_sl4x" in set(sens_df["config"])

    nested_df = pd.read_csv(out_dir / "nested_walk_forward_g.csv")
    assert not nested_df.empty
    assert {"nested_best_u_over_ul", "nested_best_gross_ret", "fixed_anchor_G_HYBRID_FRESH_IGNITION"} <= set(nested_df["selector"])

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


def test_ignition_ranker_isolation_and_missing_guard():
    import numpy as np

    from hkrocket.research.surge_study import compute_ignition_ranker

    d0 = date(2025, 6, 2)
    panel = pd.DataFrame([
        # Inside pool: tight, high persistence, fresh, strong vr40 -> should be rank #1
        {"stock_code": "00001", "trade_date": d0, "range_20_prev": 0.10, "persist_amt_5d": 5, "ret_5d": 0.02, "vr40_mean": 5.0},
        # Inside pool: wider, lower persistence, hot, weaker vr40 -> should be rank #2
        {"stock_code": "00002", "trade_date": d0, "range_20_prev": 0.35, "persist_amt_5d": 2, "ret_5d": 0.30, "vr40_mean": 2.1},
        # Inside pool: missing vr40_mean -> MUST stay NaN (not 0-filled!)
        {"stock_code": "00003", "trade_date": d0, "range_20_prev": 0.05, "persist_amt_5d": 5, "ret_5d": 0.01, "vr40_mean": np.nan},
        # Outside pool (sleepy stock / blow-off): MUST NOT affect in-pool ranking
        {"stock_code": "00004", "trade_date": d0, "range_20_prev": 0.001, "persist_amt_5d": 5, "ret_5d": -0.50, "vr40_mean": 99.0},
    ])
    pool = np.array([True, True, True, False])
    out = compute_ignition_ranker(panel, pool)
    assert bool(out.loc[0, "ignition_score_is_complete"]) is True
    assert bool(out.loc[1, "ignition_score_is_complete"]) is True
    assert bool(out.loc[2, "ignition_score_is_complete"]) is False
    assert pd.isna(out.loc[2, "ignition_rank_score"])
    assert pd.isna(out.loc[2, "ignition_rank"])
    assert bool(out.loc[3, "ignition_score_is_complete"]) is False
    assert pd.isna(out.loc[3, "ignition_rank"])
    assert float(out.loc[0, "ignition_rank"]) == 1.0
    assert float(out.loc[1, "ignition_rank"]) == 2.0
    assert float(out.loc[0, "ignition_rank_score"]) > float(out.loc[1, "ignition_rank_score"])
    # Pool has 2 valid stocks -> symmetric midpoint percentiles 0.25 and 0.75
    assert abs(float(out.loc[0, "ignition_rank_score"]) - 0.75) < 1e-12
    assert abs(float(out.loc[1, "ignition_rank_score"]) - 0.25) < 1e-12


def test_adaptive_barriers_per_row_exactness():
    import numpy as np

    from hkrocket.research.surge_study import OUTCOME_LOWER_HIT, OUTCOME_UPPER_HIT, compute_vectorized_triple_barrier_and_speed

    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2025, 3, 15))[:12]
    sidx_to_date = {i: d for i, d in enumerate(sessions)}
    rows = []
    for i, d in enumerate(sessions):
        o, h, low, c = 10.0, 10.1, 9.9, 10.0
        if i == 2:
            # Drops -10% intraday (low=9.0): hits -8% stop (row 0), misses -15% stop (row 1)
            o, h, low, c = 9.5, 9.6, 9.0, 9.3
        elif i == 3:
            # Rallies +25% intraday (high=12.5): hits +20% PT (row 1), misses +30% PT
            o, h, low, c = 10.2, 12.5, 10.1, 12.2
        rows.append({
            "stock_code": "00001", "trade_date": d, "session_index": i,
            "tr_open": o, "tr_high": h, "tr_low": low, "tr_close": c, "volume": 1000,
        })
    panel = pd.DataFrame(rows)
    panel2 = panel.copy()
    panel2["stock_code"] = "00002"
    both = pd.concat([panel, panel2], ignore_index=True)
    pt2 = np.full(len(both), 0.30)
    sl2 = np.full(len(both), -0.15)
    sl2[0] = -0.08  # 00001 signal i=0 -> entry i=1 open 10.0, hits -8% on i=2
    pt2[len(panel)] = 0.20  # 00002 signal i=0 -> entry i=1 open 10.0, survives -10% drop on i=2, hits +20% on i=3
    sl2[len(panel)] = -0.15
    mask = np.zeros(len(both), dtype=bool)
    mask[0] = True
    mask[len(panel)] = True
    res = compute_vectorized_triple_barrier_and_speed(
        both, sidx_to_date, horizons=(5,), profit_take_arr=pt2, stop_loss_arr=sl2, eval_mask=mask
    )[5]
    assert int(res["outcome_code"][0]) == OUTCOME_LOWER_HIT
    assert abs(float(res["gross_return"][0]) - (-0.08)) < 1e-12
    assert int(res["outcome_code"][len(panel)]) == OUTCOME_UPPER_HIT
    assert abs(float(res["gross_return"][len(panel)]) - 0.20) < 1e-12


def test_causal_market_regime_no_future_leak():
    from hkrocket.research.surge_study import compute_causal_market_regime

    cal = HKEXCalendar()
    sessions = cal.sessions_in_range(date(2025, 1, 2), date(2025, 6, 30))[:80]
    rows = []
    for i, d in enumerate(sessions):
        rows.append({
            "stock_code": "00001", "trade_date": d, "session_index": i,
            "active_days_20": 20, "amount_median_20": 1_000_000.0, "raw_close": 5.0,
            "ret_1d": 0.01, "ret_20d": 0.05, "above_ma20": True,
        })
    df_full = pd.DataFrame(rows)
    df_cut = df_full.iloc[:65].copy()
    # Flip future returns violently in df_full after day 65
    df_full.loc[65:, "ret_1d"] = -0.40
    df_full.loc[65:, "ret_20d"] = -0.50
    df_full.loc[65:, "above_ma20"] = False

    reg_full = compute_causal_market_regime(df_full).iloc[:65].reset_index(drop=True)
    reg_cut = compute_causal_market_regime(df_cut).reset_index(drop=True)
    pd.testing.assert_frame_equal(reg_full, reg_cut)
    # Day 64 has full 60-session uptrend -> regime_ew_ma60 and regime_on_dual must be True
    assert bool(reg_cut.iloc[64]["regime_ew_ma60"]) is True
    assert bool(reg_cut.iloc[64]["regime_on_dual"]) is True
    assert bool(reg_full.iloc[64]["regime_on_dual"]) is True

