from __future__ import annotations

import bisect
import json
import logging
import shutil
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .exits import simulate_ratchet_chandelier_path
from .surge_study import (
    STATUS_BAD_ENTRY,
    STATUS_BAD_FUTURE,
    STATUS_GAP_ENTRY,
    STATUS_GAP_WINDOW,
    STATUS_INCOMPLETE,
    STUDY_SCHEMA_VERSION,
    build_unified_surge_features,
    compute_causal_market_regime,
    compute_ignition_ranker,
    compute_surge_scores,
    compute_surge_scores_v2,
    validate_bundle_dir,
)

LOG = logging.getLogger(__name__)

DEFAULT_TRACKED_RULES: tuple[str, ...] = (
    "TOUCH_10D_P15_VR5_P3",
    "TOUCH_15D_P15_VR4_P4",
    "TOUCH_15D_P30_VR5_P4",
    "G_HYBRID_FRESH_IGNITION",
    "I_IGNITION_RANK_TOP5",
    "F_PVB_40D_CLEAN",
    "G_DUAL_RV6_H30_P50_S20",
    "MC_2M_BRK10_P4_H30_P50_S20",
)

# Per-rule Triple-Barrier exit profiles: (horizon, profit_take, stop_loss).
# Rules absent from this map inherit update_paper_track()'s default/CLI barrier args.
RULE_EXIT_PROFILES: dict[str, tuple[int, float, float]] = {
    "TOUCH_10D_P15_VR5_P3": (10, 0.15, -0.15),
    "TOUCH_15D_P15_VR4_P4": (15, 0.15, -0.15),
    "TOUCH_15D_P30_VR5_P4": (15, 0.30, -0.15),
    "G_DUAL_RV6_H30_P50_S20": (30, 0.50, -0.20),
    "MC_2M_BRK10_P4_H30_P50_S20": (30, 0.50, -0.20),
    "ML_CH_ENSEMBLE_TOP5": (30, 0.30, -0.15),
    "ML_CH_LGBM_TOP5": (30, 0.30, -0.15),
    "ML_CH_SKLEARN_TOP5": (30, 0.30, -0.15),
    "ML_CH_LINEAR_TOP5": (30, 0.30, -0.15),
    "ML_TB_ENSEMBLE_TOP5": (30, 0.30, -0.15),
    "ML_TB_LGBM_TOP5": (30, 0.30, -0.15),
    "ML_TB_SKLEARN_TOP5": (30, 0.30, -0.15),
    "ML_TB_LINEAR_TOP5": (30, 0.30, -0.15),
    "ML_ENSEMBLE_TOP5": (30, 0.30, -0.15),
    "ML_LGBM_TOP5": (30, 0.30, -0.15),
    "ML_SKLEARN_TOP5": (30, 0.30, -0.15),
    "ML_LINEAR_TOP5": (30, 0.30, -0.15),
}

ML_CH_RULES: tuple[str, ...] = (
    "ML_CH_ENSEMBLE_TOP5",
    "ML_CH_LGBM_TOP5",
    "ML_CH_SKLEARN_TOP5",
    "ML_CH_LINEAR_TOP5",
)

ML_TB_RULES: tuple[str, ...] = (
    "ML_TB_ENSEMBLE_TOP5",
    "ML_TB_LGBM_TOP5",
    "ML_TB_SKLEARN_TOP5",
    "ML_TB_LINEAR_TOP5",
)

# Legacy v3 rows used ML_* names with fixed Triple-Barrier (30, +30%/-15%) semantics.
ML_LEGACY_RULES: tuple[str, ...] = (
    "ML_ENSEMBLE_TOP5",
    "ML_LGBM_TOP5",
    "ML_SKLEARN_TOP5",
    "ML_LINEAR_TOP5",
)

ML_TRACKED_RULES: tuple[str, ...] = ML_CH_RULES + ML_TB_RULES + ML_LEGACY_RULES

# Deterministic scan rules produced by run_daily_scan() and accepted by seed/daily-scan.
ALL_RULE_COLS: tuple[str, ...] = (
    "TOUCH_10D_P15_VR5_P3",
    "TOUCH_15D_P15_VR4_P4",
    "TOUCH_15D_P30_VR5_P4",
    "A_VAS_VR20_AMT",
    "B_VAS_VR20_AR20_AMT",
    "C_PVB_20D",
    "D_A2I_RNG30_P2",
    "E_SURGE_SCORE_TOP20",
    "F_PVB_40D_CLEAN",
    "F_CALM_POOL",
    "G_HYBRID_FRESH_IGNITION",
    "G_DUAL_RV6_H30_P50_S20",
    "H_SURGE_SCORE_V2_TOP20",
    "I_IGNITION_RANK_TOP5",
    "J_IGNITION_RANK_TOP10",
    "MC_2M_BRK10_P4_H30_P50_S20",
)

# Complete set of rules summarized in paper_track_summary.csv (deterministic + ML products).
SUMMARY_ALL_RULES: tuple[str, ...] = ALL_RULE_COLS + ML_TRACKED_RULES

CLOSED_TB_STATUSES: frozenset[str] = frozenset({
    "complete_upper_hit",
    "complete_lower_hit",
    "complete_ambiguous_same_day",
    "complete_timeout",
    "complete_chandelier_exit",
    "complete_ratchet_exit",
    "complete_initial_stop",
})

LEDGER_COLUMNS: tuple[str, ...] = (
    "signal_date",
    "stock_code",
    "board",
    "record_mode",
    "rules_triggered",
    "fresh_rules",
    "in_cooldown_10s",
    "dataset_version",
    "policy_version",
    "code_commit",
    "data_as_of_date",
    "calculated_at",
    "evaluation_dataset_version",
    "evaluation_policy_version",
    "evaluation_code_commit",
    "evaluation_as_of_date",
    "ignition_rank",
    "ignition_rank_score",
    "raw_close_sig",
    "tr_close_sig",
    "board_lot_notional",
    "amount_sig",
    "active_days_20",
    "vr5_mean",
    "ar5_med",
    "vr10_med",
    "ar10_med",
    "vr20_mean",
    "ar20_med",
    "vr40_mean",
    "ret_5d_sig",
    "ret_20d_sig",
    "rv_20_prev",
    "range_20_prev",
    "persist_amt_5d",
    "close_pos",
    "breakout_10",
    "breakout_40",
    "ca_prev_5s",
    "is_post_resume",
    "mkt_breadth_above_ma20",
    "regime_on_dual",
    "hit_reason",
    "exit_mode",
    "profit_take",
    "stop_loss",
    "horizon",
    "ratchet_arm",
    "ratchet_lock",
    "trail_arm",
    "trail_pct",
    "entry_max_gap",
    "entry_date",
    "entry_raw_open",
    "entry_tr_open",
    "entry_gap_pct",
    "entry_gap_bucket",
    "entry_gap_warn_5pct",
    "entry_status",
    "entry_timing",
    "elapsed_sessions",
    "ret_3d_fwd",
    "ret_5d_fwd",
    "ret_10d_fwd",
    "ret_20d_fwd",
    "ret_30d_fwd",
    "latest_date",
    "latest_ret",
    "mfe_so_far",
    "mae_so_far",
    "upper_hit_any_so_far",
    "mfe_until_exit",
    "mae_until_exit",
    "mfe_full_window",
    "mae_full_window",
    "upper_hit_any_full_window",
    "full_window_status",
    "exit_day_path_ambiguous",
    "chandelier_reason",
    "tb_status",
    "tb_exit_date",
    "tb_exit_ret",
    "tb_holding_sessions",
    "missing_data_state_summary",
    "raw_missing_sessions",
    "tr_verified_missing_sessions",
    "both_missing_sessions",
    "both_present_invalid_sessions",
    "missing_session_dates",
    "missing_contiguous_ranges",
    "missing_timing_bucket",
    "missing_data_note",
)


def _fmt_num_or_dash(val: object, fmt: str) -> str:
    if val is None or pd.isna(val):
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    return fmt.format(fv) if np.isfinite(fv) else "—"


def _safe_opt_float(val: object, scale: float = 1.0) -> float:
    if val is None or pd.isna(val):
        return np.nan
    try:
        fv = float(val) * scale
    except (TypeError, ValueError):
        return np.nan
    return fv if np.isfinite(fv) else np.nan


def format_hit_reasons(row: object, rules: list[str] | tuple[str, ...]) -> str:
    """Build a plain-Chinese explanation showing actual values vs rule thresholds."""
    get = row.get if hasattr(row, "get") else (lambda k, d=None: d)

    def _pick(*keys: str) -> object:
        for k in keys:
            v = get(k)
            if v is not None and pd.notna(v):
                return v
        return None

    amt_w = _fmt_num_or_dash(_safe_opt_float(_pick("amount", "amount_sig"), 1e-4), "{:,.0f}万")
    act20 = _fmt_num_or_dash(_pick("active_days_20"), "{:.0f}天")
    vr5 = _fmt_num_or_dash(_pick("vr5_mean"), "{:.1f}倍")
    ar5 = _fmt_num_or_dash(_pick("ar5_med"), "{:.1f}倍")
    vr10 = _fmt_num_or_dash(_pick("vr10_med"), "{:.1f}倍")
    ar10 = _fmt_num_or_dash(_pick("ar10_med"), "{:.1f}倍")
    vr20 = _fmt_num_or_dash(_pick("vr20_mean"), "{:.1f}倍")
    ar20 = _fmt_num_or_dash(_pick("ar20_med"), "{:.1f}倍")
    cp = _fmt_num_or_dash(_safe_opt_float(_pick("close_pos"), 100.0), "{:.0f}%")
    p5 = _fmt_num_or_dash(_pick("persist_amt_5d"), "{:.0f}天")
    ret5 = _fmt_num_or_dash(_safe_opt_float(_pick("ret_5d", "ret_5d_sig"), 100.0), "{:+.1f}%")
    ret20 = _fmt_num_or_dash(_safe_opt_float(_pick("ret_20d", "ret_20d_sig"), 100.0), "{:+.1f}%")
    rng20 = _fmt_num_or_dash(_safe_opt_float(_pick("range_20_prev"), 100.0), "{:.0f}%")
    rv20 = _fmt_num_or_dash(_safe_opt_float(_pick("rv_20_prev"), 100.0), "{:.1f}%")
    breadth = _fmt_num_or_dash(_safe_opt_float(_pick("mkt_breadth_above_ma20"), 100.0), "{:.0f}%")
    ig_rk = _fmt_num_or_dash(_pick("ignition_rank"), "#{:.0f}")
    dual_on = "开" if _parse_bool(_pick("regime_on_dual")) else "关"
    clean_txt = "无复牌/公告" if (not _parse_bool(_pick("ca_prev_5s")) and not _parse_bool(_pick("is_post_resume"))) else "含复牌或近5日公告"

    parts: list[str] = []
    for rn in rules:
        if rn == "TOUCH_10D_P15_VR5_P3":
            parts.append(
                f"【10天冲+15%】成交额{amt_w}(≥200万) · 5日量比{vr5}(≥5) · 5日额比{ar5}(≥3) · 活跃{act20}(≥15) · 突破40日高 · 收盘位置{cp}(≥80%) · 5日内{p5}放量(≥3) · 市场MA20占比{breadth}(≥40%) · {clean_txt}"
            )
        elif rn == "TOUCH_15D_P15_VR4_P4":
            parts.append(
                f"【15天冲+15%】成交额{amt_w}(≥100万) · 5日量比{vr5}(≥4) · 活跃{act20}(≥12) · 收盘位置{cp}(≥70%) · 5日内{p5}放量(≥4) · 20日涨幅{ret20}(≥+5%)"
            )
        elif rn == "TOUCH_15D_P30_VR5_P4":
            parts.append(
                f"【15天冲+30%】成交额{amt_w}(≥300万) · 20日量比{vr20}(≥5) · 活跃{act20}(≥15) · 突破40日高 · 5日内{p5}放量(≥4) · {clean_txt}"
            )
        elif rn == "G_DUAL_RV6_H30_P50_S20":
            parts.append(
                f"【稳健30天】成交额{amt_w}(≥100万) · 20日量比{vr20}(≥2) · 突破40日高 · 5日内{p5}放量(≥3) · 振幅{rng20}(≤40%) · 5日涨{ret5}(≤35%) · 波动率{rv20}(<6%) · 市场双开关{dual_on}"
            )
        elif rn == "MC_2M_BRK10_P4_H30_P50_S20":
            parts.append(
                f"【200万30天】成交额{amt_w}(≥200万) · 10日中位量比{vr10}(≥2.5) · 10日中位额比{ar10}(≥1.5) · 突破10日高 · 5日内{p5}放量(≥4) · 5日涨{ret5}(≤25%) · 市场双开关{dual_on}"
            )
        elif rn == "G_HYBRID_FRESH_IGNITION":
            parts.append(
                f"【主推20天】成交额{amt_w}(≥100万) · 20日量比{vr20}(≥2) · 突破40日高 · 收盘位置{cp}(≥70%) · 5日内{p5}放量(≥3) · 振幅{rng20}(≤40%) · 5日涨{ret5}(≤35%)"
            )
        elif rn == "I_IGNITION_RANK_TOP5":
            parts.append(f"【低波Top5】冷静突破池(波动率{rv20}<6%)当日排第{ig_rk}(≤5)")
        elif rn == "J_IGNITION_RANK_TOP10":
            parts.append(f"【低波Top10】冷静突破池(波动率{rv20}<6%)当日排第{ig_rk}(≤10)")
        elif rn == "F_PVB_40D_CLEAN":
            parts.append(f"【40日突破】成交额{amt_w}(≥100万) · 20日量比{vr20}(≥2) · 突破40日高 · 收盘位置{cp}(≥70%)")
        elif rn == "D_A2I_RNG30_P2":
            parts.append(f"【低位整理】成交额{amt_w}(≥100万) · 20日量比{vr20}(≥2) · 20日额比{ar20}(≥2) · 振幅{rng20}(≤30%) · 收盘位置{cp}(≥70%) · 5日内{p5}放量(≥2)")
        elif rn == "C_PVB_20D":
            parts.append(f"【20日突破】成交额{amt_w}(≥100万) · 20日量比{vr20}(≥2) · 20日额比{ar20}(≥2) · 突破20日高 · 收盘位置{cp}(≥70%)")
        else:
            parts.append(rn)
    return "；".join(parts)


def _current_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        sha = res.stdout.strip()
        return sha if res.returncode == 0 and sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.close(fd)
        df.to_csv(tmp_name, index=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _bundle_max_date(bdir: Path) -> date:
    tr_p = _sql_quote(str(bdir / "daily_bars_tr_verified.parquet"))
    con = duckdb.connect()
    try:
        res = con.execute(f"SELECT MAX(trade_date) FROM read_parquet({tr_p})").fetchone()
    finally:
        con.close()
    if not res or res[0] is None:
        raise ValueError(f"No rows found in {bdir / 'daily_bars_tr_verified.parquet'}")
    return pd.Timestamp(res[0]).date()


def _parse_bool(val: object) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return False
    return str(val).strip().lower() in ("true", "1", "1.0", "yes")


def _compute_tail_panel(
    bdir: Path,
    *,
    target_date: date,
    min_trade_date: date,
    ca_proximity_sessions: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute tail-window causal features, rule flags, ignition ranker, and regime."""
    panel = build_unified_surge_features(
        bdir,
        ca_proximity_sessions=ca_proximity_sessions,
        min_trade_date=min_trade_date,
    )
    if panel.empty:
        return panel, pd.DataFrame()
    panel = panel[panel["trade_date"] <= target_date].reset_index(drop=True)
    if panel.empty:
        return panel, pd.DataFrame()

    amt = panel["amount"].to_numpy(dtype="float64")
    act20 = pd.to_numeric(panel["active_days_20"], errors="coerce").to_numpy(dtype="float64")
    raw_c = panel["raw_close"].to_numpy(dtype="float64")
    cpos = panel["close_pos"].to_numpy(dtype="float64")
    rng20 = panel["range_20_prev"].to_numpy(dtype="float64")
    rv20 = panel["rv_20_prev"].to_numpy(dtype="float64")
    ret5 = panel["ret_5d"].to_numpy(dtype="float64")
    pers5 = pd.to_numeric(panel["persist_amt_5d"], errors="coerce").to_numpy(dtype="float64")
    brk20 = panel["breakout_20"].to_numpy(dtype=bool)
    brk40 = panel["breakout_40"].to_numpy(dtype=bool)
    high10 = panel["high_max_10_prev"].to_numpy(dtype="float64")
    tr_c = panel["tr_close"].to_numpy(dtype="float64")
    vr20_m = panel["vr20_mean"].to_numpy(dtype="float64")
    ar20 = panel["ar20_med"].to_numpy(dtype="float64")

    scores_df = compute_surge_scores(panel)
    scores_v2_df = compute_surge_scores_v2(panel)
    s1_complete = scores_df["score_is_complete"].to_numpy(dtype=bool)
    s2_complete = scores_v2_df["score_v2_is_complete"].to_numpy(dtype=bool)

    liq_10 = np.isfinite(act20) & (act20 >= 10)
    raw_ge_010 = np.isfinite(raw_c) & (raw_c >= 0.10)
    near_brk10 = np.isfinite(high10) & (high10 > 0) & (tr_c >= 0.95 * high10)
    liq_z = liq_10 & (amt >= 1_000_000.0)

    a = liq_z & (vr20_m >= 2.0)
    b = a & (ar20 >= 2.0)
    c20 = b & brk20 & (cpos >= 0.70)
    d_a2i = b & (rng20 <= 0.30) & (cpos >= 0.70) & near_brk10 & (pers5 >= 2)

    s1_pool = liq_z & s1_complete
    s1_rank = (
        scores_df["surge_score"].where(s1_pool, np.nan)
        .groupby(panel["trade_date"]).rank(ascending=False, method="first").to_numpy(dtype="float64")
    )
    e_top20 = s1_pool & (s1_rank <= 20)

    f_pvb40 = liq_z & raw_ge_010 & (vr20_m >= 2.0) & brk40 & (cpos >= 0.70)
    f_calm = f_pvb40 & np.isfinite(rv20) & (rv20 < 0.06)
    g_hybrid = f_pvb40 & (pers5 >= 3) & (rng20 <= 0.40) & np.isfinite(ret5) & (ret5 <= 0.35)

    s2_pool = liq_z & raw_ge_010 & s2_complete
    s2_rank = (
        scores_v2_df["surge_score_v2"].where(s2_pool, np.nan)
        .groupby(panel["trade_date"]).rank(ascending=False, method="first").to_numpy(dtype="float64")
    )
    h_s2_top20 = s2_pool & (s2_rank <= 20)

    ig_df = compute_ignition_ranker(panel, f_calm)
    ig_complete = ig_df["ignition_score_is_complete"].to_numpy(dtype=bool)
    ig_rank = ig_df["ignition_rank"].to_numpy(dtype="float64")
    i_top5 = f_calm & ig_complete & (ig_rank <= 5)
    j_top10 = f_calm & ig_complete & (ig_rank <= 10)

    regime_daily = compute_causal_market_regime(panel)
    panel = panel.copy()
    panel["surge_score"] = scores_df["surge_score"].to_numpy()
    panel["surge_rank"] = scores_df["surge_rank"].to_numpy()
    panel["score_valid_components"] = scores_df["score_valid_components"].to_numpy()
    panel["score_is_complete"] = s1_complete
    panel["surge_score_v2"] = scores_v2_df["surge_score_v2"].to_numpy()
    panel["score_v2_is_complete"] = s2_complete
    panel["ignition_rank_score"] = ig_df["ignition_rank_score"].to_numpy()
    panel["ignition_rank"] = ig_rank
    panel["ignition_score_is_complete"] = ig_complete

    panel["A_VAS_VR20_AMT"] = a
    panel["B_VAS_VR20_AR20_AMT"] = b
    panel["C_PVB_20D"] = c20
    panel["D_A2I_RNG30_P2"] = d_a2i
    panel["E_SURGE_SCORE_TOP20"] = e_top20
    panel["F_PVB_40D_CLEAN"] = f_pvb40
    panel["F_CALM_POOL"] = f_calm
    panel["G_HYBRID_FRESH_IGNITION"] = g_hybrid
    panel["H_SURGE_SCORE_V2_TOP20"] = h_s2_top20
    panel["I_IGNITION_RANK_TOP5"] = i_top5
    panel["J_IGNITION_RANK_TOP10"] = j_top10

    if not regime_daily.empty:
        rmap = regime_daily.set_index("trade_date")
        for rcol in ("mkt_breadth_pos20", "mkt_breadth_above_ma20", "regime_ew_ma60", "regime_on_dual"):
            panel[rcol] = panel["trade_date"].map(rmap[rcol])
    else:
        panel["mkt_breadth_pos20"] = np.nan
        panel["mkt_breadth_above_ma20"] = np.nan
        panel["regime_ew_ma60"] = False
        panel["regime_on_dual"] = False

    reg_dual = panel["regime_on_dual"].fillna(False).to_numpy(dtype=bool)
    brk10 = panel["breakout_10"].to_numpy(dtype=bool)
    vr10_med = pd.to_numeric(panel["vr10_med"], errors="coerce").to_numpy(dtype="float64")
    ar10_med = pd.to_numeric(panel["ar10_med"], errors="coerce").to_numpy(dtype="float64")

    # Parallel control 1: ANCHOR_G_DUAL_REGIME_RV6 evaluated on wider 30d +50%/-20% exit.
    g_dual_rv6_h30 = g_hybrid & np.isfinite(rv20) & (rv20 < 0.06) & reg_dual
    # Parallel control 2: 2M HKD liquid Monte Carlo discovery (10d median VR/AR + brk_10 + p5>=4 + ret5<=25% + dual regime).
    mc_2m_brk10_p4 = (
        raw_ge_010
        & np.isfinite(act20) & (act20 >= 12)
        & np.isfinite(amt) & (amt >= 2_000_000.0)
        & np.isfinite(vr10_med) & (vr10_med >= 2.5)
        & np.isfinite(ar10_med) & (ar10_med >= 1.5)
        & brk10
        & np.isfinite(pers5) & (pers5 >= 4)
        & np.isfinite(ret5) & (ret5 <= 0.25)
        & reg_dual
    )
    panel["G_DUAL_RV6_H30_P50_S20"] = g_dual_rv6_h30
    panel["MC_2M_BRK10_P4_H30_P50_S20"] = mc_2m_brk10_p4

    # Touch-study star rules (exact match to touch_study_20261224 params_json):
    # - TOUCH_10D_P15_VR5_P3: 10d +15%/-15% (lb=5/mean vr>=5 ar>=3 z>=2M act>=15 brk_40 cp>=0.8 p5>=3 breadth>=40% clean)
    # - TOUCH_15D_P15_VR4_P4: 15d +15%/-15% (lb=5/mean vr>=4 z>=1M act>=12 cp>=0.7 p5>=4 r20>=5%)
    # - TOUCH_15D_P30_VR5_P4: 15d +30%/-15% (lb=20/mean vr>=5 z>=3M act>=15 brk_40 p5>=4 clean)
    vr5_m = pd.to_numeric(panel["vr5_mean"], errors="coerce").to_numpy(dtype="float64") if "vr5_mean" in panel.columns else np.full(len(panel), np.nan)
    ar5_m = pd.to_numeric(panel["ar5_med"], errors="coerce").to_numpy(dtype="float64") if "ar5_med" in panel.columns else np.full(len(panel), np.nan)
    ret20 = pd.to_numeric(panel["ret_20d"], errors="coerce").to_numpy(dtype="float64") if "ret_20d" in panel.columns else np.full(len(panel), np.nan)
    breadth = pd.to_numeric(panel["mkt_breadth_above_ma20"], errors="coerce").to_numpy(dtype="float64")
    ca_prev = panel["ca_prev_5s"].fillna(False).to_numpy(dtype=bool) if "ca_prev_5s" in panel.columns else np.zeros(len(panel), dtype=bool)
    post_res = panel["is_post_resume"].fillna(False).to_numpy(dtype=bool) if "is_post_resume" in panel.columns else np.zeros(len(panel), dtype=bool)
    is_clean = (~ca_prev) & (~post_res)

    touch_10d_p15 = (
        raw_ge_010
        & np.isfinite(act20) & (act20 >= 15)
        & np.isfinite(amt) & (amt >= 2_000_000.0)
        & np.isfinite(vr5_m) & (vr5_m >= 5.0)
        & np.isfinite(ar5_m) & (ar5_m >= 3.0)
        & brk40
        & np.isfinite(cpos) & (cpos >= 0.80)
        & np.isfinite(pers5) & (pers5 >= 3)
        & np.isfinite(breadth) & (breadth >= 0.40)
        & is_clean
    )
    touch_15d_p15 = (
        raw_ge_010
        & np.isfinite(act20) & (act20 >= 12)
        & np.isfinite(amt) & (amt >= 1_000_000.0)
        & np.isfinite(vr5_m) & (vr5_m >= 4.0)
        & np.isfinite(cpos) & (cpos >= 0.70)
        & np.isfinite(pers5) & (pers5 >= 4)
        & np.isfinite(ret20) & (ret20 >= 0.05)
    )
    touch_15d_p30 = (
        raw_ge_010
        & np.isfinite(act20) & (act20 >= 15)
        & np.isfinite(amt) & (amt >= 3_000_000.0)
        & np.isfinite(vr20_m) & (vr20_m >= 5.0)
        & brk40
        & np.isfinite(pers5) & (pers5 >= 4)
        & is_clean
    )
    panel["TOUCH_10D_P15_VR5_P3"] = touch_10d_p15
    panel["TOUCH_15D_P15_VR4_P4"] = touch_15d_p15
    panel["TOUCH_15D_P30_VR5_P4"] = touch_15d_p30

    return panel, regime_daily


MISSING_DATA_AUDIT_COLUMNS: tuple[str, ...] = (
    "signal_date",
    "stock_code",
    "exit_mode",
    "trade_date",
    "session_index",
    "missing_state",
    "timing_bucket",
    "raw_present",
    "tr_present",
    "raw_provider_used",
    "raw_policy_version",
    "tr_provider_used",
    "tr_policy_version",
    "note",
)

MISSING_DATA_DISCLAIMER = (
    "side_absence_only_not_confirmed_halt_or_provider_drop;"
    "checks_raw_ohlc_raw_vol_tr_ohlc_not_tr_vol"
)


def _classify_entry_gap(gap_pct: float | None) -> tuple[str, object]:
    """Classify entry open gap strictly for diagnostics (does NOT filter or skip entries)."""
    if gap_pct is None or pd.isna(gap_pct):
        return ("", np.nan)
    gv = float(gap_pct)
    if not np.isfinite(gv):
        return ("", np.nan)
    if gv < -0.05:
        return ("gap_down_lt_-5pct", False)
    if gv < -0.02:
        return ("gap_down_-5_to_-2pct", False)
    if gv <= 0.02:
        return ("flat_-2_to_+2pct", False)
    if gv <= 0.05:
        return ("mild_up_+2_to_+5pct", False)
    if gv <= 0.08:
        return ("high_up_+5_to_+8pct", True)
    return ("extreme_up_gt_+8pct", True)


def _filter_sim_bars(stock_bars: pd.DataFrame | None) -> pd.DataFrame | None:
    """Restrict simulation input to rows present on both raw and tr_verified sides.

    Keeps simulation semantics identical to the historical inner join while allowing
    full side-presence frames to drive the 5-state missing-data audit.
    """
    if stock_bars is None or stock_bars.empty:
        return stock_bars
    if "raw_present" in stock_bars.columns and "tr_present" in stock_bars.columns:
        mask = stock_bars["raw_present"].astype(bool) & stock_bars["tr_present"].astype(bool)
        return stock_bars[mask].reset_index(drop=True)
    return stock_bars


def _build_missing_data_audit(
    row: dict,
    full_stock_bars: pd.DataFrame | None,
    date_to_sidx: dict[date, int],
    *,
    sig_sidx: int | None,
    entry_sidx: int | None,
    exit_sidx: int | None,
    target_end_sidx: int | None,
    max_data_sidx: int,
    exit_mode: str,
    sidx_to_date: dict[int, date] | None = None,
) -> tuple[dict, list[dict]]:
    """Classify every XHKG session in the observation window into 5 explicit presence/validity states.

    States:
    - ``both_present_valid``
    - ``raw_missing`` (tr_verified present, raw absent)
    - ``tr_verified_missing`` (raw present, tr_verified absent)
    - ``both_missing`` (neither side present)
    - ``both_present_invalid`` (both rows present; checks raw OHLC + raw_volume + tr_verified OHLC, not tr_verified.volume)

    Summary statuses:
    - ``not_observed``: no observable XHKG session after ``sig_sidx`` yet
    - ``clean_observed``: full target horizon observed with all sessions valid
    - ``partial_observation``: partial observation window so far with no gaps detected yet
    - ``data_gap_detected(...)``: one or more non-valid sessions observed

    NOTE: ``raw_missing`` and ``tr_verified_missing`` report ONLY which side of the data
    product is absent; they MUST NOT be equated to confirmed exchange halts or provider drops.
    """
    empty_fields = {
        "missing_data_state_summary": "not_observed",
        "raw_missing_sessions": 0,
        "tr_verified_missing_sessions": 0,
        "both_missing_sessions": 0,
        "both_present_invalid_sessions": 0,
        "missing_session_dates": "",
        "missing_contiguous_ranges": "",
        "missing_timing_bucket": "none",
        "missing_data_note": "",
    }
    if sig_sidx is None or max_data_sidx <= sig_sidx:
        return empty_fields, []

    s2d = sidx_to_date if sidx_to_date is not None else {v: k for k, v in date_to_sidx.items()}
    horizon = int(row["horizon"]) if pd.notna(row.get("horizon")) else 20
    eff_target_end = (
        int(target_end_sidx)
        if target_end_sidx is not None
        else (int(entry_sidx) + horizon - 1 if entry_sidx is not None else int(sig_sidx) + horizon)
    )
    obs_end_sidx = min(int(max_data_sidx), eff_target_end)
    if obs_end_sidx <= sig_sidx:
        return empty_fields, []

    row_by_sidx: dict[int, dict] = {}
    if full_stock_bars is not None and not full_stock_bars.empty:
        for rec in full_stock_bars.to_dict(orient="records"):
            si = rec.get("session_index")
            if si is not None and pd.notna(si):
                row_by_sidx[int(si)] = rec

    has_raw_ohlc = (
        full_stock_bars is not None
        and all(c in full_stock_bars.columns for c in ("raw_open", "raw_high", "raw_low", "raw_close"))
    )

    counts = {
        "raw_missing": 0,
        "tr_verified_missing": 0,
        "both_missing": 0,
        "both_present_invalid": 0,
    }
    non_valid_items: list[tuple[int, date | None, str, str, dict]] = []
    timings_seen: set[str] = set()
    sig_date_str = str(pd.Timestamp(row["signal_date"]).date())
    raw_sc = row.get("stock_code")
    stock_code = "" if (raw_sc is None or pd.isna(raw_sc)) else str(raw_sc).zfill(5)

    for s in range(int(sig_sidx) + 1, obs_end_sidx + 1):
        bar = row_by_sidx.get(s)
        t_dt = s2d.get(s) if bar is None else (bar.get("trade_date") or s2d.get(s))
        if entry_sidx is None or s < int(entry_sidx):
            timing = "pre_entry"
        elif exit_sidx is not None and s > int(exit_sidx):
            timing = "post_exit"
        else:
            timing = "in_position_pre_exit"

        if bar is None:
            state = "both_missing"
            bar_meta: dict = {
                "raw_present": False, "tr_present": False,
                "raw_provider_used": "", "raw_policy_version": "",
                "tr_provider_used": "", "tr_policy_version": "",
            }
        else:
            r_pres = bool(bar["raw_present"]) if "raw_present" in bar else True
            t_pres = bool(bar["tr_present"]) if "tr_present" in bar else True
            if r_pres and not t_pres:
                state = "tr_verified_missing"
            elif t_pres and not r_pres:
                state = "raw_missing"
            elif not r_pres and not t_pres:
                state = "both_missing"
            else:
                tr_o = float(bar["tr_open"]) if pd.notna(bar.get("tr_open")) else np.nan
                tr_h = float(bar["tr_high"]) if pd.notna(bar.get("tr_high")) else np.nan
                tr_l = float(bar["tr_low"]) if pd.notna(bar.get("tr_low")) else np.nan
                tr_c = float(bar["tr_close"]) if pd.notna(bar.get("tr_close")) else np.nan
                raw_v = float(bar["raw_volume"]) if pd.notna(bar.get("raw_volume")) else np.nan
                tr_ok = _bar_is_valid(tr_o, tr_h, tr_l, tr_c) and np.isfinite(raw_v) and raw_v > 0.0
                raw_ok = True
                if has_raw_ohlc:
                    ro = float(bar["raw_open"]) if pd.notna(bar.get("raw_open")) else np.nan
                    rh = float(bar["raw_high"]) if pd.notna(bar.get("raw_high")) else np.nan
                    rl = float(bar["raw_low"]) if pd.notna(bar.get("raw_low")) else np.nan
                    rc = float(bar["raw_close"]) if pd.notna(bar.get("raw_close")) else np.nan
                    raw_ok = _bar_is_valid(ro, rh, rl, rc)
                state = "both_present_valid" if (tr_ok and raw_ok) else "both_present_invalid"
            bar_meta = {
                "raw_present": r_pres,
                "tr_present": t_pres,
                "raw_provider_used": "" if pd.isna(bar.get("raw_provider_used")) else str(bar.get("raw_provider_used") or ""),
                "raw_policy_version": "" if pd.isna(bar.get("raw_policy_version")) else str(bar.get("raw_policy_version") or ""),
                "tr_provider_used": "" if pd.isna(bar.get("tr_provider_used")) else str(bar.get("tr_provider_used") or ""),
                "tr_policy_version": "" if pd.isna(bar.get("tr_policy_version")) else str(bar.get("tr_policy_version") or ""),
            }

        if state != "both_present_valid":
            counts[state] += 1
            timings_seen.add(timing)
            non_valid_items.append((s, t_dt, state, timing, bar_meta))

    if not non_valid_items:
        clean_fields = dict(empty_fields)
        clean_fields["missing_data_state_summary"] = (
            "clean_observed" if obs_end_sidx >= eff_target_end else "partial_observation"
        )
        return clean_fields, []

    ranges: list[str] = []
    cur_start_s, cur_start_d, cur_st, cur_tm, _ = non_valid_items[0]
    cur_end_s, cur_end_d = cur_start_s, cur_start_d
    for s_i, d_i, st_i, tm_i, _ in non_valid_items[1:]:
        if s_i == cur_end_s + 1 and st_i == cur_st and tm_i == cur_tm:
            cur_end_s, cur_end_d = s_i, d_i
        else:
            d0 = str(cur_start_d) if cur_start_d is not None else f"sidx:{cur_start_s}"
            d1 = str(cur_end_d) if cur_end_d is not None else f"sidx:{cur_end_s}"
            span = d0 if d0 == d1 else f"{d0}..{d1}"
            ranges.append(f"{span}({cur_st}:{cur_tm})")
            cur_start_s, cur_start_d, cur_st, cur_tm = s_i, d_i, st_i, tm_i
            cur_end_s, cur_end_d = s_i, d_i
    d0 = str(cur_start_d) if cur_start_d is not None else f"sidx:{cur_start_s}"
    d1 = str(cur_end_d) if cur_end_d is not None else f"sidx:{cur_end_s}"
    span = d0 if d0 == d1 else f"{d0}..{d1}"
    ranges.append(f"{span}({cur_st}:{cur_tm})")

    date_tokens = [
        f"{str(d_i) if d_i is not None else f'sidx:{s_i}'}:{st_i}:{tm_i}"
        for s_i, d_i, st_i, tm_i, _ in non_valid_items
    ]
    summary_parts = [f"{k}:{v}" for k, v in counts.items() if v > 0]
    timing_bucket = next(iter(timings_seen)) if len(timings_seen) == 1 else "mixed"

    audit_events = [
        {
            "signal_date": sig_date_str,
            "stock_code": stock_code,
            "exit_mode": exit_mode,
            "trade_date": str(d_i) if d_i is not None else "",
            "session_index": int(s_i),
            "missing_state": st_i,
            "timing_bucket": tm_i,
            "raw_present": bool(meta["raw_present"]),
            "tr_present": bool(meta["tr_present"]),
            "raw_provider_used": meta["raw_provider_used"],
            "raw_policy_version": meta["raw_policy_version"],
            "tr_provider_used": meta["tr_provider_used"],
            "tr_policy_version": meta["tr_policy_version"],
            "note": MISSING_DATA_DISCLAIMER,
        }
        for s_i, d_i, st_i, tm_i, meta in non_valid_items
    ]
    fields = {
        "missing_data_state_summary": f"data_gap_detected({';'.join(summary_parts)})",
        "raw_missing_sessions": counts["raw_missing"],
        "tr_verified_missing_sessions": counts["tr_verified_missing"],
        "both_missing_sessions": counts["both_missing"],
        "both_present_invalid_sessions": counts["both_present_invalid"],
        "missing_session_dates": "|".join(date_tokens),
        "missing_contiguous_ranges": "|".join(ranges),
        "missing_timing_bucket": timing_bucket,
        "missing_data_note": MISSING_DATA_DISCLAIMER,
    }
    return fields, audit_events


def _load_forward_bars(
    bdir: Path,
    stock_codes: list[str],
    min_signal_date: date,
    max_trade_date: date,
) -> tuple[dict[str, pd.DataFrame], dict[date, int], dict[int, date], date]:
    """Load tracked stocks' raw and tr_verified bars via FULL OUTER JOIN to preserve single-side gaps.

    Fail-closed on duplicate ``(stock_code, trade_date)`` keys inside either side before joining,
    and warns when non-HKD or missing-currency rows are filtered out.
    """
    cal_df = pd.read_parquet(bdir / "trading_calendar.parquet")
    cal_df = cal_df[cal_df["exchange"] == "XHKG"].sort_values("session_index")
    cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
    date_to_sidx = dict(zip(cal_df["trade_date"], cal_df["session_index"].astype(int)))
    sidx_to_date = dict(zip(cal_df["session_index"].astype(int), cal_df["trade_date"]))
    if not stock_codes:
        return {}, date_to_sidx, sidx_to_date, max_trade_date

    raw_p = _sql_quote(str(bdir / "daily_bars_raw.parquet"))
    tr_p = _sql_quote(str(bdir / "daily_bars_tr_verified.parquet"))
    codes_sql = ", ".join(_sql_quote(c) for c in sorted(set(stock_codes)))
    min_lit = _sql_quote(min_signal_date.isoformat())
    max_lit = _sql_quote(max_trade_date.isoformat())

    con = duckdb.connect()
    try:
        for tbl_label, tbl_path in (
            ("daily_bars_raw.parquet", raw_p),
            ("daily_bars_tr_verified.parquet", tr_p),
        ):
            non_hkd_n = int(
                con.execute(
                    f"""
                    SELECT COUNT(*) FROM read_parquet({tbl_path})
                    WHERE stock_code IN ({codes_sql})
                      AND trade_date >= DATE {min_lit}
                      AND trade_date <= DATE {max_lit}
                      AND UPPER(COALESCE(currency, '')) <> 'HKD'
                    """
                ).fetchone()[0]
            )
            if non_hkd_n > 0:
                LOG.warning(
                    "Filtered %d non-HKD or missing-currency rows from %s for tracked window %s..%s",
                    non_hkd_n,
                    tbl_label,
                    min_signal_date.isoformat(),
                    max_trade_date.isoformat(),
                )
            dup_rows = con.execute(
                f"""
                SELECT stock_code, trade_date, COUNT(*) AS cnt
                FROM read_parquet({tbl_path})
                WHERE stock_code IN ({codes_sql})
                  AND trade_date >= DATE {min_lit}
                  AND trade_date <= DATE {max_lit}
                  AND UPPER(COALESCE(currency, '')) = 'HKD'
                GROUP BY stock_code, trade_date
                HAVING COUNT(*) > 1
                ORDER BY stock_code, trade_date
                LIMIT 10
                """
            ).fetchall()
            if dup_rows:
                sample = ", ".join(f"({sc},{td},x{cnt})" for sc, td, cnt in dup_rows)
                raise ValueError(
                    f"Duplicate (stock_code, trade_date) keys in {tbl_label} before FULL OUTER JOIN: {sample}"
                )

        bars = con.execute(
            f"""
            WITH r AS (
                SELECT
                    stock_code,
                    trade_date,
                    CAST(open AS DOUBLE) AS raw_open,
                    CAST(high AS DOUBLE) AS raw_high,
                    CAST(low AS DOUBLE) AS raw_low,
                    CAST(close AS DOUBLE) AS raw_close,
                    CAST(volume AS DOUBLE) AS raw_volume,
                    CAST(provider_used AS VARCHAR) AS raw_provider_used,
                    CAST(policy_version AS VARCHAR) AS raw_policy_version
                FROM read_parquet({raw_p})
                WHERE stock_code IN ({codes_sql})
                  AND trade_date >= DATE {min_lit}
                  AND trade_date <= DATE {max_lit}
                  AND UPPER(COALESCE(currency, '')) = 'HKD'
            ),
            a AS (
                SELECT
                    stock_code,
                    trade_date,
                    CAST(open AS DOUBLE) AS tr_open,
                    CAST(high AS DOUBLE) AS tr_high,
                    CAST(low AS DOUBLE) AS tr_low,
                    CAST(close AS DOUBLE) AS tr_close,
                    CAST(provider_used AS VARCHAR) AS tr_provider_used,
                    CAST(policy_version AS VARCHAR) AS tr_policy_version
                FROM read_parquet({tr_p})
                WHERE stock_code IN ({codes_sql})
                  AND trade_date >= DATE {min_lit}
                  AND trade_date <= DATE {max_lit}
                  AND UPPER(COALESCE(currency, '')) = 'HKD'
            )
            SELECT
                COALESCE(r.stock_code, a.stock_code) AS stock_code,
                COALESCE(r.trade_date, a.trade_date) AS trade_date,
                (r.stock_code IS NOT NULL) AS raw_present,
                (a.stock_code IS NOT NULL) AS tr_present,
                r.raw_open,
                r.raw_high,
                r.raw_low,
                r.raw_close,
                r.raw_volume,
                r.raw_provider_used,
                r.raw_policy_version,
                a.tr_open,
                a.tr_high,
                a.tr_low,
                a.tr_close,
                a.tr_provider_used,
                a.tr_policy_version
            FROM r
            FULL OUTER JOIN a
              ON r.stock_code = a.stock_code AND r.trade_date = a.trade_date
            ORDER BY stock_code, trade_date
            """
        ).df()
    finally:
        con.close()

    if bars.empty:
        return {}, date_to_sidx, sidx_to_date, max_trade_date
    bars["trade_date"] = pd.to_datetime(bars["trade_date"]).dt.date
    bars["session_index"] = bars["trade_date"].map(date_to_sidx)
    bars = bars.dropna(subset=["session_index"]).copy()
    bars["session_index"] = bars["session_index"].astype("int64")
    by_code = {code: grp.sort_values("session_index").reset_index(drop=True) for code, grp in bars.groupby("stock_code", sort=False)}
    # Use market-wide max_trade_date so a single tracked stock halting does not freeze other stocks' open clock.
    eff_max_date = max(max_trade_date, max(bars["trade_date"])) if not bars.empty else max_trade_date
    return by_code, date_to_sidx, sidx_to_date, eff_max_date


def _bar_is_valid(row_o: float, row_h: float, row_l: float, row_c: float) -> bool:
    return (
        np.isfinite(row_o) and np.isfinite(row_h) and np.isfinite(row_l) and np.isfinite(row_c)
        and row_o > 0 and row_h > 0 and row_l > 0 and row_c > 0
        and row_h >= row_l
        and row_h >= max(row_o, row_c)
        and row_l <= min(row_o, row_c)
    )


def _attach_missing_audit(
    res: dict,
    row: dict,
    full_stock_bars: pd.DataFrame | None,
    date_to_sidx: dict[date, int],
    *,
    sig_sidx: int | None,
    entry_sidx: int | None,
    target_end_sidx: int | None,
    max_data_sidx: int,
    exit_mode: str,
    sidx_to_date: dict[int, date] | None,
    missing_audit_sink: list[dict] | None,
) -> dict:
    exit_sidx = (
        date_to_sidx.get(pd.Timestamp(res["tb_exit_date"]).date())
        if res.get("tb_exit_date") is not None and pd.notna(res.get("tb_exit_date"))
        else None
    )
    m_fields, m_events = _build_missing_data_audit(
        row,
        full_stock_bars,
        date_to_sidx,
        sig_sidx=sig_sidx,
        entry_sidx=entry_sidx,
        exit_sidx=exit_sidx,
        target_end_sidx=target_end_sidx,
        max_data_sidx=max_data_sidx,
        exit_mode=exit_mode,
        sidx_to_date=sidx_to_date,
    )
    res.update(m_fields)
    if missing_audit_sink is not None and m_events:
        missing_audit_sink.extend(m_events)
    return res


def _evaluate_ledger_row_forward(
    row: dict,
    stock_bars: pd.DataFrame | None,
    date_to_sidx: dict[date, int],
    max_data_date: date,
    *,
    max_entry_session_gap: int = 1,
    sidx_to_date: dict[int, date] | None = None,
    missing_audit_sink: list[dict] | None = None,
) -> dict:
    """Backfill forward realized gross outcomes matching ``triple_barrier.py`` semantics."""
    full_stock_bars = stock_bars
    stock_bars = _filter_sim_bars(full_stock_bars)

    sig_date = pd.Timestamp(row["signal_date"]).date()
    sig_sidx = date_to_sidx.get(sig_date)
    pt = float(row["profit_take"])
    sl = float(row["stop_loss"])
    horizon = int(row["horizon"])
    row_gap = row.get("entry_max_gap")
    eff_max_gap = int(float(row_gap)) if (row_gap is not None and pd.notna(row_gap)) else int(max_entry_session_gap)
    eff_max_gap = max(1, eff_max_gap)
    tr_close_sig_fallback = float(row["tr_close_sig"]) if pd.notna(row["tr_close_sig"]) else np.nan
    max_data_sidx = date_to_sidx.get(max_data_date, -1)

    res = {
        "exit_mode": "fixed_tb",
        "entry_max_gap": eff_max_gap,
        "entry_date": None,
        "entry_raw_open": np.nan,
        "entry_tr_open": np.nan,
        "entry_gap_pct": np.nan,
        "entry_gap_bucket": "",
        "entry_gap_warn_5pct": np.nan,
        "entry_status": "pending_next_session",
        "entry_timing": "pending",
        "elapsed_sessions": 0,
        "ret_3d_fwd": np.nan,
        "ret_5d_fwd": np.nan,
        "ret_10d_fwd": np.nan,
        "ret_20d_fwd": np.nan,
        "ret_30d_fwd": np.nan,
        "latest_date": None,
        "latest_ret": np.nan,
        "mfe_so_far": np.nan,
        "mae_so_far": np.nan,
        "upper_hit_any_so_far": False,
        "mfe_until_exit": np.nan,
        "mae_until_exit": np.nan,
        "mfe_full_window": np.nan,
        "mae_full_window": np.nan,
        "upper_hit_any_full_window": False,
        "full_window_status": "not_evaluated",
        "exit_day_path_ambiguous": False,
        "chandelier_reason": "",
        "tb_status": "pending_entry",
        "tb_exit_date": None,
        "tb_exit_ret": np.nan,
        "tb_holding_sessions": np.nan,
    }

    def _done(e_sidx: int | None = None, t_end: int | None = None) -> dict:
        return _attach_missing_audit(
            res, row, full_stock_bars, date_to_sidx,
            sig_sidx=sig_sidx, entry_sidx=e_sidx, target_end_sidx=t_end,
            max_data_sidx=max_data_sidx, exit_mode="fixed_tb",
            sidx_to_date=sidx_to_date, missing_audit_sink=missing_audit_sink,
        )

    if sig_sidx is None or stock_bars is None or stock_bars.empty:
        return _done()

    sidxs = stock_bars["session_index"].to_numpy(dtype="int64")
    after_pos = int(np.searchsorted(sidxs, sig_sidx, side="right"))
    if after_pos >= len(sidxs):
        return _done()

    # Prefer same-bundle signal-day tr_close so qfq rescaling never creates bogus entry_gap_pct.
    sig_pos = int(np.searchsorted(sidxs, sig_sidx, side="left"))
    tr_close_sig = tr_close_sig_fallback
    if sig_pos < len(sidxs) and int(sidxs[sig_pos]) == sig_sidx:
        sb_c = stock_bars.iloc[sig_pos]["tr_close"]
        if pd.notna(sb_c) and np.isfinite(float(sb_c)) and float(sb_c) > 0:
            tr_close_sig = float(sb_c)

    entry_sidx = int(sidxs[after_pos])
    entry_gap = entry_sidx - sig_sidx
    if entry_gap > eff_max_gap:
        res["entry_status"] = STATUS_GAP_ENTRY
        res["entry_timing"] = "gap_entry"
        res["tb_status"] = STATUS_GAP_ENTRY
        return _done()

    e_bar = stock_bars.iloc[after_pos]
    e_raw_o = float(e_bar["raw_open"]) if pd.notna(e_bar["raw_open"]) else np.nan
    e_raw_v = float(e_bar["raw_volume"]) if pd.notna(e_bar["raw_volume"]) else np.nan
    e_tr_o = float(e_bar["tr_open"]) if pd.notna(e_bar["tr_open"]) else np.nan
    e_tr_h = float(e_bar["tr_high"]) if pd.notna(e_bar["tr_high"]) else np.nan
    e_tr_l = float(e_bar["tr_low"]) if pd.notna(e_bar["tr_low"]) else np.nan
    e_tr_c = float(e_bar["tr_close"]) if pd.notna(e_bar["tr_close"]) else np.nan
    res["entry_date"] = e_bar["trade_date"]
    res["entry_raw_open"] = e_raw_o
    res["entry_tr_open"] = e_tr_o

    if not (_bar_is_valid(e_tr_o, e_tr_h, e_tr_l, e_tr_c) and np.isfinite(e_raw_v) and e_raw_v > 0):
        res["entry_status"] = STATUS_BAD_ENTRY
        res["entry_timing"] = "invalid_entry_data"
        res["tb_status"] = STATUS_BAD_ENTRY
        return _done()

    res["entry_status"] = "entered"
    res["entry_timing"] = "next_session_entry" if entry_gap == 1 else "delayed_resume_entry"
    if np.isfinite(tr_close_sig) and tr_close_sig > 0:
        gap_val = float(e_tr_o / tr_close_sig - 1.0)
        res["entry_gap_pct"] = gap_val
        res["entry_gap_bucket"], res["entry_gap_warn_5pct"] = _classify_entry_gap(gap_val)

    target_end_sidx = entry_sidx + horizon - 1
    end_pos = int(np.searchsorted(sidxs, target_end_sidx, side="right"))
    win = stock_bars.iloc[after_pos:end_pos]
    if win.empty:
        return _done(entry_sidx, target_end_sidx)

    w_sidx = win["session_index"].to_numpy(dtype="int64")
    w_dates = win["trade_date"].tolist()
    w_o = win["tr_open"].to_numpy(dtype="float64")
    w_h = win["tr_high"].to_numpy(dtype="float64")
    w_l = win["tr_low"].to_numpy(dtype="float64")
    w_c = win["tr_close"].to_numpy(dtype="float64")
    w_v = win["raw_volume"].to_numpy(dtype="float64")

    upper = e_tr_o * (1.0 + pt)
    lower = e_tr_o * (1.0 + sl)

    res["elapsed_sessions"] = int(min(max_data_sidx, target_end_sidx) - entry_sidx + 1) if max_data_sidx >= entry_sidx else 0

    # Restrict latest_date/latest_ret/ret_*_fwd strictly to the contiguous valid tradable prefix.
    contig_prefix_len = 0
    for j in range(len(w_sidx)):
        prev_sj = entry_sidx if j == 0 else int(w_sidx[j - 1])
        if (int(w_sidx[j]) - prev_sj) > 1:
            break
        if not (_bar_is_valid(w_o[j], w_h[j], w_l[j], w_c[j]) and np.isfinite(w_v[j]) and w_v[j] > 0.0):
            break
        contig_prefix_len += 1
    if contig_prefix_len > 0:
        last_j = contig_prefix_len - 1
        res["latest_date"] = w_dates[last_j]
        res["latest_ret"] = float(w_c[last_j] / e_tr_o - 1.0)
        sidx_pos_map = {int(s): i for i, s in enumerate(w_sidx[:contig_prefix_len])}
        for k_days, col in ((3, "ret_3d_fwd"), (5, "ret_5d_fwd"), (10, "ret_10d_fwd"), (20, "ret_20d_fwd"), (30, "ret_30d_fwd")):
            if k_days <= horizon:
                p = sidx_pos_map.get(entry_sidx + k_days - 1)
                if p is not None and np.isfinite(w_c[p]) and w_c[p] > 0:
                    res[col] = float(w_c[p] / e_tr_o - 1.0)

    max_h_until = -np.inf
    min_l_until = np.inf
    u_any_until = False
    max_h_full = -np.inf
    min_l_full = np.inf
    u_any_full = False
    exit_ambig = False
    bad_bar_seen = False
    pre_res_gap = False
    pre_res_bad = False
    fw_gap_after_exit = False
    fw_bad_after_exit = False
    fw_obs_ok = 0
    resolved = False
    full_contiguous = True

    for i in range(len(w_sidx)):
        cur_sidx = int(w_sidx[i])
        prev_sidx = entry_sidx if i == 0 else int(w_sidx[i - 1])
        is_gap = (cur_sidx - prev_sidx) > 1
        if is_gap:
            full_contiguous = False
            if not resolved:
                pre_res_gap = True
                break
            fw_gap_after_exit = True
            continue

        ok = _bar_is_valid(w_o[i], w_h[i], w_l[i], w_c[i])
        tradable = np.isfinite(w_v[i]) and w_v[i] > 0.0
        if not ok:
            bad_bar_seen = True
            full_contiguous = False
            if not resolved:
                pre_res_bad = True
                break
            fw_bad_after_exit = True
            continue
        if not tradable:
            full_contiguous = False
            if not resolved:
                pre_res_gap = True
                break
            fw_bad_after_exit = True
            continue

        # Track contiguous prefix of full-window diagnostics (stops at first gap/bad/zero-vol bar!).
        if full_contiguous:
            if w_h[i] > max_h_full:
                max_h_full = float(w_h[i])
            if w_l[i] < min_l_full:
                min_l_full = float(w_l[i])
            if w_h[i] >= upper:
                u_any_full = True
            fw_obs_ok += 1

        if resolved:
            continue

        # Seed pre-exit extremes with entry open on the first valid bar.
        if not np.isfinite(max_h_until):
            max_h_until = float(e_tr_o)
        if not np.isfinite(min_l_until):
            min_l_until = float(e_tr_o)

        k = int(cur_sidx - entry_sidx + 1)
        hit_up = w_h[i] >= upper
        hit_dn = w_l[i] <= lower

        # Open-gap exits execute instantaneously at open: NEVER include post-open high/low in until_exit!
        if k > 1 and w_o[i] >= upper:
            max_h_until = max(max_h_until, float(w_o[i]))
            min_l_until = min(min_l_until, float(w_o[i]))
            u_any_until = True
            exit_ambig = False
            res["tb_status"] = "complete_upper_hit"
            res["tb_exit_date"] = w_dates[i]
            res["tb_exit_ret"] = float(w_o[i] / e_tr_o - 1.0)
            res["tb_holding_sessions"] = k
            resolved = True
        elif k > 1 and w_o[i] <= lower:
            max_h_until = max(max_h_until, float(w_o[i]))
            min_l_until = min(min_l_until, float(w_o[i]))
            exit_ambig = False
            res["tb_status"] = "complete_lower_hit"
            res["tb_exit_date"] = w_dates[i]
            res["tb_exit_ret"] = float(w_o[i] / e_tr_o - 1.0)
            res["tb_holding_sessions"] = k
            resolved = True
        elif hit_up and hit_dn:
            prev_max_px, prev_min_px = max_h_until, min_l_until
            max_h_until = max(prev_max_px, float(lower))
            min_l_until = min(prev_min_px, float(lower))
            exit_ambig = True
            res["tb_status"] = "complete_ambiguous_same_day"
            res["tb_exit_date"] = w_dates[i]
            res["tb_exit_ret"] = sl
            res["tb_holding_sessions"] = k
            resolved = True
        elif hit_up:
            prev_max_px, prev_min_px = max_h_until, min_l_until
            max_h_until = max(prev_max_px, float(upper))
            min_l_until = min(prev_min_px, float(upper))
            u_any_until = True
            exit_ambig = bool(w_l[i] < min_l_until or w_h[i] > max_h_until)
            res["tb_status"] = "complete_upper_hit"
            res["tb_exit_date"] = w_dates[i]
            res["tb_exit_ret"] = pt
            res["tb_holding_sessions"] = k
            resolved = True
        elif hit_dn:
            prev_max_px, prev_min_px = max_h_until, min_l_until
            max_h_until = max(prev_max_px, float(lower))
            min_l_until = min(prev_min_px, float(lower))
            exit_ambig = bool(w_h[i] > max_h_until or w_l[i] < min_l_until)
            res["tb_status"] = "complete_lower_hit"
            res["tb_exit_date"] = w_dates[i]
            res["tb_exit_ret"] = sl
            res["tb_holding_sessions"] = k
            resolved = True
        else:
            if w_h[i] > max_h_until:
                max_h_until = float(w_h[i])
            if w_l[i] < min_l_until:
                min_l_until = float(w_l[i])

    # Determine explicit full-window completeness status.
    if fw_gap_after_exit or pre_res_gap:
        fw_status = "gap_after_exit" if resolved else "gap_in_window"
    elif fw_bad_after_exit or pre_res_bad:
        fw_status = "bad_bar_after_exit" if resolved else "bad_bar_in_window"
    elif max_data_sidx < target_end_sidx:
        fw_status = "open_partial"
    elif fw_obs_ok < horizon:
        fw_status = "partial_after_exit" if resolved else "incomplete"
    else:
        fw_status = "complete"
    res["full_window_status"] = fw_status

    res["upper_hit_any_so_far"] = u_any_until
    res["upper_hit_any_full_window"] = u_any_full
    res["exit_day_path_ambiguous"] = exit_ambig
    if np.isfinite(max_h_until):
        mfe_u = float(max_h_until / e_tr_o - 1.0)
        res["mfe_until_exit"] = mfe_u
        res["mfe_so_far"] = mfe_u
    if np.isfinite(min_l_until):
        mae_u = float(min_l_until / e_tr_o - 1.0)
        res["mae_until_exit"] = mae_u
        res["mae_so_far"] = mae_u
    if np.isfinite(max_h_full):
        res["mfe_full_window"] = float(max_h_full / e_tr_o - 1.0)
    if np.isfinite(min_l_full):
        res["mae_full_window"] = float(min_l_full / e_tr_o - 1.0)

    if resolved:
        return _done(entry_sidx, target_end_sidx)
    if pre_res_gap:
        res["tb_status"] = STATUS_GAP_WINDOW
        return _done(entry_sidx, target_end_sidx)
    if pre_res_bad:
        res["tb_status"] = STATUS_BAD_FUTURE
        return _done(entry_sidx, target_end_sidx)

    if max_data_sidx < target_end_sidx:
        res["tb_status"] = "open"
        return _done(entry_sidx, target_end_sidx)

    internal_gap = (
        (len(w_sidx) > 1 and bool((np.diff(w_sidx) > eff_max_gap).any()))
        or ((int(w_sidx[0]) - entry_sidx) > eff_max_gap)
        or ((target_end_sidx - int(w_sidx[-1])) > eff_max_gap)
    )
    if internal_gap:
        res["tb_status"] = STATUS_GAP_WINDOW
    elif bad_bar_seen:
        res["tb_status"] = STATUS_BAD_FUTURE
    elif len(w_sidx) < horizon:
        res["tb_status"] = STATUS_INCOMPLETE
    else:
        res["tb_status"] = "complete_timeout"
        res["tb_exit_date"] = w_dates[-1]
        res["tb_exit_ret"] = float(w_c[-1] / e_tr_o - 1.0)
        res["tb_holding_sessions"] = horizon
    return _done(entry_sidx, target_end_sidx)


def _evaluate_ledger_row_chandelier(
    row: dict,
    stock_bars: pd.DataFrame | None,
    date_to_sidx: dict[date, int],
    max_data_date: date,
    *,
    max_entry_session_gap: int = 1,
    sidx_to_date: dict[int, date] | None = None,
    missing_audit_sink: list[dict] | None = None,
) -> dict:
    """Backfill forward outcomes using the exact v4 daily-OHLC-honest Ratchet/Chandelier state machine."""
    full_stock_bars = stock_bars
    stock_bars = _filter_sim_bars(full_stock_bars)

    sig_date = pd.Timestamp(row["signal_date"]).date()
    sig_sidx = date_to_sidx.get(sig_date)
    horizon = int(row["horizon"]) if pd.notna(row.get("horizon")) else 30
    initial_sl = float(row["stop_loss"]) if pd.notna(row.get("stop_loss")) else -0.15
    ratchet_arm = float(row["ratchet_arm"]) if pd.notna(row.get("ratchet_arm")) else 0.20
    ratchet_lock = float(row["ratchet_lock"]) if pd.notna(row.get("ratchet_lock")) else 0.05
    trail_arm = float(row["trail_arm"]) if pd.notna(row.get("trail_arm")) else 0.30
    trail_pct = float(row["trail_pct"]) if pd.notna(row.get("trail_pct")) else 0.12
    row_gap = row.get("entry_max_gap")
    eff_max_gap = int(float(row_gap)) if (row_gap is not None and pd.notna(row_gap)) else int(max_entry_session_gap)
    eff_max_gap = max(1, eff_max_gap)
    tr_close_sig_fallback = float(row["tr_close_sig"]) if pd.notna(row.get("tr_close_sig")) else np.nan
    max_data_sidx = date_to_sidx.get(max_data_date, -1)

    res = {
        "exit_mode": "ratchet_chandelier",
        "ratchet_arm": ratchet_arm,
        "ratchet_lock": ratchet_lock,
        "trail_arm": trail_arm,
        "trail_pct": trail_pct,
        "entry_max_gap": eff_max_gap,
        "entry_date": None,
        "entry_raw_open": np.nan,
        "entry_tr_open": np.nan,
        "entry_gap_pct": np.nan,
        "entry_gap_bucket": "",
        "entry_gap_warn_5pct": np.nan,
        "entry_status": "pending_next_session",
        "entry_timing": "pending",
        "elapsed_sessions": 0,
        "ret_3d_fwd": np.nan,
        "ret_5d_fwd": np.nan,
        "ret_10d_fwd": np.nan,
        "ret_20d_fwd": np.nan,
        "ret_30d_fwd": np.nan,
        "latest_date": None,
        "latest_ret": np.nan,
        "mfe_so_far": np.nan,
        "mae_so_far": np.nan,
        "upper_hit_any_so_far": False,
        "mfe_until_exit": np.nan,
        "mae_until_exit": np.nan,
        "mfe_full_window": np.nan,
        "mae_full_window": np.nan,
        "upper_hit_any_full_window": False,
        "full_window_status": "not_evaluated",
        "exit_day_path_ambiguous": False,
        "chandelier_reason": "pending_entry",
        "tb_status": "pending_entry",
        "tb_exit_date": None,
        "tb_exit_ret": np.nan,
        "exit_price": np.nan,
        "tb_holding_sessions": np.nan,
    }

    def _done(e_sidx: int | None = None, t_end: int | None = None) -> dict:
        return _attach_missing_audit(
            res, row, full_stock_bars, date_to_sidx,
            sig_sidx=sig_sidx, entry_sidx=e_sidx, target_end_sidx=t_end,
            max_data_sidx=max_data_sidx, exit_mode="ratchet_chandelier",
            sidx_to_date=sidx_to_date, missing_audit_sink=missing_audit_sink,
        )

    if sig_sidx is None or stock_bars is None or stock_bars.empty:
        return _done()

    sidxs = stock_bars["session_index"].to_numpy(dtype="int64")
    after_pos = int(np.searchsorted(sidxs, sig_sidx, side="right"))
    if after_pos >= len(sidxs):
        return _done()

    sig_pos = int(np.searchsorted(sidxs, sig_sidx, side="left"))
    tr_close_sig = tr_close_sig_fallback
    if sig_pos < len(sidxs) and int(sidxs[sig_pos]) == sig_sidx:
        sb_c = stock_bars.iloc[sig_pos]["tr_close"]
        if pd.notna(sb_c) and np.isfinite(float(sb_c)) and float(sb_c) > 0:
            tr_close_sig = float(sb_c)

    entry_sidx = int(sidxs[after_pos])
    entry_gap = entry_sidx - sig_sidx
    if entry_gap > eff_max_gap:
        res["entry_status"] = STATUS_GAP_ENTRY
        res["entry_timing"] = "gap_entry"
        res["chandelier_reason"] = "gap_entry"
        res["tb_status"] = STATUS_GAP_ENTRY
        return _done()

    e_bar = stock_bars.iloc[after_pos]
    e_raw_o = float(e_bar["raw_open"]) if pd.notna(e_bar["raw_open"]) else np.nan
    e_raw_v = float(e_bar["raw_volume"]) if pd.notna(e_bar["raw_volume"]) else np.nan
    e_tr_o = float(e_bar["tr_open"]) if pd.notna(e_bar["tr_open"]) else np.nan
    e_tr_h = float(e_bar["tr_high"]) if pd.notna(e_bar["tr_high"]) else np.nan
    e_tr_l = float(e_bar["tr_low"]) if pd.notna(e_bar["tr_low"]) else np.nan
    e_tr_c = float(e_bar["tr_close"]) if pd.notna(e_bar["tr_close"]) else np.nan
    res["entry_date"] = e_bar["trade_date"]
    res["entry_raw_open"] = e_raw_o
    res["entry_tr_open"] = e_tr_o
    if not (_bar_is_valid(e_tr_o, e_tr_h, e_tr_l, e_tr_c) and np.isfinite(e_raw_v) and e_raw_v > 0):
        res["entry_status"] = STATUS_BAD_ENTRY
        res["entry_timing"] = "invalid_entry_data"
        res["chandelier_reason"] = "invalid_entry_data"
        res["tb_status"] = STATUS_BAD_ENTRY
        return _done()

    res["entry_status"] = "entered"
    res["entry_timing"] = "next_session_entry" if entry_gap == 1 else "delayed_resume_entry"
    if np.isfinite(tr_close_sig) and tr_close_sig > 0:
        gap_val = float(e_tr_o / tr_close_sig - 1.0)
        res["entry_gap_pct"] = gap_val
        res["entry_gap_bucket"], res["entry_gap_warn_5pct"] = _classify_entry_gap(gap_val)

    target_end_sidx = entry_sidx + horizon - 1
    end_pos = int(np.searchsorted(sidxs, target_end_sidx, side="right"))
    win = stock_bars.iloc[after_pos:end_pos]
    if win.empty:
        return _done(entry_sidx, target_end_sidx)

    w_sidx = win["session_index"].to_numpy(dtype="int64")
    w_dates = win["trade_date"].tolist()
    w_o = win["tr_open"].to_numpy(dtype="float64")
    w_h = win["tr_high"].to_numpy(dtype="float64")
    w_l = win["tr_low"].to_numpy(dtype="float64")
    w_c = win["tr_close"].to_numpy(dtype="float64")
    w_v = win["raw_volume"].to_numpy(dtype="float64")

    res["elapsed_sessions"] = int(min(max_data_sidx, target_end_sidx) - entry_sidx + 1) if max_data_sidx >= entry_sidx else 0

    contig_prefix_len = 0
    for j in range(len(w_sidx)):
        prev_sj = entry_sidx if j == 0 else int(w_sidx[j - 1])
        if (int(w_sidx[j]) - prev_sj) > 1:
            break
        if not (_bar_is_valid(w_o[j], w_h[j], w_l[j], w_c[j]) and np.isfinite(w_v[j]) and w_v[j] > 0.0):
            break
        contig_prefix_len += 1
    if contig_prefix_len > 0:
        last_j = contig_prefix_len - 1
        res["latest_date"] = w_dates[last_j]
        res["latest_ret"] = float(w_c[last_j] / e_tr_o - 1.0)
        sidx_pos_map = {int(s): i for i, s in enumerate(w_sidx[:contig_prefix_len])}
        for k_days, col in ((3, "ret_3d_fwd"), (5, "ret_5d_fwd"), (10, "ret_10d_fwd"), (20, "ret_20d_fwd"), (30, "ret_30d_fwd")):
            if k_days <= horizon:
                p = sidx_pos_map.get(entry_sidx + k_days - 1)
                if p is not None and np.isfinite(w_c[p]) and w_c[p] > 0:
                    res[col] = float(w_c[p] / e_tr_o - 1.0)

    # Single-source-of-truth execution kernel shared with ml_alpha.compute_ratchet_chandelier_exits().
    p_res = simulate_ratchet_chandelier_path(
        entry_open=e_tr_o,
        entry_sidx=entry_sidx,
        horizon=horizon,
        w_sidx=w_sidx,
        w_dates=w_dates,
        w_o=w_o,
        w_h=w_h,
        w_l=w_l,
        w_c=w_c,
        w_v=w_v,
        max_data_sidx=max_data_sidx,
        initial_sl=initial_sl,
        ratchet_arm=ratchet_arm,
        ratchet_lock=ratchet_lock,
        trail_arm=trail_arm,
        trail_pct=trail_pct,
        forward_open_mode=True,
    )
    res["full_window_status"] = p_res["full_window_status"]
    res["upper_hit_any_so_far"] = bool(p_res["upper_hit_any_until"])
    res["upper_hit_any_full_window"] = bool(p_res["upper_hit_any_full"])
    res["mfe_until_exit"] = p_res["mfe_until_exit"]
    res["mae_until_exit"] = p_res["mae_until_exit"]
    res["mfe_so_far"] = p_res["mfe_until_exit"]
    res["mae_so_far"] = p_res["mae_until_exit"]
    res["mfe_full_window"] = p_res["mfe_full_horizon"]
    res["mae_full_window"] = p_res["mae_full_horizon"]
    res["chandelier_reason"] = p_res["exit_reason"]

    rsn = p_res["exit_reason"]
    if p_res["resolved"]:
        if rsn in ("chandelier_stop", "chandelier_gap"):
            res["tb_status"] = "complete_chandelier_exit"
        elif rsn in ("ratchet_stop", "ratchet_gap"):
            res["tb_status"] = "complete_ratchet_exit"
        elif rsn in ("initial_stop", "stop_gap"):
            res["tb_status"] = "complete_initial_stop"
        else:
            res["tb_status"] = "complete_timeout"
        res["tb_exit_date"] = p_res["exit_date"]
        res["exit_price"] = p_res["exit_price"]
        res["tb_exit_ret"] = p_res["gross_return"]
        res["tb_holding_sessions"] = p_res["holding_sessions"]
        return _done(entry_sidx, target_end_sidx)

    lbl_st = p_res["label_status"]
    if lbl_st == STATUS_GAP_WINDOW:
        res["tb_status"] = STATUS_GAP_WINDOW
    elif lbl_st in ("bad_future_bar", STATUS_BAD_FUTURE):
        res["tb_status"] = STATUS_BAD_FUTURE
    elif lbl_st == "open":
        res["tb_status"] = "open"
    else:
        res["tb_status"] = STATUS_INCOMPLETE
    return _done(entry_sidx, target_end_sidx)


def _infer_slice_exit_mode(df: pd.DataFrame) -> str:
    if df.empty or "exit_mode" not in df.columns:
        return "fixed_tb"
    modes = {
        str(x).strip()
        for x in df["exit_mode"].dropna().tolist()
        if str(x).strip() and str(x).strip() != "nan"
    }
    if not modes:
        return "fixed_tb"
    return next(iter(modes)) if len(modes) == 1 else "mixed"


def _summarize_paper_ledger(ledger: pd.DataFrame, rules: tuple[str, ...]) -> pd.DataFrame:
    if ledger.empty:
        return pd.DataFrame()
    has_fresh_rules = "fresh_rules" in ledger.columns
    has_mode = "record_mode" in ledger.columns
    has_exit_mode = "exit_mode" in ledger.columns
    is_cd_all = ledger["in_cooldown_10s"].map(_parse_bool)
    fresh_all = ledger[~is_cd_all]
    slices: list[tuple[str, pd.DataFrame]] = [
        ("ALL_TRACKED_FRESH", fresh_all),
        ("ALL_TRACKED_INCL_COOLDOWN", ledger),
    ]
    modes = ledger["record_mode"].fillna("live_recorded").astype(str) if has_mode else pd.Series(["live_recorded"] * len(ledger), index=ledger.index)
    if has_mode:
        live_df = ledger[modes == "live_recorded"]
        replay_df = ledger[modes == "seeded_replay"]
        slices.extend([
            ("LIVE_RECORDED_FRESH", live_df[~live_df["in_cooldown_10s"].map(_parse_bool)] if not live_df.empty else live_df),
            ("LIVE_RECORDED_INCL_COOLDOWN", live_df),
            ("SEEDED_REPLAY_FRESH", replay_df[~replay_df["in_cooldown_10s"].map(_parse_bool)] if not replay_df.empty else replay_df),
            ("SEEDED_REPLAY_INCL_COOLDOWN", replay_df),
        ])
    if has_exit_mode:
        em = ledger["exit_mode"].fillna("fixed_tb").astype(str)
        rt = ledger["rules_triggered"].fillna("").astype(str)
        is_ch_rule = rt.apply(lambda s: any(p in s.split("|") for p in ML_CH_RULES))
        is_tb_rule = rt.apply(lambda s: any(p in s.split("|") for p in ML_TB_RULES))
        is_legacy_rule = rt.apply(lambda s: any(p in s.split("|") for p in ML_LEGACY_RULES))

        ch_live = ledger[(em == "ratchet_chandelier") & is_ch_rule & (modes == "live_recorded")]
        ch_replay = ledger[(em == "ratchet_chandelier") & is_ch_rule & (modes == "seeded_replay")]
        # Mutually exclusive classification: legacy ML_* rows stay solely in ML_LEGACY_FIXED_TB_*.
        tb_live = ledger[(em != "ratchet_chandelier") & is_tb_rule & (~is_legacy_rule) & (modes == "live_recorded")]
        tb_replay = ledger[(em != "ratchet_chandelier") & is_tb_rule & (~is_legacy_rule) & (modes == "seeded_replay")]
        leg_live = ledger[(em != "ratchet_chandelier") & is_legacy_rule & (modes == "live_recorded")]
        leg_replay = ledger[(em != "ratchet_chandelier") & is_legacy_rule & (modes == "seeded_replay")]

        if not ch_live.empty:
            slices.append(("ML_CH_LIVE_FORWARD", ch_live[~ch_live["in_cooldown_10s"].map(_parse_bool)]))
            slices.append(("ML_CH_LIVE_ALL", ch_live))
        if not ch_replay.empty:
            slices.append(("ML_CH_REPLAY", ch_replay[~ch_replay["in_cooldown_10s"].map(_parse_bool)]))
        if not tb_live.empty:
            slices.append(("ML_TB_LIVE_FORWARD", tb_live[~tb_live["in_cooldown_10s"].map(_parse_bool)]))
            slices.append(("ML_TB_LIVE_ALL", tb_live))
        if not tb_replay.empty:
            slices.append(("ML_TB_REPLAY", tb_replay[~tb_replay["in_cooldown_10s"].map(_parse_bool)]))
        if not leg_live.empty:
            slices.append(("ML_LEGACY_FIXED_TB_LIVE", leg_live))
        if not leg_replay.empty:
            slices.append(("ML_LEGACY_FIXED_TB_REPLAY", leg_replay))

    # Always summarize requested deterministic rules PLUS any ML rule present in the ledger.
    all_rules_to_sum = list(dict.fromkeys([*rules, *ML_TRACKED_RULES]))
    for rn in all_rules_to_sum:
        sub = ledger[ledger["rules_triggered"].fillna("").astype(str).apply(lambda s: rn in s.split("|"))]
        if sub.empty:
            continue
        if has_fresh_rules:
            sub_fresh = sub[sub["fresh_rules"].fillna("").astype(str).apply(lambda s: rn in s.split("|"))]
        else:
            sub_fresh = sub[~sub["in_cooldown_10s"].map(_parse_bool)]
        slices.append((f"{rn}_FRESH", sub_fresh))
        slices.append((f"{rn}_INCL_COOLDOWN", sub))
        if has_mode and not sub_fresh.empty:
            sf_m = sub_fresh["record_mode"].fillna("").astype(str)
            slices.append((f"{rn}_LIVE_FRESH", sub_fresh[sf_m == "live_recorded"]))
            slices.append((f"{rn}_REPLAY_FRESH", sub_fresh[sf_m == "seeded_replay"]))

    rows: list[dict] = []
    for label, df in slices:
        if df.empty:
            continue
        tb = df["tb_status"].fillna("").astype(str)
        closed = tb.isin(CLOSED_TB_STATUSES)
        u = int(tb.isin(["complete_upper_hit", "complete_chandelier_exit", "complete_ratchet_exit"]).sum())
        dn = int(tb.isin(["complete_lower_hit", "complete_initial_stop"]).sum())
        amb = int((tb == "complete_ambiguous_same_day").sum())
        tout = int((tb == "complete_timeout").sum())
        c_n = int(closed.sum())
        cd_n = int(df["in_cooldown_10s"].map(_parse_bool).sum())
        uniq_n = int(df["stock_code"].astype(str).str.zfill(5).nunique()) if "stock_code" in df.columns else 0
        gap_s = pd.to_numeric(df["entry_gap_pct"], errors="coerce")
        exit_r = pd.to_numeric(df.loc[closed, "tb_exit_ret"], errors="coerce")
        open_r = pd.to_numeric(df.loc[tb == "open", "latest_ret"], errors="coerce")
        rows.append({
            "slice": label,
            "exit_mode": _infer_slice_exit_mode(df),
            "total_rows": int(len(df)),
            "unique_stocks": uniq_n,
            "cooldown_rows": cd_n,
            "repeat_10s_rate": float(cd_n / len(df)) if len(df) > 0 else np.nan,
            "pending_entry": int((tb == "pending_entry").sum()),
            "open_count": int((tb == "open").sum()),
            "closed_complete_count": c_n,
            "incomplete_or_gap": int(len(df) - c_n - (tb == "open").sum() - (tb == "pending_entry").sum()),
            "upper_hit_count": u,
            "lower_hit_count": dn,
            "ambiguous_count": amb,
            "timeout_count": tout,
            "closed_u_over_ul": (u / (u + dn)) if (u + dn) > 0 else np.nan,
            "closed_gross_ret_mean": float(exit_r.mean()) if exit_r.notna().any() else np.nan,
            "closed_gross_ret_median": float(exit_r.median()) if exit_r.notna().any() else np.nan,
            "open_unrealized_ret_mean": float(open_r.mean()) if open_r.notna().any() else np.nan,
            "avg_entry_gap_pct": float(gap_s.mean()) if gap_s.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def _write_paper_summary_files(
    out_df: pd.DataFrame,
    out_dir: Path,
    lpath: Path,
    target_date: date,
    dataset_version: str,
    policy_version: str,
    code_commit: str,
    added_rows: int,
    valid_rules: tuple[str, ...],
    max_entry_session_gap: int,
    now_hk: datetime | None = None,
) -> tuple[pd.DataFrame, Path, Path]:
    sum_df = _summarize_paper_ledger(out_df, valid_rules)
    sum_csv = out_dir / "paper_track_summary.csv"
    _atomic_write_csv(sum_df, sum_csv)

    def _fmt_pct(v: object, signed: bool = False) -> str:
        if v is None or pd.isna(v):
            return "—"
        return f"{float(v)*100:+.2f}%" if signed else f"{float(v)*100:.2f}%"

    row_eval_commits = (
        out_df["evaluation_code_commit"].fillna("(empty)").astype(str).value_counts().to_dict()
        if "evaluation_code_commit" in out_df.columns and not out_df.empty
        else {}
    )
    row_eval_dates = (
        out_df["evaluation_as_of_date"].fillna("(empty)").astype(str).value_counts().to_dict()
        if "evaluation_as_of_date" in out_df.columns and not out_df.empty
        else {}
    )
    eval_commit_txt = ", ".join(f"`{k}`: {v}" for k, v in sorted(row_eval_commits.items())) if row_eval_commits else "—"
    eval_date_txt = ", ".join(f"`{k}`: {v}" for k, v in sorted(row_eval_dates.items())) if row_eval_dates else "—"

    from ..calendar import check_bundle_freshness

    fresh_info = check_bundle_freshness(target_date, now_hk=now_hk)
    fresh_status = str(fresh_info["status"])
    stale_warning = ""
    if fresh_status == "stale":
        stale_warning = f"- ⚠️ **数据时点滞后警告（stale）**：{fresh_info['message']}"
    elif fresh_status == "unverified":
        stale_warning = f"- ⚠️ **数据时点无法验证（unverified）**：{fresh_info['message']}"

    gap_warn_n = (
        int(out_df["entry_gap_warn_5pct"].map(lambda v: _parse_bool(v) if pd.notna(v) else False).sum())
        if "entry_gap_warn_5pct" in out_df.columns and not out_df.empty
        else 0
    )
    m_raw = int(pd.to_numeric(out_df.get("raw_missing_sessions"), errors="coerce").fillna(0).sum()) if "raw_missing_sessions" in out_df.columns and not out_df.empty else 0
    m_tr = int(pd.to_numeric(out_df.get("tr_verified_missing_sessions"), errors="coerce").fillna(0).sum()) if "tr_verified_missing_sessions" in out_df.columns and not out_df.empty else 0
    m_both = int(pd.to_numeric(out_df.get("both_missing_sessions"), errors="coerce").fillna(0).sum()) if "both_missing_sessions" in out_df.columns and not out_df.empty else 0
    m_inv = int(pd.to_numeric(out_df.get("both_present_invalid_sessions"), errors="coerce").fillna(0).sum()) if "both_present_invalid_sessions" in out_df.columns and not out_df.empty else 0

    gap_desc = "严格 T+1 开盘入场" if int(max_entry_session_gap) == 1 else f"信号后最多容许 {int(max_entry_session_gap)} 个 XHKG 交易日延迟开盘入场"
    md_lines = [
        f"# 模拟盘前向跟踪台账汇总（截至 `{target_date}`）",
        "",
        f"- 台账文件：`{lpath.name}` | 总记录：**{len(out_df):,}** | 本次新增：**{added_rows:,}** | 当前数据包：`{dataset_version}` (`{policy_version}` / `{code_commit}`)",
        f"- 行级实际评估版本分布：{eval_commit_txt} | 行级评估数据日期分布：{eval_date_txt} | 数据新鲜度：`{fresh_status}`",
    ]
    if stale_warning:
        md_lines.append(stale_warning)
    md_lines.extend([
        f"- 口径说明：{gap_desc}（可按每行 `entry_max_gap` 覆盖），纯毛收益（不含佣金/印花税/滑点），开盘跳空穿障按实际开盘价结算。",
        f"- 开盘跳空标注（仅诊断，不硬拦截）：`entry_gap_warn_5pct=True`（高开 > +5%）共 **{gap_warn_n}** 条；详见台账 `entry_gap_pct` / `entry_gap_bucket`。",
        f"- 数据缺失五态拆分（累计交易日次，明细见 `paper_track_missing_data_audit.csv`）：`raw_missing={m_raw}` | `tr_verified_missing={m_tr}` | `both_missing={m_both}` | `both_present_invalid={m_inv}`（**注意：`raw_missing` / `tr_verified_missing` 仅说明数据产品哪一侧缺行，不等同确认停牌或供应商漏数**）。",
        "- 双轨 ML 前向产品：`ML_CH_LIVE_FORWARD`（`exit_mode=ratchet_chandelier`，与 `ml_alpha` 共用 `exits.py::simulate_ratchet_chandelier_path` 状态机）；`ML_TB_LIVE_FORWARD`（`exit_mode=fixed_tb`，30日 +30%/-15% 固定障碍对照）；`seeded_replay` 与 legacy `ML_*` 均独立分列，绝不混入前向汇总。",
        "- 平行退出规则：`G`/`I5`/`F` 默认 `20日 +30%/-15%`；`TOUCH_10D_P15_VR5_P3` 为 `10日 +15%/-15%`；`TOUCH_15D_P15_VR4_P4` 为 `15日 +15%/-15%`；`TOUCH_15D_P30_VR5_P4` 为 `15日 +30%/-15%`；`G_DUAL_RV6_H30_P50_S20` 与 `MC_2M_BRK10_P4_H30_P50_S20` 为 `30日 +50%/-20%`。**比较表现请看各规则独立行，不要混看 `ALL_TRACKED`。**",
        "- 指标提示：`u/(u+l)` 在固定障碍下为上下障碍条件比，在移动止盈下为（锁定止盈/移动止盈退出）占（非超时退出）比例；判断总体期望请优先看**完结毛均**。",
        "- 验证提示：`seeded_replay` 为历史回放预热，仅用于校验口径一致性，不能视为前向跟踪；真正前向验证只看 `live_recorded`。",
        "- 冷却规则：所有确定性规则与每条 `ML_CH_*` / `ML_TB_*` 规则均分别维护独立 10 个 XHKG 交易日因果冷却状态（`fresh_rules` / `in_cooldown_10s`），同时披露 `unique_stocks` 与 `repeat_10s_rate`。",
        "",
        "| 分组 | 退出模式 | 总数 | 唯一股票 | 10日重复率 | 待入场 | 持仓中 | 已完结 | 止盈/锁定 | 止损 | 超时 | u/(u+l)条件比 | 完结毛均 | 完结中位 | 在仓浮盈 | 平均开盘跳空 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for _, sr in sum_df.iterrows():
        md_lines.append(
            f"| `{sr['slice']}` | `{sr.get('exit_mode', 'fixed_tb')}` | {int(sr['total_rows'])} | {int(sr.get('unique_stocks', 0))} | {_fmt_pct(sr.get('repeat_10s_rate'))} "
            f"| {int(sr['pending_entry'])} | {int(sr['open_count'])} "
            f"| {int(sr['closed_complete_count'])} | {int(sr['upper_hit_count'])} | {int(sr['lower_hit_count'])} "
            f"| {int(sr['timeout_count'])} | {_fmt_pct(sr['closed_u_over_ul'])} "
            f"| {_fmt_pct(sr['closed_gross_ret_mean'], True)} | {_fmt_pct(sr['closed_gross_ret_median'], True)} "
            f"| {_fmt_pct(sr['open_unrealized_ret_mean'], True)} | {_fmt_pct(sr['avg_entry_gap_pct'], True)} |"
        )
    sum_md = out_dir / "paper_track_summary.md"
    sum_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return sum_df, sum_csv, sum_md


def update_paper_track(
    bundle_dir: str | Path,
    *,
    ledger_path: str | Path = "reports/daily_monitor/paper_track_ledger.csv",
    as_of: date | None = None,
    backfill_sessions: int = 0,
    lookback_calendar_days: int = 200,
    rules: tuple[str, ...] = DEFAULT_TRACKED_RULES,
    profit_take: float = 0.30,
    stop_loss: float = -0.15,
    horizon: int = 20,
    cooldown_sessions: int = 10,
    max_entry_session_gap: int = 1,
    record_mode: str = "live_recorded",
    _precomputed_panel: pd.DataFrame | None = None,
) -> dict:
    """Append daily candidates to an idempotent CSV ledger and backfill forward outcomes."""
    bdir, manifest = validate_bundle_dir(bundle_dir)
    lpath = Path(ledger_path)
    out_dir = lpath.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_max = _bundle_max_date(bdir)
    target_date = min(as_of, bundle_max) if as_of is not None else bundle_max
    dataset_version = bdir.name
    policy_version = str(manifest.get("policy_version") or "unknown")
    code_commit = _current_git_commit()
    calc_ts = datetime.now(timezone.utc).isoformat()

    cal_df = pd.read_parquet(bdir / "trading_calendar.parquet")
    cal_df = cal_df[cal_df["exchange"] == "XHKG"].sort_values("session_index")
    cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
    date_to_sidx = dict(zip(cal_df["trade_date"], cal_df["session_index"].astype(int)))

    valid_rules = tuple(r for r in rules if r in ALL_RULE_COLS)
    if not valid_rules:
        raise ValueError(f"No valid rule names in {rules}; expected subset of {ALL_RULE_COLS}")

    if _precomputed_panel is not None and backfill_sessions <= 0:
        panel = _precomputed_panel
    else:
        extra_cal = int(backfill_sessions * 1.8) + 180 if backfill_sessions > 0 else lookback_calendar_days
        min_td = target_date - timedelta(days=max(lookback_calendar_days, extra_cal))
        panel, _ = _compute_tail_panel(bdir, target_date=target_date, min_trade_date=min_td)

    if lpath.exists() and lpath.stat().st_size > 0:
        existing = pd.read_csv(lpath, dtype={"stock_code": str})
        existing["signal_date"] = pd.to_datetime(existing["signal_date"]).dt.date
        existing["stock_code"] = existing["stock_code"].astype(str).str.zfill(5)
    else:
        existing = pd.DataFrame(columns=list(LEDGER_COLUMNS))

    def _row_exit_key(rec_like: dict) -> tuple[int, float, float]:
        h_val = rec_like.get("horizon")
        pt_val = rec_like.get("profit_take")
        sl_val = rec_like.get("stop_loss")
        eff_h = int(float(h_val)) if pd.notna(h_val) else int(horizon)
        eff_pt = round(float(pt_val), 4) if pd.notna(pt_val) else round(float(profit_take), 4)
        eff_sl = round(float(sl_val), 4) if pd.notna(sl_val) else round(float(stop_loss), 4)
        return (eff_h, eff_pt, eff_sl)

    # Build lookup of existing fixed_tb row indices preserving live_recorded & ratchet_chandelier rows separately.
    existing_idx_by_key: dict[tuple[date, str, int, float, float], int] = {}
    if not existing.empty:
        for e_pos, er in existing.iterrows():
            em_v = str(er.get("exit_mode") or "fixed_tb").strip()
            if em_v == "ratchet_chandelier":
                continue
            eh, ept, esl = _row_exit_key(er)
            existing_idx_by_key[(er["signal_date"], er["stock_code"], eh, ept, esl)] = int(e_pos)

    # Track ALL historical fresh signal sidxs per (rule, stock_code) so backfill checks strictly prior sidx < s_i!
    import bisect

    fresh_sidx_by_rule: dict[str, dict[str, list[int]]] = {rn: {} for rn in valid_rules}
    if not existing.empty:
        has_fr_col = "fresh_rules" in existing.columns
        for _, er in existing.sort_values(["stock_code", "signal_date"]).iterrows():
            sd = er["signal_date"]
            sc = er["stock_code"]
            s_i = date_to_sidx.get(sd)
            if s_i is None:
                continue
            if has_fr_col:
                fr_raw = er.get("fresh_rules")
                fr_set = {x for x in str(fr_raw).split("|") if x} if pd.notna(fr_raw) else set()
            elif not _parse_bool(er.get("in_cooldown_10s", False)):
                trig_raw = er.get("rules_triggered")
                fr_set = {x for x in str(trig_raw).split("|") if x} if pd.notna(trig_raw) else set()
            else:
                fr_set = set()
            for rn in fr_set:
                lst = fresh_sidx_by_rule.setdefault(rn, {}).setdefault(sc, [])
                if not lst or s_i > lst[-1]:
                    lst.append(s_i)
                elif s_i not in lst:
                    bisect.insort(lst, s_i)

    def _is_fresh_causal(rn: str, sc: str, s_i: int) -> bool:
        lst = fresh_sidx_by_rule.setdefault(rn, {}).get(sc)
        if not lst:
            return True
        pos = bisect.bisect_left(lst, s_i)
        return pos == 0 or (s_i - lst[pos - 1]) >= cooldown_sessions

    def _record_fresh(rn: str, sc: str, s_i: int) -> None:
        lst = fresh_sidx_by_rule.setdefault(rn, {}).setdefault(sc, [])
        if not lst or s_i > lst[-1]:
            lst.append(s_i)
        elif s_i not in lst:
            bisect.insort(lst, s_i)

    default_profile = (int(horizon), round(float(profit_take), 4), round(float(stop_loss), 4))
    rules_by_profile: dict[tuple[int, float, float], list[str]] = {}
    for rn in valid_rules:
        prof = RULE_EXIT_PROFILES.get(rn, default_profile)
        prof_key = (int(prof[0]), round(float(prof[1]), 4), round(float(prof[2]), 4))
        rules_by_profile.setdefault(prof_key, []).append(rn)

    existing_mut = existing.copy()
    new_rows: list[dict] = []
    merged_existing_count = 0
    if not panel.empty:
        if backfill_sessions > 0:
            uniq_dates = sorted(panel["trade_date"].unique().tolist())
            target_dates = set(uniq_dates[-backfill_sessions:])
            eff_mode = "seeded_replay"
        else:
            target_dates = {panel["trade_date"].max()}
            eff_mode = record_mode

        cand_mask = np.zeros(len(panel), dtype=bool)
        for rn in valid_rules:
            cand_mask |= panel[rn].to_numpy(dtype=bool)
        sub = panel[panel["trade_date"].isin(target_dates) & cand_mask].sort_values(["stock_code", "trade_date"])

        for _, pr in sub.iterrows():
            sd = pr["trade_date"]
            sc = str(pr["stock_code"]).zfill(5)
            s_i = int(pr["session_index"])
            for (p_h, p_pt, p_sl), prof_rules in rules_by_profile.items():
                trig_list = [rn for rn in prof_rules if bool(pr[rn])]
                if not trig_list:
                    continue
                row_key = (sd, sc, p_h, p_pt, p_sl)
                if row_key in existing_idx_by_key:
                    # Merge newly added rules sharing this exit profile instead of dropping them silently.
                    e_pos = existing_idx_by_key[row_key]
                    old_trig = [x for x in str(existing_mut.at[e_pos, "rules_triggered"] or "").split("|") if x and x != "nan"]
                    added_rules = [rn for rn in trig_list if rn not in old_trig]
                    if added_rules:
                        merged_trig = old_trig + added_rules
                        old_fresh = [x for x in str(existing_mut.at[e_pos, "fresh_rules"] or "").split("|") if x and x != "nan"] if "fresh_rules" in existing_mut.columns else []
                        new_fresh = list(old_fresh)
                        for rn in added_rules:
                            if _is_fresh_causal(rn, sc, s_i):
                                new_fresh.append(rn)
                                _record_fresh(rn, sc, s_i)
                        existing_mut.at[e_pos, "rules_triggered"] = "|".join(merged_trig)
                        if "fresh_rules" in existing_mut.columns:
                            existing_mut.at[e_pos, "fresh_rules"] = "|".join(new_fresh)
                        existing_mut.at[e_pos, "in_cooldown_10s"] = len(new_fresh) == 0
                        existing_mut.at[e_pos, "hit_reason"] = format_hit_reasons(pr, merged_trig)
                        merged_existing_count += 1
                    continue
                fresh_list: list[str] = []
                for rn in trig_list:
                    if _is_fresh_causal(rn, sc, s_i):
                        fresh_list.append(rn)
                        _record_fresh(rn, sc, s_i)
                triggered = "|".join(trig_list)
                fresh_rules_str = "|".join(fresh_list)
                in_cd = len(fresh_list) == 0
                new_rows.append({
                    "signal_date": sd,
                    "stock_code": sc,
                    "board": pr.get("board"),
                    "record_mode": eff_mode,
                    "rules_triggered": triggered,
                    "fresh_rules": fresh_rules_str,
                    "in_cooldown_10s": bool(in_cd),
                    "dataset_version": dataset_version,
                    "policy_version": policy_version,
                    "code_commit": code_commit,
                    "data_as_of_date": str(target_date),
                    "calculated_at": calc_ts,
                    "ignition_rank": pr.get("ignition_rank"),
                    "ignition_rank_score": pr.get("ignition_rank_score"),
                    "raw_close_sig": pr.get("raw_close"),
                    "tr_close_sig": pr.get("tr_close"),
                    "board_lot_notional": pr.get("board_lot_notional"),
                    "amount_sig": pr.get("amount"),
                    "active_days_20": pr.get("active_days_20"),
                    "vr5_mean": pr.get("vr5_mean"),
                    "ar5_med": pr.get("ar5_med"),
                    "vr10_med": pr.get("vr10_med"),
                    "ar10_med": pr.get("ar10_med"),
                    "vr20_mean": pr.get("vr20_mean"),
                    "ar20_med": pr.get("ar20_med"),
                    "vr40_mean": pr.get("vr40_mean"),
                    "ret_5d_sig": pr.get("ret_5d"),
                    "ret_20d_sig": pr.get("ret_20d"),
                    "rv_20_prev": pr.get("rv_20_prev"),
                    "range_20_prev": pr.get("range_20_prev"),
                    "persist_amt_5d": pr.get("persist_amt_5d"),
                    "close_pos": pr.get("close_pos"),
                    "breakout_10": bool(pr.get("breakout_10", False)),
                    "breakout_40": bool(pr.get("breakout_40", False)),
                    "ca_prev_5s": bool(pr.get("ca_prev_5s", False)),
                    "is_post_resume": bool(pr.get("is_post_resume", False)),
                    "mkt_breadth_above_ma20": pr.get("mkt_breadth_above_ma20"),
                    "regime_on_dual": _parse_bool(pr.get("regime_on_dual", False)),
                    "hit_reason": format_hit_reasons(pr, trig_list),
                    "profit_take": float(p_pt),
                    "stop_loss": float(p_sl),
                    "horizon": int(p_h),
                })

    combined = pd.concat([existing_mut, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else existing_mut.copy()
    if combined.empty:
        combined = pd.DataFrame(columns=list(LEDGER_COLUMNS))
        _atomic_write_csv(combined, lpath)
        return {
            "ledger_path": str(lpath),
            "as_of": str(target_date),
            "added_rows": 0,
            "merged_rows": merged_existing_count,
            "total_rows": 0,
            "open_rows": 0,
            "closed_rows": 0,
        }

    # Build lightweight lookup only if existing rows need snapshot/hit_reason enrichment.
    panel_lookup: dict[tuple[date, str], dict] = {}
    needs_enrich = (
        not panel.empty
        and (
            "hit_reason" not in combined.columns
            or combined["hit_reason"].isna().any()
            or (combined["hit_reason"].fillna("").astype(str).str.strip() == "").any()
        )
    )
    if needs_enrich:
        enrich_cols = [
            "trade_date", "stock_code", "amount", "active_days_20",
            "vr5_mean", "ar5_med", "vr10_med", "ar10_med", "vr20_mean", "ar20_med",
            "ret_5d", "ret_20d", "rv_20_prev", "range_20_prev", "persist_amt_5d",
            "close_pos", "breakout_10", "breakout_40", "ca_prev_5s", "is_post_resume",
            "mkt_breadth_above_ma20", "regime_on_dual", "ignition_rank",
        ]
        keep_ec = [c for c in enrich_cols if c in panel.columns]
        sig_pairs = set(zip(combined["signal_date"], combined["stock_code"].astype(str).str.zfill(5)))
        sub_e = panel[panel["trade_date"].isin({d for d, _ in sig_pairs})][keep_ec]
        for er in sub_e.to_dict(orient="records"):
            key = (er["trade_date"], str(er["stock_code"]).zfill(5))
            if key in sig_pairs:
                panel_lookup[key] = er

    # Backfill realized forward outcomes across ledger rows up to target_date.
    # Protect newer rows from being regressed by a historical as_of replay!
    min_sig = min(combined["signal_date"])
    codes_needed = combined["stock_code"].astype(str).unique().tolist()
    bars_by_code, d_to_s, s_to_d, eff_max_date = _load_forward_bars(bdir, codes_needed, min_sig, target_date)

    updated_records = []
    missing_audit_events: list[dict] = []
    snap_map = (
        ("active_days_20", "active_days_20"),
        ("vr5_mean", "vr5_mean"),
        ("ar5_med", "ar5_med"),
        ("vr10_med", "vr10_med"),
        ("ar10_med", "ar10_med"),
        ("ar20_med", "ar20_med"),
        ("ret_20d_sig", "ret_20d"),
        ("breakout_10", "breakout_10"),
        ("breakout_40", "breakout_40"),
    )
    for rec in combined.to_dict(orient="records"):
        if not rec.get("hit_reason") or pd.isna(rec.get("hit_reason")) or not str(rec.get("hit_reason")).strip():
            sc_z = str(rec["stock_code"]).zfill(5)
            pr_hit = panel_lookup.get((rec["signal_date"], sc_z))
            if pr_hit is not None:
                for dst_c, src_c in snap_map:
                    if (rec.get(dst_c) is None or pd.isna(rec.get(dst_c))) and src_c in pr_hit:
                        rec[dst_c] = pr_hit[src_c]
            t_rules = [x for x in str(rec.get("rules_triggered") or "").split("|") if x]
            rec["hit_reason"] = format_hit_reasons(pr_hit if pr_hit is not None else rec, t_rules)

        prev_eval_as_of = None
        if rec.get("evaluation_as_of_date") and pd.notna(rec.get("evaluation_as_of_date")):
            try:
                prev_eval_as_of = pd.Timestamp(rec["evaluation_as_of_date"]).date()
            except (TypeError, ValueError):
                prev_eval_as_of = None
        if rec["signal_date"] > target_date or (prev_eval_as_of is not None and prev_eval_as_of > eff_max_date):
            updated_records.append(rec)
            continue

        if str(rec.get("exit_mode") or "").strip() == "ratchet_chandelier":
            fwd = _evaluate_ledger_row_chandelier(
                rec, bars_by_code.get(str(rec["stock_code"]).zfill(5)),
                d_to_s, eff_max_date, max_entry_session_gap=max_entry_session_gap,
                sidx_to_date=s_to_d, missing_audit_sink=missing_audit_events,
            )
        else:
            fwd = _evaluate_ledger_row_forward(
                rec, bars_by_code.get(str(rec["stock_code"]).zfill(5)),
                d_to_s, eff_max_date, max_entry_session_gap=max_entry_session_gap,
                sidx_to_date=s_to_d, missing_audit_sink=missing_audit_events,
            )
        rec.update(fwd)
        # Preserve original signal-time provenance; always stamp latest evaluation provenance.
        if not rec.get("dataset_version") or pd.isna(rec.get("dataset_version")):
            rec["dataset_version"] = dataset_version
        if not rec.get("policy_version") or pd.isna(rec.get("policy_version")):
            rec["policy_version"] = policy_version
        if not rec.get("code_commit") or pd.isna(rec.get("code_commit")):
            rec["code_commit"] = code_commit
        if not rec.get("data_as_of_date") or pd.isna(rec.get("data_as_of_date")):
            rec["data_as_of_date"] = str(target_date)
        rec["evaluation_dataset_version"] = dataset_version
        rec["evaluation_policy_version"] = policy_version
        rec["evaluation_code_commit"] = code_commit
        rec["evaluation_as_of_date"] = str(eff_max_date)
        rec["calculated_at"] = calc_ts
        updated_records.append(rec)

    out_df = pd.DataFrame(updated_records)
    for c in LEDGER_COLUMNS:
        if c not in out_df.columns:
            out_df[c] = np.nan
    out_df["exit_mode"] = out_df["exit_mode"].fillna("fixed_tb").astype(str)
    out_df = out_df[list(LEDGER_COLUMNS)].sort_values(
        ["signal_date", "stock_code", "horizon", "exit_mode"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    _atomic_write_csv(out_df, lpath)

    missing_audit_csv = out_dir / "paper_track_missing_data_audit.csv"
    missing_audit_df = (
        pd.DataFrame(missing_audit_events)[list(MISSING_DATA_AUDIT_COLUMNS)]
        if missing_audit_events
        else pd.DataFrame(columns=list(MISSING_DATA_AUDIT_COLUMNS))
    )
    _atomic_write_csv(missing_audit_df, missing_audit_csv)

    _, sum_csv, sum_md = _write_paper_summary_files(
        out_df, out_dir, lpath, target_date,
        dataset_version, policy_version, code_commit,
        len(new_rows), valid_rules, max_entry_session_gap,
    )

    tb_s = out_df["tb_status"].astype(str)
    return {
        "ledger_path": str(lpath),
        "summary_csv": str(sum_csv),
        "summary_md": str(sum_md),
        "missing_audit_csv": str(missing_audit_csv),
        "missing_audit_events": int(len(missing_audit_events)),
        "as_of": str(target_date),
        "added_rows": len(new_rows),
        "total_rows": int(len(out_df)),
        "open_rows": int((tb_s == "open").sum()),
        "closed_rows": int(tb_s.isin(CLOSED_TB_STATUSES).sum()),
    }


def run_daily_scan(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path = "reports/daily_monitor",
    as_of: date | None = None,
    lookback_calendar_days: int = 180,
    update_ledger: bool = False,
    ledger_path: str | Path | None = None,
    tracked_rules: tuple[str, ...] = DEFAULT_TRACKED_RULES,
    profit_take: float = 0.30,
    stop_loss: float = -0.15,
    horizon: int = 20,
    ca_proximity_sessions: int = 5,
) -> dict:
    """Fast tail-window daily candidate scan (runs in ~1–2s on full HK universe)."""
    bdir, manifest = validate_bundle_dir(bundle_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_max = _bundle_max_date(bdir)
    target_date = min(as_of, bundle_max) if as_of is not None else bundle_max
    min_td = target_date - timedelta(days=int(lookback_calendar_days))

    panel, regime_daily = _compute_tail_panel(
        bdir,
        target_date=target_date,
        min_trade_date=min_td,
        ca_proximity_sessions=ca_proximity_sessions,
    )
    if panel.empty:
        raise ValueError(f"No rows available up to {target_date} in {bdir}")

    latest_date = panel["trade_date"].max()
    latest = panel[panel["trade_date"] == latest_date].copy()
    cand_cols = (
        "TOUCH_10D_P15_VR5_P3", "TOUCH_15D_P15_VR4_P4", "TOUCH_15D_P30_VR5_P4",
        "C_PVB_20D", "D_A2I_RNG30_P2", "F_PVB_40D_CLEAN",
        "G_HYBRID_FRESH_IGNITION", "G_DUAL_RV6_H30_P50_S20", "H_SURGE_SCORE_V2_TOP20",
        "I_IGNITION_RANK_TOP5", "J_IGNITION_RANK_TOP10", "MC_2M_BRK10_P4_H30_P50_S20",
    )
    cand_any = np.zeros(len(latest), dtype=bool)
    for cc in cand_cols:
        cand_any |= latest[cc].to_numpy(dtype=bool)

    extra_mc_cols = [
        c for c in (
            "tr_close", "high_max_10_prev",
            "vr5_mean", "vr5_med", "vr10_mean", "vr10_med", "vr20_med", "vr40_med",
            "ar5_med", "ar10_med", "ar40_med",
        )
        if c in latest.columns
    ]
    from ..normalization import is_public_float_shortfall_name

    pf_map: dict[str, bool] = {}
    sec_pq = bdir / "securities.parquet"
    if sec_pq.exists():
        sec_cols_df = pd.read_parquet(sec_pq)
        for sr in sec_cols_df.to_dict(orient="records"):
            sc = str(sr.get("stock_code", "")).zfill(5)
            cur_pf = sr.get("public_float_shortfall_current")
            pf_map[sc] = bool(cur_pf) if pd.notna(cur_pf) else is_public_float_shortfall_name(sr.get("name"))
    latest["public_float_shortfall_current"] = [
        bool(pf_map.get(str(sc).zfill(5), False)) for sc in latest["stock_code"]
    ]
    keep_cols = [
        "stock_code", "trade_date", "board", "raw_close", "board_lot_notional", "amount",
        "active_days_20", "win_cov_20_status", "vr20_mean", "vr20_med", "vr40_mean", "ar20_med",
        *extra_mc_cols,
        "ret_5d", "ret_20d", "rv_20_prev", "close_pos", "breakout_10", "breakout_20", "breakout_40",
        "range_20_prev", "persist_amt_5d", "ca_prev_5s", "is_post_resume", "public_float_shortfall_current",
        "mkt_breadth_pos20", "mkt_breadth_above_ma20", "regime_ew_ma60", "regime_on_dual",
        "surge_score", "surge_rank", "score_valid_components", "score_is_complete",
        "surge_score_v2", "score_v2_is_complete",
        "ignition_rank_score", "ignition_rank", "ignition_score_is_complete",
        *ALL_RULE_COLS,
    ]
    # Deduplicate while preserving column order.
    keep_cols = list(dict.fromkeys(keep_cols))
    cands = latest.loc[cand_any, keep_cols].sort_values(
        [
            "TOUCH_10D_P15_VR5_P3", "TOUCH_15D_P15_VR4_P4", "TOUCH_15D_P30_VR5_P4",
            "G_DUAL_RV6_H30_P50_S20", "MC_2M_BRK10_P4_H30_P50_S20",
            "G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5", "F_PVB_40D_CLEAN",
            "D_A2I_RNG30_P2", "ignition_rank_score", "surge_score",
        ],
        ascending=[False] * 11,
        na_position="last",
    ).reset_index(drop=True)

    reason_rule_order = (
        "TOUCH_10D_P15_VR5_P3", "TOUCH_15D_P15_VR4_P4", "TOUCH_15D_P30_VR5_P4",
        "G_DUAL_RV6_H30_P50_S20", "MC_2M_BRK10_P4_H30_P50_S20",
        "G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5", "J_IGNITION_RANK_TOP10",
        "F_PVB_40D_CLEAN", "D_A2I_RNG30_P2", "C_PVB_20D",
    )
    cands["hit_reason"] = [
        format_hit_reasons(r, [rn for rn in reason_rule_order if bool(r.get(rn, False))])
        for r in cands.to_dict(orient="records")
    ]

    latest_csv = out_dir / "daily_scan_latest.csv"
    dated_csv = out_dir / f"daily_scan_{latest_date.isoformat()}.csv"
    _atomic_write_csv(cands, latest_csv)
    _atomic_write_csv(cands, dated_csv)

    reg_str = "n/a"
    if not regime_daily.empty:
        lr = regime_daily.iloc[-1]
        b_s = f"{lr['mkt_breadth_above_ma20']*100:.1f}%" if pd.notna(lr["mkt_breadth_above_ma20"]) else "n/a"
        reg_str = f"站上MA20宽度={b_s} | 等权趋势>MA60={bool(lr['regime_ew_ma60'])} | 双重开关(regime_on_dual)={bool(lr['regime_on_dual'])}"

    def _short_tbl(df: pd.DataFrame) -> list[str]:
        if df.empty:
            return ["_无触发标的。_"]
        lines = [
            "| 代码 | 策略 | 收盘(HKD) | 一手(HKD) | 成交额(万) | 5日量比 | 20日量比 | 5日涨跌 | 20日波动 | 振幅20 | 5日放量天 | 池内排/分 | 风险提示 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        tag_defs = (
            ("10天+15%", "TOUCH_10D_P15_VR5_P3"),
            ("15天+15%", "TOUCH_15D_P15_VR4_P4"),
            ("15天+30%", "TOUCH_15D_P30_VR5_P4"),
            ("稳健30天", "G_DUAL_RV6_H30_P50_S20"),
            ("200万30天", "MC_2M_BRK10_P4_H30_P50_S20"),
            ("主推20天", "G_HYBRID_FRESH_IGNITION"),
            ("低波Top5", "I_IGNITION_RANK_TOP5"),
            ("40日突破", "F_PVB_40D_CLEAN"),
            ("低位整理", "D_A2I_RNG30_P2"),
        )
        for _, r in df.iterrows():
            rtags = ",".join([lbl for lbl, col in tag_defs if bool(r[col])])
            warns = []
            if bool(r.get("public_float_shortfall_current", False)):
                warns.append("公众持股量不足(-PF)")
            if bool(r["ca_prev_5s"]):
                warns.append("近5日除权/公告")
            if bool(r["is_post_resume"]):
                warns.append("复牌首日")
            if pd.notna(r["ret_5d"]) and float(r["ret_5d"]) > 0.35:
                warns.append("5日涨幅>35%")
            if pd.notna(r["rv_20_prev"]) and float(r["rv_20_prev"]) >= 0.06:
                warns.append("波动率≥6%")
            def _safe_num(val: object, fmt: str) -> str:
                return fmt.format(float(val)) if pd.notna(val) else "—"

            ig_s = f"#{int(r['ignition_rank'])}/{float(r['ignition_rank_score']):.2f}" if pd.notna(r["ignition_rank"]) else "—"
            vr5_s = _safe_num(r.get("vr5_mean"), "{:.2f}x")
            lot_s = f"{float(r['board_lot_notional']):,.0f}" if pd.notna(r["board_lot_notional"]) else "—"
            amt_s = f"{float(r['amount'])/1e4:,.0f}" if pd.notna(r["amount"]) else "—"
            ret5_s = _safe_num(float(r["ret_5d"]) * 100 if pd.notna(r["ret_5d"]) else np.nan, "{:+.1f}%")
            rv20_s = _safe_num(float(r["rv_20_prev"]) * 100 if pd.notna(r["rv_20_prev"]) else np.nan, "{:.1f}%")
            rng20_s = _safe_num(float(r["range_20_prev"]) * 100 if pd.notna(r["range_20_prev"]) else np.nan, "{:.1f}%")
            p5_s = str(int(r["persist_amt_5d"])) if pd.notna(r["persist_amt_5d"]) else "—"
            lines.append(
                f"| `{r['stock_code']}` | {rtags} | {_safe_num(r['raw_close'], '{:.3f}')} | {lot_s} "
                f"| {amt_s} | {vr5_s} | {_safe_num(r['vr20_mean'], '{:.2f}x')} "
                f"| {ret5_s} | {rv20_s} | {rng20_s} | {p5_s} | {ig_s} | {','.join(warns) or '正常'} |"
            )
        return lines

    t10_15_sub = cands[cands["TOUCH_10D_P15_VR5_P3"]]
    t15_15_sub = cands[cands["TOUCH_15D_P15_VR4_P4"]]
    t15_30_sub = cands[cands["TOUCH_15D_P30_VR5_P4"]]
    g_dual_h30_sub = cands[cands["G_DUAL_RV6_H30_P50_S20"]]
    mc_2m_sub = cands[cands["MC_2M_BRK10_P4_H30_P50_S20"]]
    g_sub = cands[cands["G_HYBRID_FRESH_IGNITION"]]
    i_sub = cands[cands["I_IGNITION_RANK_TOP5"]]
    f_sub = cands[cands["F_PVB_40D_CLEAN"] & (~cands["G_HYBRID_FRESH_IGNITION"]) & (~cands["I_IGNITION_RANK_TOP5"])]

    md_lines = [
        f"# 每日收盘后全市场扫描摘要（`{latest_date}`）",
        "",
        f"- Study schema：`{STUDY_SCHEMA_VERSION}` | 数据包：`{bdir.name}` (`{manifest.get('policy_version')}`)",
        f"- 市场状态（严格因果）：{reg_str}",
        f"- 当日触发统计：`10天冲+15%={len(t10_15_sub)}` | `15天冲+15%={len(t15_15_sub)}` | `15天冲+30%={len(t15_30_sub)}` | `稳健30天={len(g_dual_h30_sub)}` | `200万30天={len(mc_2m_sub)}` | `主推20天={len(g_sub)}` | `低波Top5={len(i_sub)}` | `40日突破={int(cands['F_PVB_40D_CLEAN'].sum())}` | `全池={len(cands)}`",
        "",
        "## 短线触达：`10天冲+15%`（`TOUCH_10D_P15_VR5_P3` · 退出 `10日 +15%/-15%`）",
        "",
        *_short_tbl(t10_15_sub),
        "",
        "## 短中线触达：`15天冲+15%`（`TOUCH_15D_P15_VR4_P4` · 退出 `15日 +15%/-15%`）",
        "",
        *_short_tbl(t15_15_sub),
        "",
        "## 大波段触达：`15天冲+30%`（`TOUCH_15D_P30_VR5_P4` · 退出 `15日 +30%/-15%`）",
        "",
        *_short_tbl(t15_30_sub),
        "",
        "## 稳健长波：`稳健30天`（`G_DUAL_RV6_H30_P50_S20` · 退出 `30日 +50%/-20%`）",
        "",
        *_short_tbl(g_dual_h30_sub),
        "",
        "## 高流动对照：`200万30天`（`MC_2M_BRK10_P4_H30_P50_S20` · 退出 `30日 +50%/-20%`）",
        "",
        *_short_tbl(mc_2m_sub),
        "",
        "## 稳健主推：`主推20天`（`G_HYBRID_FRESH_IGNITION` · 退出 `20日 +30%/-15%`）",
        "",
        *_short_tbl(g_sub),
        "",
        "## 低波优选：`低波Top5`（`I_IGNITION_RANK_TOP5`）",
        "",
        *_short_tbl(i_sub),
        "",
        "## 备选：`40日突破`（未入选主推20天/低波Top5）",
        "",
        *_short_tbl(f_sub),
        "",
        "## 次日开盘前 5 条人工核查红线（仅研究监控，非投资建议）",
        "",
        "1. 排查近 5 日除权/公告与港交所披露易（供股/合股/配售/业绩雷）。",
        "2. 次日竞价相对昨收大幅高开（如 > +5%~8%）时谨慎放弃，避免破坏盈亏比。",
        "3. 核查买卖盘口一档价差与成交活跃度。",
        "4. 按每手最低金额控制单票仓位分散度；`10天+15%` / `15天+15%` / `15天+30%` 历史回撤约 `2x` 于稳健策略。",
        "5. 按对应规则预设止损与到期纪律（`10天+15%`: `10日 +15%/-15%`；`15天+15%`: `15日 +15%/-15%`；`15天+30%`: `15日 +30%/-15%`；`主推20天`: `20日 +30%/-15%`；`稳健30天`/`200万30天`: `30日 +50%/-20%`）。",
    ]
    latest_md = out_dir / "daily_scan_latest.md"
    latest_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    result = {
        "scan_date": str(latest_date),
        "latest_csv": str(latest_csv),
        "dated_csv": str(dated_csv),
        "latest_md": str(latest_md),
        "candidates_total": int(len(cands)),
        "touch_10d_p15_count": int(len(t10_15_sub)),
        "touch_15d_p15_count": int(len(t15_15_sub)),
        "touch_15d_p30_count": int(len(t15_30_sub)),
        "g_dual_h30_count": int(len(g_dual_h30_sub)),
        "mc_2m_h30_count": int(len(mc_2m_sub)),
        "g_count": int(len(g_sub)),
        "i_top5_count": int(len(i_sub)),
        "f_count": int(cands["F_PVB_40D_CLEAN"].sum()),
        "regime_summary": reg_str,
    }
    if update_ledger:
        lp = Path(ledger_path) if ledger_path is not None else (out_dir / "paper_track_ledger.csv")
        l_res = update_paper_track(
            bdir,
            ledger_path=lp,
            as_of=latest_date,
            backfill_sessions=0,
            lookback_calendar_days=lookback_calendar_days,
            rules=tracked_rules,
            profit_take=profit_take,
            stop_loss=stop_loss,
            horizon=horizon,
            _precomputed_panel=panel,
        )
        result["paper_track"] = l_res
    LOG.info("Completed fast daily scan: %s", result)
    return result


def _json_scalar(val: object) -> object:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (date, datetime)):
        return val.isoformat()
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return fv if np.isfinite(fv) else None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def evaluate_ledger_custom_params(
    bundle_dir: str | Path,
    ledger_path: str | Path,
    *,
    horizon: int,
    profit_take: float,
    stop_loss: float | None = None,
    max_entry_session_gap: int = 5,
) -> dict:
    """Re-evaluate existing ledger signals under custom (horizon, profit_take, stop_loss) without modifying CSV.

    Passing ``stop_loss=None`` disables the lower barrier (uses ``-1.0``), measuring pure touch
    probability and end-of-horizon gross return across ``horizon`` XHKG sessions.
    """
    if not (1 <= int(horizon) <= 120):
        raise ValueError("horizon must be between 1 and 120")
    if not (0.005 <= float(profit_take) <= 5.0):
        raise ValueError("profit_take must be between 0.005 (0.5%) and 5.0 (500%)")
    if stop_loss is not None and not (-0.95 <= float(stop_loss) <= -0.005):
        raise ValueError("stop_loss must be between -0.95 (-95%) and -0.005 (-0.5%), or None")

    bdir, _ = validate_bundle_dir(bundle_dir)
    lpath = Path(ledger_path)
    if not lpath.exists() or lpath.stat().st_size == 0:
        return {
            "horizon": int(horizon),
            "profit_take": float(profit_take),
            "stop_loss": float(stop_loss) if stop_loss is not None else None,
            "data_as_of": None,
            "rows": {},
        }

    led = pd.read_csv(lpath, dtype={"stock_code": str})
    if led.empty:
        return {
            "horizon": int(horizon),
            "profit_take": float(profit_take),
            "stop_loss": float(stop_loss) if stop_loss is not None else None,
            "data_as_of": None,
            "rows": {},
        }

    led["signal_date"] = pd.to_datetime(led["signal_date"]).dt.date
    led["stock_code"] = led["stock_code"].astype(str).str.zfill(5)
    min_sig = min(led["signal_date"])
    max_td = _bundle_max_date(bdir)
    codes_needed = led["stock_code"].unique().tolist()
    bars_by_code, d_to_s, _, eff_max_date = _load_forward_bars(bdir, codes_needed, min_sig, max_td)

    eff_sl = -1.0 if stop_loss is None else float(stop_loss)
    overrides: dict[str, dict] = {}
    for rec in led.to_dict(orient="records"):
        orig_h = int(float(rec["horizon"])) if pd.notna(rec.get("horizon")) else 0
        orig_pt = round(float(rec["profit_take"]), 4) if pd.notna(rec.get("profit_take")) else 0.0
        orig_sl = round(float(rec["stop_loss"]), 4) if pd.notna(rec.get("stop_loss")) else 0.0
        key = f"{rec['signal_date'].isoformat()}|{rec['stock_code']}|{orig_h}|{orig_pt:.4f}|{orig_sl:.4f}"
        sim_row = {
            "signal_date": rec["signal_date"],
            "stock_code": rec["stock_code"],
            "tr_close_sig": rec.get("tr_close_sig"),
            "horizon": int(horizon),
            "profit_take": float(profit_take),
            "stop_loss": eff_sl,
        }
        fwd = _evaluate_ledger_row_forward(
            sim_row,
            bars_by_code.get(rec["stock_code"]),
            d_to_s,
            eff_max_date,
            max_entry_session_gap=max_entry_session_gap,
        )
        out_entry = {k: _json_scalar(v) for k, v in fwd.items()}
        out_entry["horizon"] = int(horizon)
        out_entry["profit_take"] = float(profit_take)
        out_entry["stop_loss"] = float(stop_loss) if stop_loss is not None else None
        overrides[key] = out_entry

    return {
        "horizon": int(horizon),
        "profit_take": float(profit_take),
        "stop_loss": float(stop_loss) if stop_loss is not None else None,
        "dataset_version": bdir.name,
        "data_as_of": str(eff_max_date),
        "evaluated_count": len(overrides),
        "rows": overrides,
    }


def record_ml_signals_to_ledger(
    latest_signals_df: pd.DataFrame,
    *,
    bundle_dir: str | Path,
    output_dir: str | Path = "reports/daily_monitor",
    top_k: int = 5,
    horizon: int = 30,
    profit_take: float = 0.30,
    stop_loss: float = -0.15,
    initial_sl: float | None = None,
    ratchet_arm: float = 0.20,
    ratchet_lock: float = 0.05,
    trail_arm: float = 0.30,
    trail_pct: float = 0.12,
    max_entry_session_gap: int = 1,
    include_fixed_tb: bool = True,
    refresh_summary: bool = True,
) -> int:
    """Append latest day's ML Top-K picks into ``paper_track_ledger.csv`` as ``live_recorded``.

    Writes TWO explicit, non-colliding forward tracking products:
    1. ``ML_CH_*`` (``exit_mode="ratchet_chandelier"``): exact forward validation of the
       v4 daily-OHLC-honest Ratchet + Uncapped Chandelier trailing exit strategy.
    2. ``ML_TB_*`` (``exit_mode="fixed_tb"``): fixed ``(horizon, profit_take, stop_loss)``
       barrier comparator when ``include_fixed_tb=True``.

    Idempotent on ``(signal_date, stock_code, exit_mode, horizon, profit_take, stop_loss, record_mode)``
    so ``live_recorded`` rows NEVER merge into ``seeded_replay`` rows, and Chandelier rows NEVER
    merge into Fixed-TB rows.
    """
    if latest_signals_df.empty:
        return 0
    bdir, manifest = validate_bundle_dir(bundle_dir)
    dataset_version = bdir.name
    policy_version = str(manifest.get("policy_version") or "unknown")
    code_commit = _current_git_commit()
    eff_max_date = _bundle_max_date(bdir)
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lpath = out_dir / "paper_track_ledger.csv"

    if lpath.exists() and lpath.stat().st_size > 0:
        existing = pd.read_csv(lpath, dtype={"stock_code": str})
        existing["signal_date"] = pd.to_datetime(existing["signal_date"]).dt.date
        existing["stock_code"] = existing["stock_code"].astype(str).str.zfill(5)
    else:
        existing = pd.DataFrame(columns=list(LEDGER_COLUMNS))

    for col in LEDGER_COLUMNS:
        if col not in existing.columns:
            existing[col] = np.nan
    existing["exit_mode"] = existing["exit_mode"].fillna("fixed_tb").astype(str)
    existing["record_mode"] = existing["record_mode"].fillna("live_recorded").astype(str)

    existing_idx: dict[tuple[date, str, str, int, float, float, str], int] = {}
    for idx_i, rec in existing.iterrows():
        h_v = int(float(rec["horizon"])) if pd.notna(rec.get("horizon")) else int(horizon)
        pt_v = round(float(rec["profit_take"]), 4) if pd.notna(rec.get("profit_take")) else round(float(profit_take), 4)
        sl_v = round(float(rec["stop_loss"]), 4) if pd.notna(rec.get("stop_loss")) else round(float(stop_loss), 4)
        em_v = str(rec.get("exit_mode") or "fixed_tb").strip()
        rm_v = str(rec.get("record_mode") or "live_recorded").strip()
        existing_idx[(rec["signal_date"], str(rec["stock_code"]).zfill(5), em_v, h_v, pt_v, sl_v, rm_v)] = int(idx_i)

    # Build causal per-(rule, stock_code) 10-XHKG-session fresh index strictly from live_recorded rows.
    cal_df = pd.read_parquet(bdir / "trading_calendar.parquet", columns=["exchange", "session_index", "trade_date"])
    cal_df = cal_df[cal_df["exchange"].astype(str) == "XHKG"].copy()
    cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
    date_to_sidx = {d: int(si) for d, si in zip(cal_df["trade_date"].tolist(), cal_df["session_index"].tolist())}

    work = latest_signals_df.copy()
    work["stock_code"] = work["stock_code"].astype(str).str.zfill(5)
    if "ml_alpha_score" in work.columns:
        work["_sort_sc"] = pd.to_numeric(work["ml_alpha_score"], errors="coerce")
        work = work.sort_values("_sort_sc", ascending=False, na_position="last")
    sig_d_val = pd.to_datetime(work["signal_date"].iloc[0]).date()
    sig_sidx = date_to_sidx.get(sig_d_val)
    k_n = max(1, int(top_k))

    fresh_sidx_by_rule_code: dict[tuple[str, str], list[int]] = {}
    if not existing.empty:
        live_ex = existing[existing["record_mode"] == "live_recorded"]
        for _, rec in live_ex.iterrows():
            r_sd = rec["signal_date"]
            r_si = date_to_sidx.get(r_sd)
            if r_si is None:
                continue
            r_sc = str(rec["stock_code"]).zfill(5)
            f_str = str(rec.get("fresh_rules") or "")
            for rn_f in f_str.split("|"):
                rn_c = rn_f.strip()
                if rn_c and rn_c != "nan" and rn_c in ML_TRACKED_RULES:
                    fresh_sidx_by_rule_code.setdefault((rn_c, r_sc), []).append(int(r_si))
        for k_rc in fresh_sidx_by_rule_code:
            fresh_sidx_by_rule_code[k_rc].sort()

    def _is_ml_rule_in_cooldown(rn_chk: str, sc_chk: str) -> bool:
        if sig_sidx is None:
            return False
        prev_list = fresh_sidx_by_rule_code.get((rn_chk, sc_chk))
        if not prev_list:
            return False
        pos = bisect.bisect_left(prev_list, int(sig_sidx))
        if pos <= 0:
            return False
        prev_s = prev_list[pos - 1]
        return 0 < (int(sig_sidx) - int(prev_s)) <= 10

    # Build per-backend Top-K sets across the FULL provided candidate union frame.
    base_picks: dict[str, set[str]] = {
        "ENSEMBLE": set(work.head(k_n)["stock_code"].tolist()),
    }
    col_to_tag = (
        ("rank_lightgbm", "LGBM"),
        ("rank_sklearn", "SKLEARN"),
        ("rank_numpy_linear", "LINEAR"),
    )
    for rcol, tag in col_to_tag:
        if rcol in work.columns:
            sub_r = work[pd.to_numeric(work[rcol], errors="coerce") <= k_n]
            if not sub_r.empty:
                base_picks[tag] = set(sub_r["stock_code"].tolist())

    row_by_code = {str(r["stock_code"]).zfill(5): r for r in work.to_dict("records")}
    ch_sl = float(stop_loss if initial_sl is None else initial_sl)
    p_h = int(horizon)
    p_gap = max(1, int(max_entry_session_gap))
    products: list[tuple[str, str, float, float, dict[str, float | str]]] = [
        (
            "ratchet_chandelier",
            "ML_CH_",
            round(float(profit_take), 4),
            round(ch_sl, 4),
            {
                "ratchet_arm": float(ratchet_arm),
                "ratchet_lock": float(ratchet_lock),
                "trail_arm": float(trail_arm),
                "trail_pct": float(trail_pct),
                "chandelier_reason": "pending_entry",
            },
        ),
    ]
    if include_fixed_tb:
        products.append(
            (
                "fixed_tb",
                "ML_TB_",
                round(float(profit_take), 4),
                round(float(stop_loss), 4),
                {"chandelier_reason": ""},
            )
        )

    added_or_merged = 0
    new_rows: list[dict] = []
    for exit_mode, prefix, p_pt, p_sl, extra_fields in products:
        code_to_rules: dict[str, list[str]] = {}
        for tag, codes_set in base_picks.items():
            rname = f"{prefix}{tag}_TOP5"
            for sc in sorted(codes_set):
                code_to_rules.setdefault(sc, []).append(rname)

        for sc, rlist in sorted(code_to_rules.items()):
            key = (sig_d_val, sc, exit_mode, p_h, p_pt, p_sl, "live_recorded")
            src = row_by_code.get(sc, {})
            if key in existing_idx:
                ei = existing_idx[key]
                old_t = [x for x in str(existing.at[ei, "rules_triggered"] or "").split("|") if x and x != "nan"]
                new_t = [rn for rn in rlist if rn not in old_t]
                if new_t:
                    existing.at[ei, "rules_triggered"] = "|".join(old_t + new_t)
                    old_f = [x for x in str(existing.at[ei, "fresh_rules"] or "").split("|") if x and x != "nan"]
                    new_fresh = [rn for rn in new_t if rn not in old_f and (not _is_ml_rule_in_cooldown(rn, sc))]
                    merged_f = old_f + new_fresh
                    existing.at[ei, "fresh_rules"] = "|".join(merged_f)
                    existing.at[ei, "in_cooldown_10s"] = bool(len(merged_f) == 0)
                    added_or_merged += 1
                continue

            fresh_for_row = [rn for rn in rlist if not _is_ml_rule_in_cooldown(rn, sc)]
            in_cd_row = len(fresh_for_row) == 0
            mode_lbl = "移动止盈Chandelier" if exit_mode == "ratchet_chandelier" else f"固定障碍{p_h}d+{int(p_pt*100)}%/{int(p_sl*100)}%"
            row = {col: np.nan for col in LEDGER_COLUMNS}
            row.update({
                "signal_date": sig_d_val,
                "stock_code": sc,
                "board": src.get("board"),
                "record_mode": "live_recorded",
                "rules_triggered": "|".join(rlist),
                "fresh_rules": "|".join(fresh_for_row),
                "in_cooldown_10s": bool(in_cd_row),
                "dataset_version": dataset_version,
                "policy_version": policy_version,
                "code_commit": code_commit,
                "data_as_of_date": str(eff_max_date),
                "calculated_at": now_iso,
                "evaluation_dataset_version": dataset_version,
                "evaluation_policy_version": policy_version,
                "evaluation_code_commit": code_commit,
                "evaluation_as_of_date": str(eff_max_date),
                "ignition_rank": src.get("ml_rank"),
                "ignition_rank_score": src.get("ml_alpha_score"),
                "raw_close_sig": src.get("raw_close"),
                "tr_close_sig": src.get("tr_close") if src.get("tr_close") is not None else src.get("raw_close"),
                "amount_sig": src.get("amount"),
                "vr20_mean": src.get("vr20_mean"),
                "ret_5d_sig": src.get("ret_5d"),
                "range_20_prev": src.get("range_20_prev"),
                "persist_amt_5d": src.get("persist_amt_5d"),
                "hit_reason": f"ML前瞻[{mode_lbl}]({src.get('ml_backend', 'ensemble')} #{src.get('ml_rank', '?')}, T+{p_gap}, 路由:{src.get('entry_route', '')})",
                "exit_mode": exit_mode,
                "profit_take": p_pt,
                "stop_loss": p_sl,
                "horizon": p_h,
                "entry_max_gap": p_gap,
                "entry_status": "pending_next_session",
                "tb_status": "pending_entry",
            })
            row.update(extra_fields)
            new_rows.append(row)
            added_or_merged += 1

    if new_rows:
        combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        combined = existing
    combined = combined[list(LEDGER_COLUMNS)]
    _atomic_write_csv(combined, lpath)

    if refresh_summary:
        _write_paper_summary_files(
            combined, out_dir, lpath, eff_max_date,
            dataset_version, policy_version, code_commit,
            len(new_rows), DEFAULT_TRACKED_RULES, p_gap,
        )
    return added_or_merged


MERGE_KEY_COLUMNS: tuple[str, ...] = (
    "signal_date",
    "stock_code",
    "exit_mode",
    "horizon",
    "profit_take",
    "stop_loss",
)

MERGE_IMMUTABLE_SIGNAL_FIELDS: tuple[str, ...] = (
    "signal_date",
    "stock_code",
    "exit_mode",
    "horizon",
    "profit_take",
    "stop_loss",
    "record_mode",
    "dataset_version",
    "policy_version",
    "code_commit",
    "data_as_of_date",
    "raw_close_sig",
    "tr_close_sig",
    "amount_sig",
    "active_days_20",
    "vr20_mean",
    "ret_5d_sig",
    "ret_20d_sig",
    "rv_20_prev",
    "range_20_prev",
    "persist_amt_5d",
    "close_pos",
    "breakout_10",
    "breakout_40",
    "ca_prev_5s",
    "is_post_resume",
    "mkt_breadth_above_ma20",
    "regime_on_dual",
    "entry_max_gap",
    "ratchet_arm",
    "ratchet_lock",
    "trail_arm",
    "trail_pct",
)

MERGE_FLOAT_FIELDS: frozenset[str] = frozenset({
    "profit_take", "stop_loss", "raw_close_sig", "tr_close_sig", "amount_sig",
    "active_days_20", "vr20_mean", "ret_5d_sig", "ret_20d_sig", "rv_20_prev",
    "range_20_prev", "persist_amt_5d", "close_pos", "mkt_breadth_above_ma20",
    "entry_max_gap", "ratchet_arm", "ratchet_lock", "trail_arm", "trail_pct",
    "horizon",
})

MERGE_BOOL_FIELDS: frozenset[str] = frozenset({
    "breakout_10", "breakout_40", "ca_prev_5s", "is_post_resume", "regime_on_dual",
})


VALID_LEDGER_EXIT_MODES: frozenset[str] = frozenset({"fixed_tb", "ratchet_chandelier"})


def _ledger_business_key(
    rec: dict,
    *,
    allow_default_exit_mode: bool = False,
) -> tuple[str, str, str, int, str, str]:
    from decimal import Decimal, InvalidOperation

    from ..normalization import normalize_stock_code

    sig_raw = rec.get("signal_date")
    if sig_raw is None or pd.isna(sig_raw) or not str(sig_raw).strip():
        raise ValueError("missing or blank signal_date")
    sig_ts = pd.Timestamp(sig_raw)
    if pd.isna(sig_ts):
        raise ValueError(f"invalid signal_date: {sig_raw!r}")
    sig_dt = sig_ts.date().isoformat()

    sc_raw = rec.get("stock_code")
    if sc_raw is None or pd.isna(sc_raw):
        raise ValueError(f"missing stock_code for signal_date={sig_dt}")
    code = normalize_stock_code(sc_raw)

    em_raw = rec.get("exit_mode")
    if em_raw is None or pd.isna(em_raw) or not str(em_raw).strip():
        if allow_default_exit_mode:
            em = "fixed_tb"
        else:
            raise ValueError(
                f"missing or blank exit_mode for ({sig_dt}, {code}) "
                "(pass allow_default_exit_mode=True to default to fixed_tb)"
            )
    else:
        em = str(em_raw).strip()
        if em not in VALID_LEDGER_EXIT_MODES:
            raise ValueError(
                f"unsupported exit_mode={em!r} for ({sig_dt}, {code}); "
                f"expected one of {sorted(VALID_LEDGER_EXIT_MODES)}"
            )

    def _parse_decimal(field: str) -> Decimal:
        raw = rec.get(field)
        if raw is None or pd.isna(raw) or isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"missing or invalid {field}={raw!r} for ({sig_dt}, {code}, {em})")
        if isinstance(raw, (float, np.floating)):
            fv = float(raw)
            if not np.isfinite(fv):
                raise ValueError(f"non-finite {field}={raw!r} for ({sig_dt}, {code}, {em})")
            text = f"{fv:.12g}"
        else:
            text = str(raw).strip()
        if not text:
            raise ValueError(f"blank {field} for ({sig_dt}, {code}, {em})")
        try:
            dec = Decimal(text)
        except InvalidOperation as exc:
            raise ValueError(
                f"non-numeric {field}={raw!r} for ({sig_dt}, {code}, {em})"
            ) from exc
        if not dec.is_finite():
            raise ValueError(f"non-finite {field}={raw!r} for ({sig_dt}, {code}, {em})")
        if dec == 0:
            return Decimal("0")
        return dec.normalize()

    def _fmt_dec(dec: Decimal) -> str:
        s = format(dec, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s

    h_dec = _parse_decimal("horizon")
    if h_dec != int(h_dec) or h_dec <= 0:
        raise ValueError(
            f"horizon must be a positive integer, got {rec.get('horizon')!r} for ({sig_dt}, {code}, {em})"
        )
    h_val = int(h_dec)

    pt_dec = _parse_decimal("profit_take")
    if pt_dec <= 0:
        raise ValueError(
            f"profit_take must be > 0, got {rec.get('profit_take')!r} for ({sig_dt}, {code}, {em})"
        )
    sl_dec = _parse_decimal("stop_loss")
    if not (Decimal("-1") < sl_dec < Decimal("0")):
        raise ValueError(
            f"stop_loss must satisfy -1 < stop_loss < 0, got {rec.get('stop_loss')!r} for ({sig_dt}, {code}, {em})"
        )
    return (sig_dt, code, em, h_val, _fmt_dec(pt_dec), _fmt_dec(sl_dec))


def _merge_values_equal(col: str, va: object, vb: object) -> bool:
    na_a = va is None or pd.isna(va) or (isinstance(va, str) and va.strip() == "")
    na_b = vb is None or pd.isna(vb) or (isinstance(vb, str) and vb.strip() == "")
    if na_a and na_b:
        return True
    if na_a != na_b:
        return False
    if col in MERGE_BOOL_FIELDS:
        ta = str(va).strip().lower()
        tb = str(vb).strip().lower()
        true_toks = ("true", "1", "1.0", "yes")
        false_toks = ("false", "0", "0.0", "no")
        if ta in true_toks and tb in true_toks:
            return True
        if ta in false_toks and tb in false_toks:
            return True
        return False
    if col == "stock_code":
        return str(va).zfill(5) == str(vb).zfill(5)
    if col in ("signal_date", "data_as_of_date"):
        try:
            return pd.Timestamp(va).date() == pd.Timestamp(vb).date()
        except Exception:
            return str(va).strip() == str(vb).strip()
    if col in MERGE_FLOAT_FIELDS:
        try:
            fa, fb = float(va), float(vb)
            if not np.isfinite(fa) and not np.isfinite(fb):
                return True
            return np.isfinite(fa) and np.isfinite(fb) and abs(fa - fb) <= 1e-9
        except (TypeError, ValueError):
            return False
    return str(va).strip() == str(vb).strip()


def _union_pipe_tags(va: object, vb: object) -> str:
    tokens: list[str] = []
    for raw in (va, vb):
        if raw is None or pd.isna(raw):
            continue
        for tok in str(raw).split("|"):
            t = tok.strip()
            if t:
                tokens.append(t)
    return "|".join(dict.fromkeys(tokens))


def _eval_rank_tuple(rec: dict) -> tuple[str, str]:
    ev_dt = ""
    raw_d = rec.get("evaluation_as_of_date")
    if raw_d is not None and pd.notna(raw_d) and str(raw_d).strip():
        try:
            ev_dt = pd.Timestamp(raw_d).date().isoformat()
        except Exception:
            ev_dt = str(raw_d).strip()
    calc_s = ""
    raw_c = rec.get("calculated_at")
    if raw_c is not None and pd.notna(raw_c) and str(raw_c).strip():
        try:
            ts = pd.Timestamp(raw_c)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("UTC")
            calc_s = ts.isoformat()
        except Exception:
            calc_s = str(raw_c).strip()
    return (ev_dt, calc_s)


def merge_paper_track_ledgers(
    ledger_a: str | Path,
    ledger_b: str | Path,
    output_path: str | Path,
    *,
    expected_a: int | None = None,
    expected_b: int | None = None,
    expected_overlap: int | None = None,
    expected_total: int | None = None,
    report_path: str | Path | None = None,
    dry_run: bool = False,
    allow_default_exit_mode: bool = False,
) -> dict:
    """Fail-closed merge of two paper-track CSV ledgers using the 6-column business key.

    Business key: ``(signal_date, stock_code, exit_mode, horizon, profit_take, stop_loss)``.
    Stops without modifying ``output_path`` if any read, key, count, duplicate, or
    signal-snapshot parity check fails, and always writes a JSON merge/conflict report
    on failure (defaulting to ``<output_stem>.merge_report.json`` next to ``output_path``).
    """
    pa = Path(ledger_a)
    pb = Path(ledger_b)
    out_p = Path(output_path)
    eff_report_path = (
        Path(report_path)
        if report_path is not None
        else out_p.with_name(f"{out_p.stem}.merge_report.json")
    )
    errors: list[str] = []
    conflicts: list[dict] = []

    if not pa.exists():
        errors.append(f"ledger_a not found: {pa}")
    if not pb.exists():
        errors.append(f"ledger_b not found: {pb}")

    report: dict = {
        "ledger_a": str(pa),
        "ledger_b": str(pb),
        "output_path": str(out_p),
        "report_path": str(eff_report_path),
        "dry_run": bool(dry_run),
        "allow_default_exit_mode": bool(allow_default_exit_mode),
        "passed": False,
        "errors": errors,
        "conflicts": conflicts,
        "backup_path": "",
    }

    def _write_report() -> None:
        eff_report_path.parent.mkdir(parents=True, exist_ok=True)
        eff_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _fail() -> None:
        _write_report()
        raise ValueError(f"Ledger merge aborted (fail-closed): {'; '.join(errors)}")

    if errors:
        _fail()

    try:
        df_a = pd.read_csv(pa, dtype={"stock_code": str, "profit_take": str, "stop_loss": str, "horizon": str})
    except Exception as exc:
        errors.append(f"failed to read ledger_a ({pa}): {type(exc).__name__}: {exc}")
        _fail()
    try:
        df_b = pd.read_csv(pb, dtype={"stock_code": str, "profit_take": str, "stop_loss": str, "horizon": str})
    except Exception as exc:
        errors.append(f"failed to read ledger_b ({pb}): {type(exc).__name__}: {exc}")
        _fail()

    report["rows_a"] = int(len(df_a))
    report["rows_b"] = int(len(df_b))

    if expected_a is not None and len(df_a) != int(expected_a):
        errors.append(f"rows_a={len(df_a)} != expected_a={expected_a}")
    if expected_b is not None and len(df_b) != int(expected_b):
        errors.append(f"rows_b={len(df_b)} != expected_b={expected_b}")

    def _index_df(df: pd.DataFrame, label: str) -> tuple[dict[tuple, dict], list[tuple]]:
        idx: dict[tuple, dict] = {}
        dups: list[tuple] = []
        bad_keys = 0
        for row_i, rec in enumerate(df.to_dict(orient="records")):
            try:
                k = _ledger_business_key(rec, allow_default_exit_mode=allow_default_exit_mode)
            except (TypeError, ValueError) as exc:
                bad_keys += 1
                conflicts.append({
                    "type": f"invalid_key_in_{label}",
                    "row_index": int(row_i),
                    "reason": str(exc),
                })
                continue
            if k in idx:
                dups.append(k)
            else:
                rec["signal_date"] = k[0]
                rec["stock_code"] = k[1]
                rec["exit_mode"] = k[2]
                rec["horizon"] = k[3]
                idx[k] = rec
        if bad_keys:
            errors.append(f"invalid business keys in {label}: {bad_keys}")
        if dups:
            errors.append(f"duplicate business keys in {label}: {len(dups)}")
            conflicts.extend([{"type": f"duplicate_in_{label}", "key": list(dk)} for dk in dups[:50]])
        return idx, dups

    map_a, _ = _index_df(df_a, "ledger_a")
    map_b, _ = _index_df(df_b, "ledger_b")
    if errors:
        _fail()

    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())
    overlap_keys = sorted(keys_a & keys_b)
    all_keys = sorted(keys_a | keys_b)
    report["overlap_count"] = int(len(overlap_keys))
    report["unique_total"] = int(len(all_keys))

    if expected_overlap is not None and len(overlap_keys) != int(expected_overlap):
        errors.append(f"overlap_count={len(overlap_keys)} != expected_overlap={expected_overlap}")
    if expected_total is not None and len(all_keys) != int(expected_total):
        errors.append(f"unique_total={len(all_keys)} != expected_total={expected_total}")

    merged_rows: list[dict] = []
    for k in all_keys:
        in_a = k in map_a
        in_b = k in map_b
        if in_a and not in_b:
            merged_rows.append(dict(map_a[k]))
            continue
        if in_b and not in_a:
            merged_rows.append(dict(map_b[k]))
            continue

        ra = map_a[k]
        rb = map_b[k]
        for col in MERGE_IMMUTABLE_SIGNAL_FIELDS:
            if col not in ra and col not in rb:
                continue
            va = ra.get(col)
            vb = rb.get(col)
            if not _merge_values_equal(col, va, vb):
                conflicts.append({
                    "type": "immutable_field_mismatch",
                    "key": list(k),
                    "field": col,
                    "ledger_a": None if pd.isna(va) else str(va),
                    "ledger_b": None if pd.isna(vb) else str(vb),
                })

        # Select newer evaluation_* & forward-outcome record; preserve origin signal provenance.
        rank_a = _eval_rank_tuple(ra)
        rank_b = _eval_rank_tuple(rb)
        if rank_b > rank_a:
            newer, older = rb, ra
            strict_age = True
        elif rank_a > rank_b:
            newer, older = ra, rb
            strict_age = True
        else:
            newer, older = ra, rb
            strict_age = False
        out_rec = dict(newer)
        for origin_col in ("dataset_version", "policy_version", "code_commit", "data_as_of_date"):
            ov = older.get(origin_col)
            nv = out_rec.get(origin_col)
            has_nv = nv is not None and pd.notna(nv) and str(nv).strip() != ""
            has_ov = ov is not None and pd.notna(ov) and str(ov).strip() != ""
            if has_ov and (strict_age or not has_nv):
                out_rec[origin_col] = ov
        u_rules = _union_pipe_tags(ra.get("rules_triggered"), rb.get("rules_triggered"))
        u_fresh = _union_pipe_tags(ra.get("fresh_rules"), rb.get("fresh_rules"))
        out_rec["rules_triggered"] = u_rules
        out_rec["fresh_rules"] = u_fresh
        out_rec["in_cooldown_10s"] = bool(len(u_fresh) == 0)
        merged_rows.append(out_rec)

    mismatch_n = sum(1 for c in conflicts if c.get("type") == "immutable_field_mismatch")
    if mismatch_n > 0:
        errors.append(f"immutable signal field conflicts on overlapping keys: {mismatch_n}")

    if len(merged_rows) != len(all_keys):
        errors.append(f"merged_rows={len(merged_rows)} != unique_total={len(all_keys)}")

    if errors:
        _fail()

    out_df = pd.DataFrame(merged_rows)
    for c in LEDGER_COLUMNS:
        if c not in out_df.columns:
            out_df[c] = np.nan
    out_df["exit_mode"] = out_df["exit_mode"].astype(str)
    out_df["stock_code"] = out_df["stock_code"].astype(str).str.zfill(5)
    out_df["signal_date"] = pd.to_datetime(out_df["signal_date"]).dt.date
    out_df["_sort_h"] = pd.to_numeric(out_df["horizon"], errors="raise")
    out_df["_sort_pt"] = pd.to_numeric(out_df["profit_take"], errors="raise")
    out_df["_sort_sl"] = pd.to_numeric(out_df["stop_loss"], errors="raise")
    extra_cols = [c for c in out_df.columns if c not in LEDGER_COLUMNS and not c.startswith("_sort_")]
    out_df = (
        out_df.sort_values(
            ["signal_date", "stock_code", "_sort_h", "exit_mode", "_sort_pt", "_sort_sl"],
            ascending=[False, True, True, True, True, True],
        )[[*LEDGER_COLUMNS, *extra_cols]]
        .reset_index(drop=True)
    )

    backup_path = ""
    if not dry_run:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            bp = out_p.with_name(f"{out_p.name}.bak.{stamp}")
            shutil.copy2(out_p, bp)
            backup_path = str(bp)
        _atomic_write_csv(out_df, out_p)

    report["passed"] = True
    report["backup_path"] = backup_path
    report["overlap_keys"] = [list(k) for k in overlap_keys]
    if report_path is not None or not dry_run:
        _write_report()
    return report



