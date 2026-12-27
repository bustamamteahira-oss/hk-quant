from __future__ import annotations

import json
import logging
import math
import time
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .ml_alpha import (
    _atomic_write_csv,
    _atomic_write_text,
    _enrich_ml_features,
    _event_robustness_stats,
    _mbb_mean_ci95,
    compute_ratchet_chandelier_exits,
)
from .surge_study import (
    OUTCOME_LOWER_HIT,
    build_unified_surge_features,
    compute_causal_market_regime,
    compute_vectorized_triple_barrier_and_speed,
    deduplicate_causal_mask,
    validate_bundle_dir,
)

LOG = logging.getLogger(__name__)

RULE_G_STUDY_SCHEMA_VERSION = "1.0.0"

GAP_BUCKET_ORDER: tuple[str, ...] = (
    "gap_down_lt_-5pct",
    "gap_down_-5_to_-2pct",
    "flat_-2_to_+2pct",
    "mild_up_+2_to_+5pct",
    "high_up_+5_to_+8pct",
    "extreme_up_gt_+8pct",
)

LIQ_TIERS_DISJOINT: tuple[tuple[str, float, float], ...] = (
    ("amt_1m_3m", 1_000_000.0, 3_000_000.0),
    ("amt_3m_10m", 3_000_000.0, 10_000_000.0),
    ("amt_>=10m", 10_000_000.0, math.inf),
)

LIQ_TIERS_CUMULATIVE: tuple[tuple[str, float, float], ...] = (
    ("amt_>=1m", 1_000_000.0, math.inf),
    ("amt_>=3m", 3_000_000.0, math.inf),
    ("amt_>=10m", 10_000_000.0, math.inf),
)


def _classify_gap_array(gap: np.ndarray) -> np.ndarray:
    out = np.full(len(gap), "", dtype=object)
    fin = np.isfinite(gap)
    out[fin & (gap < -0.05)] = "gap_down_lt_-5pct"
    out[fin & (gap >= -0.05) & (gap < -0.02)] = "gap_down_-5_to_-2pct"
    out[fin & (gap >= -0.02) & (gap <= 0.02)] = "flat_-2_to_+2pct"
    out[fin & (gap > 0.02) & (gap <= 0.05)] = "mild_up_+2_to_+5pct"
    out[fin & (gap > 0.05) & (gap <= 0.08)] = "high_up_+5_to_+8pct"
    out[fin & (gap > 0.08)] = "extreme_up_gt_+8pct"
    return out


def _benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values, keeping NaNs as NaN."""
    m = len(pvals)
    q_out = [float("nan")] * m
    valid = [(i, float(p)) for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    if not valid:
        return q_out
    valid.sort(key=lambda t: t[1])
    k = len(valid)
    raw_q = [min(1.0, p * k / (rank + 1)) for rank, (_, p) in enumerate(valid)]
    # Enforce monotonicity from largest to smallest rank.
    for j in range(k - 2, -1, -1):
        raw_q[j] = min(raw_q[j], raw_q[j + 1])
    for (orig_i, _), qv in zip(valid, raw_q):
        q_out[orig_i] = float(qv)
    return q_out


def _daily_paired_mbb_diff(
    dates_a: np.ndarray,
    vals_a: np.ndarray,
    dates_b: np.ndarray,
    vals_b: np.ndarray,
    *,
    block_len: int = 30,
    n_boot: int = 1000,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Compute date-aligned daily-mean difference and moving-block bootstrap 95% CI.

    Returns ``diff_mean``, ``ci95_lo``, ``ci95_hi``, ``p_two_sided``, and ``n_days``.
    """
    fa = np.isfinite(vals_a)
    fb = np.isfinite(vals_b)
    if not fa.any() or not fb.any():
        return {"diff_mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "p_two_sided": float("nan"), "n_days": 0}
    sa = pd.Series(vals_a[fa], index=dates_a[fa]).groupby(level=0).mean()
    sb = pd.Series(vals_b[fb], index=dates_b[fb]).groupby(level=0).mean()
    common = sa.index.intersection(sb.index).sort_values()
    n_d = len(common)
    if n_d < 2:
        raw_diff = float(np.nanmean(vals_a[fa]) - np.nanmean(vals_b[fb]))
        return {"diff_mean": raw_diff, "ci95_lo": float("nan"), "ci95_hi": float("nan"), "p_two_sided": float("nan"), "n_days": int(n_d)}
    diff_arr = (sa.loc[common] - sb.loc[common]).to_numpy(dtype="float64")
    obs_diff = float(np.mean(diff_arr))
    eff_b = min(int(block_len), n_d)
    if eff_b < 2 or n_d < 2 * eff_b:
        # Short span fallback: still avoid bogus zero-width CIs on tiny samples.
        return {"diff_mean": obs_diff, "ci95_lo": float("nan"), "ci95_hi": float("nan"), "p_two_sided": float("nan"), "n_days": int(n_d)}
    lo, hi = _mbb_mean_ci95(diff_arr, eff_b, int(n_boot), rng)
    # Approximate two-sided MBB p-value using centered bootstrap draws.
    n_starts = n_d - eff_b + 1
    n_blocks = (n_d + eff_b - 1) // eff_b
    centered = diff_arr - obs_diff
    boots = np.empty(int(n_boot), dtype="float64")
    for b_i in range(int(n_boot)):
        starts = rng.integers(0, n_starts, size=n_blocks)
        idx = np.concatenate([np.arange(st, st + eff_b) for st in starts])[:n_d]
        boots[b_i] = float(np.mean(centered[idx]))
    p_two = float((np.sum(np.abs(boots) >= abs(obs_diff)) + 1.0) / (int(n_boot) + 1.0))
    return {"diff_mean": obs_diff, "ci95_lo": float(lo), "ci95_hi": float(hi), "p_two_sided": p_two, "n_days": int(n_d)}


def _tier_mask(amt: np.ndarray, lo: float, hi: float) -> np.ndarray:
    fin = np.isfinite(amt)
    if math.isinf(hi):
        return fin & (amt >= lo)
    return fin & (amt >= lo) & (amt < hi)


def _matched_random_mean_dist(
    cand_mask: np.ndarray,
    pool_mask: np.ndarray,
    dates: np.ndarray,
    ret_vals: np.ndarray,
    *,
    n_seeds: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Same-day, same-pool capacity-matched random selection distribution (n_seeds)."""
    rng = np.random.default_rng(int(seed))
    valid_cand = cand_mask & np.isfinite(ret_vals)
    valid_pool = pool_mask & np.isfinite(ret_vals)
    if not valid_cand.any() or not valid_pool.any():
        return {"mean": float("nan"), "p05": float("nan"), "p95": float("nan"), "empirical_pct": float("nan"), "obs_mean": float("nan")}

    cand_counts = pd.Series(valid_cand.astype(np.int64), index=dates).groupby(level=0).sum()
    cand_counts = cand_counts[cand_counts > 0]
    pool_by_date: dict[object, np.ndarray] = {}
    pool_idx = np.flatnonzero(valid_pool)
    for idx in pool_idx:
        d = dates[idx]
        if d in cand_counts.index:
            pool_by_date.setdefault(d, []).append(ret_vals[idx])
    day_pairs = [
        (np.asarray(pool_by_date[d], dtype="float64"), int(min(cand_counts[d], len(pool_by_date[d]))))
        for d in cand_counts.index
        if d in pool_by_date and len(pool_by_date[d]) > 0
    ]
    if not day_pairs:
        return {"mean": float("nan"), "p05": float("nan"), "p95": float("nan"), "empirical_pct": float("nan"), "obs_mean": float("nan")}

    obs_mean = float(np.mean(ret_vals[valid_cand]))
    total_draw = sum(k for _, k in day_pairs)
    sim_means = np.empty(int(n_seeds), dtype="float64")
    for s_i in range(int(n_seeds)):
        tot = 0.0
        for arr, k in day_pairs:
            if k >= len(arr):
                tot += float(np.sum(arr))
            else:
                pick = rng.choice(arr, size=k, replace=False)
                tot += float(np.sum(pick))
        sim_means[s_i] = tot / total_draw

    emp_pct = float(np.mean(sim_means <= obs_mean))
    return {
        "mean": float(np.mean(sim_means)),
        "p05": float(np.percentile(sim_means, 5)),
        "p95": float(np.percentile(sim_means, 95)),
        "empirical_pct": emp_pct,
        "obs_mean": obs_mean,
    }


def _safe_num_col(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64")


def _safe_bool_col(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df[col].fillna(False).astype(bool).to_numpy()


def _summarize_event_slice(
    mask: np.ndarray,
    tb_ret: np.ndarray,
    ch_ret: np.ndarray,
    mfe_exit: np.ndarray,
    mae_exit: np.ndarray,
    mfe_full: np.ndarray,
    mae_full: np.ndarray,
    lower_hit: np.ndarray,
) -> dict[str, float]:
    sub_tb = tb_ret[mask & np.isfinite(tb_ret)]
    sub_ch = ch_ret[mask & np.isfinite(ch_ret)]
    sub_mfe_f = mfe_full[mask & np.isfinite(mfe_full)]
    sub_mae_f = mae_full[mask & np.isfinite(mae_full)]
    sub_mfe_e = mfe_exit[mask & np.isfinite(mfe_exit)]
    sub_mae_e = mae_exit[mask & np.isfinite(mae_exit)]
    sub_lo = lower_hit[mask & np.isfinite(tb_ret)]

    tb_stats = _event_robustness_stats(sub_tb) if len(sub_tb) else {"mean": float("nan"), "trim1_mean": float("nan"), "median": float("nan")}
    ch_stats = _event_robustness_stats(sub_ch) if len(sub_ch) else {"mean": float("nan"), "trim1_mean": float("nan"), "median": float("nan")}
    return {
        "n_tb": int(len(sub_tb)),
        "n_ch": int(len(sub_ch)),
        "fixed_tb_gross_mean": float(tb_stats["mean"]),
        "fixed_tb_trimmed1_mean": float(tb_stats["trim1_mean"]),
        "fixed_tb_gross_median": float(tb_stats["median"]),
        "chandelier_gross_mean": float(ch_stats["mean"]),
        "chandelier_trimmed1_mean": float(ch_stats["trim1_mean"]),
        "chandelier_gross_median": float(ch_stats["median"]),
        "touch_30_rate": float(np.mean(sub_mfe_f >= 0.30)) if len(sub_mfe_f) else float("nan"),
        "touch_50_rate": float(np.mean(sub_mfe_f >= 0.50)) if len(sub_mfe_f) else float("nan"),
        "lower_hit_rate": float(np.mean(sub_lo)) if len(sub_lo) else float("nan"),
        "mfe_until_exit_mean": float(np.mean(sub_mfe_e)) if len(sub_mfe_e) else float("nan"),
        "mae_until_exit_mean": float(np.mean(sub_mae_e)) if len(sub_mae_e) else float("nan"),
        "mfe_full_mean": float(np.mean(sub_mfe_f)) if len(sub_mfe_f) else float("nan"),
        "mae_full_mean": float(np.mean(sub_mae_f)) if len(sub_mae_f) else float("nan"),
    }


def _current_git_commit() -> str:
    import subprocess

    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=5)
        return out.decode("utf-8", errors="ignore").strip() or "unknown"
    except Exception:
        return "unknown"


def run_rule_g_study(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path = "reports/rule_g_study_latest",
    horizon: int = 30,
    fixed_pt: float = 0.30,
    fixed_sl: float = -0.15,
    initial_sl: float = -0.15,
    ratchet_arm: float = 0.20,
    ratchet_lock: float = 0.05,
    trail_arm: float = 0.30,
    trail_pct: float = 0.12,
    cooldown_sessions: int = 10,
    discovery_frac: float = 0.75,
    block_len: int = 30,
    n_boot: int = 1000,
    n_random_seeds: int = 200,
    seed: int = 42,
    progress_cb: Callable[[int, int, str], None] | None = None,
    _panel_override: pd.DataFrame | None = None,
    _sidx_to_date_override: dict[int, date] | None = None,
    _regime_override: pd.DataFrame | None = None,
) -> dict:
    """Stage A deep-dive study: Rule G condition attribution, open-gap buckets, liquidity decay, and high-liq templates.

    Strictly gross returns (no trading costs), strict T+1 open entry, causal cooldown dedup,
    Purged Discovery (Train/Val) vs Holdout (Test) separation, matched random baselines,
    date-block bootstrap 95% CIs, and Benjamini-Hochberg FDR adjustment.
    Does NOT modify any live or frozen rule.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = 8

    def _prog(step: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(step, total_steps, msg)

    if _panel_override is not None and _sidx_to_date_override is not None:
        dataset_version = Path(bundle_dir).name or "synthetic"
        policy_version = "synthetic"
        panel = _panel_override.copy()
        sidx_to_date = dict(_sidx_to_date_override)
        regime_daily = _regime_override.copy() if _regime_override is not None else pd.DataFrame()
    else:
        bdir, manifest = validate_bundle_dir(bundle_dir)
        dataset_version = bdir.name
        policy_version = str(manifest.get("policy_version") or "unknown")
        cal_df = pd.read_parquet(bdir / "trading_calendar.parquet")
        cal_df = cal_df[cal_df["exchange"] == "XHKG"].sort_values("session_index")
        cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
        sidx_to_date = dict(zip(cal_df["session_index"].astype(int), cal_df["trade_date"]))
        _prog(1, f"加载数据包并构建严格 XHKG 特征 ({dataset_version})...")
        panel = build_unified_surge_features(bdir, ca_proximity_sessions=5)
        if panel.empty:
            raise ValueError(f"Feature panel is empty for bundle {bdir}")
        panel = panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
        panel["trade_date"] = pd.to_datetime(panel["trade_date"]).dt.date
        regime_daily = compute_causal_market_regime(panel)

    _prog(2, "补充因果市场状态与流动性/资金流特征...")
    panel["trade_date"] = pd.to_datetime(panel["trade_date"]).dt.date
    if not regime_daily.empty and "trade_date" in regime_daily.columns:
        regime_daily = regime_daily.copy()
        regime_daily["trade_date"] = pd.to_datetime(regime_daily["trade_date"]).dt.date
    panel, _, _ = _enrich_ml_features(panel, regime_daily, strict_feature_schema=False)
    if not regime_daily.empty and "regime_on_dual" in regime_daily.columns:
        rmap = regime_daily.set_index("trade_date")
        panel["regime_on_dual"] = panel["trade_date"].map(rmap["regime_on_dual"]).fillna(False).astype(bool)
    elif "regime_on_dual" not in panel.columns:
        panel["regime_on_dual"] = False
    panel = panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"]).dt.date
    code_commit = _current_git_commit()

    # Compute strict T+1 Chandelier (shared exits.py kernel) & Fixed-TB (+30%/-15%) outcomes.
    _prog(3, f"计算严格 T+1 移动止盈/吊灯标签 (H={horizon})...")
    ch_res = compute_ratchet_chandelier_exits(
        panel,
        sidx_to_date,
        horizon=int(horizon),
        initial_sl=float(initial_sl),
        ratchet_arm=float(ratchet_arm),
        ratchet_lock=float(ratchet_lock),
        trail_arm=float(trail_arm),
        trail_pct=float(trail_pct),
        max_entry_session_gap=1,
        price_prefix="tr_",
    )
    _prog(4, f"计算固定三重障碍对照标签 (+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%)...")
    tb_res = compute_vectorized_triple_barrier_and_speed(
        panel,
        sidx_to_date,
        horizons=(int(horizon),),
        profit_take=float(fixed_pt),
        stop_loss=float(fixed_sl),
        max_entry_session_gap=1,
        price_prefix="tr_",
    )[int(horizon)]

    ch_ret = np.asarray(ch_res["gross_return"], dtype="float64")
    tb_ret = np.asarray(tb_res["gross_return"], dtype="float64")
    tb_outc = np.asarray(tb_res["outcome_code"], dtype="float64")
    tb_lower = np.isfinite(tb_outc) & (tb_outc == OUTCOME_LOWER_HIT)
    mfe_exit = np.asarray(ch_res["mfe_until_exit"], dtype="float64")
    mae_exit = np.asarray(ch_res["mae_until_exit"], dtype="float64")
    mfe_full = np.asarray(ch_res["mfe_full_horizon"], dtype="float64")
    mae_full = np.asarray(ch_res["mae_full_horizon"], dtype="float64")
    ch_entry_open = np.asarray(ch_res["entry_open"], dtype="float64")
    ch_end_dates = np.asarray(ch_res["full_window_end_date"], dtype=object)
    tb_end_dates = np.asarray(tb_res["window_end_date"], dtype=object)

    tr_close = _safe_num_col(panel, "tr_close")
    entry_gap_pct = np.where(
        np.isfinite(ch_entry_open) & (ch_entry_open > 0) & np.isfinite(tr_close) & (tr_close > 0),
        ch_entry_open / tr_close - 1.0,
        np.nan,
    )
    entry_gap_bucket = _classify_gap_array(entry_gap_pct)

    # Purged chronological split: Discovery (first discovery_frac) vs Holdout (last 1 - discovery_frac).
    dates = panel["trade_date"].to_numpy()
    sidx_arr = panel["session_index"].to_numpy(dtype="int64")
    codes_arr = panel["stock_code"].astype(str).to_numpy()
    uniq_dates = sorted(set(dates))
    split_pos = max(1, min(len(uniq_dates) - 1, int(round(len(uniq_dates) * float(discovery_frac)))))
    holdout_start = uniq_dates[split_pos]

    def _end_before_cutoff(end_arr: np.ndarray, cutoff: date) -> np.ndarray:
        ok = np.zeros(len(end_arr), dtype=bool)
        for i, ed in enumerate(end_arr):
            if ed is not None and not (isinstance(ed, float) and np.isnan(ed)):
                try:
                    ok[i] = (ed if isinstance(ed, date) else pd.Timestamp(ed).date()) < cutoff
                except Exception:
                    ok[i] = False
        return ok

    # Strictly purge any Discovery label whose observation window overlaps holdout_start.
    disc_mask_raw = (dates < holdout_start) & _end_before_cutoff(ch_end_dates, holdout_start) & _end_before_cutoff(tb_end_dates, holdout_start)
    hold_mask_raw = dates >= holdout_start
    split_masks: list[tuple[str, np.ndarray]] = [
        ("discovery", disc_mask_raw),
        ("holdout", hold_mask_raw),
    ]

    # Core causal feature vectors.
    amt = _safe_num_col(panel, "amount")
    raw_c = _safe_num_col(panel, "raw_close")
    act20 = _safe_num_col(panel, "active_days_20")
    vr5 = _safe_num_col(panel, "vr5_mean")
    vr10_m = _safe_num_col(panel, "vr10_med")
    vr20 = _safe_num_col(panel, "vr20_mean")
    ar20_m = _safe_num_col(panel, "ar20_med")
    cpos = _safe_num_col(panel, "close_pos")
    pers5 = _safe_num_col(panel, "persist_amt_5d")
    pers_up5 = _safe_num_col(panel, "persist_up_amt_5d")
    rng20 = _safe_num_col(panel, "range_20_prev")
    rv20 = _safe_num_col(panel, "rv_20_prev")
    ret5 = _safe_num_col(panel, "ret_5d")
    ret20 = _safe_num_col(panel, "ret_20d")
    rs20 = _safe_num_col(panel, "rs_20d")
    cmf10 = _safe_num_col(panel, "cmf_10")
    up_amt10 = _safe_num_col(panel, "up_amt_ratio_10d")
    dist120 = _safe_num_col(panel, "dist_to_120d_high")
    brk40 = _safe_bool_col(panel, "breakout_40")
    brk20 = _safe_bool_col(panel, "breakout_20") if "breakout_20" in panel.columns else (_safe_num_col(panel, "brk_20_margin") >= 0.0)
    above_ma20 = _safe_bool_col(panel, "above_ma20")
    ca_prev = _safe_bool_col(panel, "ca_prev_5s")
    post_res = _safe_bool_col(panel, "is_post_resume")
    regime_on = _safe_bool_col(panel, "regime_on_dual")
    is_gem = (panel["board"].fillna("").astype(str) == "GEM").to_numpy() if "board" in panel.columns else np.zeros(len(panel), dtype=bool)

    cond_map: dict[str, np.ndarray] = {
        "amt_ge_1m": np.isfinite(amt) & (amt >= 1_000_000.0),
        "raw_ge_010": np.isfinite(raw_c) & (raw_c >= 0.10),
        "act20_ge_10": np.isfinite(act20) & (act20 >= 10),
        "vr20_ge_2": np.isfinite(vr20) & (vr20 >= 2.0),
        "breakout_40": brk40,
        "cpos_ge_070": np.isfinite(cpos) & (cpos >= 0.70),
        "persist5_ge_3": np.isfinite(pers5) & (pers5 >= 3),
        "range20_le_040": np.isfinite(rng20) & (rng20 <= 0.40),
        "ret5_le_035": np.isfinite(ret5) & (ret5 <= 0.35),
    }
    base_liq_pool = cond_map["amt_ge_1m"] & cond_map["raw_ge_010"] & cond_map["act20_ge_10"]
    rule_g_raw = np.ones(len(panel), dtype=bool)
    for cm in cond_map.values():
        rule_g_raw &= cm

    def _dedup(m: np.ndarray) -> np.ndarray:
        if cooldown_sessions <= 0 or not m.any():
            return m
        return deduplicate_causal_mask(m, codes_arr, sidx_arr, int(cooldown_sessions))

    rule_g_dedup = _dedup(rule_g_raw)
    base_all_tradable = cond_map["raw_ge_010"] & cond_map["act20_ge_10"] & np.isfinite(amt) & (amt > 0)

    # 1. Open-gap bucket diagnostics (Decision #1 — strictly observational).
    _prog(5, "执行开盘跳空分档统计 (不硬拦截)...")
    gap_rows: list[dict] = []
    for pop_name, pop_mask in (("Rule_G", rule_g_dedup), ("Base_Liquid_Pool", base_liq_pool)):
        for sp_name, sp_mask in split_masks:
            for tier_name, lo, hi in (("all", 1_000_000.0, math.inf), *LIQ_TIERS_DISJOINT):
                sub_m = pop_mask & sp_mask & _tier_mask(amt, lo, hi)
                flat_m = sub_m & (entry_gap_bucket == "flat_-2_to_+2pct")
                for b_name in GAP_BUCKET_ORDER:
                    bm = sub_m & (entry_gap_bucket == b_name)
                    stats = _summarize_event_slice(bm, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full, tb_lower)
                    if b_name == "flat_-2_to_+2pct":
                        d_tb = {"diff_mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_two_sided": 1.0}
                        d_ch = {"diff_mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_two_sided": 1.0}
                    else:
                        d_tb = _daily_paired_mbb_diff(dates[bm], tb_ret[bm], dates[flat_m], tb_ret[flat_m], block_len=block_len, n_boot=n_boot, rng=rng)
                        d_ch = _daily_paired_mbb_diff(dates[bm], ch_ret[bm], dates[flat_m], ch_ret[flat_m], block_len=block_len, n_boot=n_boot, rng=rng)
                    gap_rows.append({
                        "population": pop_name,
                        "split": sp_name,
                        "liquidity_tier": tier_name,
                        "entry_gap_bucket": b_name,
                        "n_signals": int(bm.sum()),
                        **stats,
                        "diff_vs_flat_tb_mean": d_tb["diff_mean"],
                        "diff_vs_flat_tb_ci95_lo": d_tb["ci95_lo"],
                        "diff_vs_flat_tb_ci95_hi": d_tb["ci95_hi"],
                        "diff_vs_flat_tb_p": d_tb["p_two_sided"],
                        "diff_vs_flat_ch_mean": d_ch["diff_mean"],
                        "diff_vs_flat_ch_ci95_lo": d_ch["ci95_lo"],
                        "diff_vs_flat_ch_ci95_hi": d_ch["ci95_hi"],
                        "diff_vs_flat_ch_p": d_ch["p_two_sided"],
                    })
    gap_df = pd.DataFrame(gap_rows)

    # 2. Rule G single-condition & leave-one-out ablation.
    _prog(6, "执行 Rule G 单条件与留一法归因拆解...")
    ablation_rows: list[dict] = []
    ablation_specs: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("baseline", "RULE_G_FULL", rule_g_raw, base_liq_pool),
    ]
    for cname, cmask in cond_map.items():
        # Single condition inside base_liq_pool (or unfiltered valid stocks for base conditions themselves).
        ref_pool = base_all_tradable if cname in ("amt_ge_1m", "raw_ge_010", "act20_ge_10") else base_liq_pool
        ablation_specs.append(("single_condition", cname, ref_pool & cmask, ref_pool))
        # Leave-one-out: Rule G with this single condition dropped.
        loo_m = np.ones(len(panel), dtype=bool)
        for other_n, other_m in cond_map.items():
            if other_n != cname:
                loo_m &= other_m
        ablation_specs.append(("leave_one_out", f"minus_{cname}", loo_m, ref_pool))

    for sp_name, sp_mask in (*split_masks, ("all", np.ones(len(panel), dtype=bool))):
        full_g_sub = rule_g_dedup & sp_mask
        full_g_stats = _summarize_event_slice(full_g_sub, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full, tb_lower)
        for mode, label, raw_m, ref_p in ablation_specs:
            # Skip redundant dedup for huge baseline pools to keep runtime fast; dedup rule-level masks.
            eval_m = (_dedup(raw_m) if (mode != "single_condition" or label not in ("amt_ge_1m", "raw_ge_010", "act20_ge_10")) else raw_m) & sp_mask
            stats = _summarize_event_slice(eval_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full, tb_lower)
            ref_sub = ref_p & sp_mask
            d_tb = _daily_paired_mbb_diff(dates[eval_m], tb_ret[eval_m], dates[ref_sub], tb_ret[ref_sub], block_len=block_len, n_boot=n_boot, rng=rng)
            d_ch = _daily_paired_mbb_diff(dates[eval_m], ch_ret[eval_m], dates[ref_sub], ch_ret[ref_sub], block_len=block_len, n_boot=n_boot, rng=rng)
            ablation_rows.append({
                "split": sp_name,
                "mode": mode,
                "condition": label,
                "n_signals": int(eval_m.sum()),
                **stats,
                "delta_vs_rule_g_tb": (stats["fixed_tb_gross_mean"] - full_g_stats["fixed_tb_gross_mean"]) if label != "RULE_G_FULL" else 0.0,
                "delta_vs_rule_g_ch": (stats["chandelier_gross_mean"] - full_g_stats["chandelier_gross_mean"]) if label != "RULE_G_FULL" else 0.0,
                "excess_tb_vs_ref": d_tb["diff_mean"],
                "excess_tb_ci95_lo": d_tb["ci95_lo"],
                "excess_tb_ci95_hi": d_tb["ci95_hi"],
                "excess_tb_p": d_tb["p_two_sided"],
                "excess_ch_vs_ref": d_ch["diff_mean"],
                "excess_ch_ci95_lo": d_ch["ci95_lo"],
                "excess_ch_ci95_hi": d_ch["ci95_hi"],
                "excess_ch_p": d_ch["p_two_sided"],
            })
    ablation_df = pd.DataFrame(ablation_rows)
    if not ablation_df.empty:
        ablation_df["bh_q_value_tb"] = np.nan
        for sp_name in ablation_df["split"].unique():
            idx = ablation_df.index[(ablation_df["split"] == sp_name) & (ablation_df["mode"] != "baseline")].tolist()
            if idx:
                qvals = _benjamini_hochberg(ablation_df.loc[idx, "excess_tb_p"].tolist())
                ablation_df.loc[idx, "bh_q_value_tb"] = qvals

    # 3. Key 2-way condition interactions.
    inter_rows: list[dict] = []
    rv_calm = np.isfinite(rv20) & (rv20 < 0.06)
    interaction_defs: list[tuple[str, list[tuple[str, np.ndarray]]]] = [
        ("breakout40_x_cpos070", [
            ("both", cond_map["breakout_40"] & cond_map["cpos_ge_070"]),
            ("brk40_only", cond_map["breakout_40"] & ~cond_map["cpos_ge_070"]),
            ("cpos070_only", ~cond_map["breakout_40"] & cond_map["cpos_ge_070"]),
            ("neither", ~cond_map["breakout_40"] & ~cond_map["cpos_ge_070"]),
        ]),
        ("vr20_x_persist5", [
            ("both", cond_map["vr20_ge_2"] & cond_map["persist5_ge_3"]),
            ("vr20_only", cond_map["vr20_ge_2"] & ~cond_map["persist5_ge_3"]),
            ("persist5_only", ~cond_map["vr20_ge_2"] & cond_map["persist5_ge_3"]),
            ("neither", ~cond_map["vr20_ge_2"] & ~cond_map["persist5_ge_3"]),
        ]),
        ("persist5_x_range20", [
            ("both", cond_map["persist5_ge_3"] & cond_map["range20_le_040"]),
            ("persist5_only", cond_map["persist5_ge_3"] & ~cond_map["range20_le_040"]),
            ("range20_only", ~cond_map["persist5_ge_3"] & cond_map["range20_le_040"]),
            ("neither", ~cond_map["persist5_ge_3"] & ~cond_map["range20_le_040"]),
        ]),
        ("range20_x_ret5", [
            ("both", cond_map["range20_le_040"] & cond_map["ret5_le_035"]),
            ("range20_only", cond_map["range20_le_040"] & ~cond_map["ret5_le_035"]),
            ("ret5_only", ~cond_map["range20_le_040"] & cond_map["ret5_le_035"]),
            ("neither", ~cond_map["range20_le_040"] & ~cond_map["ret5_le_035"]),
        ]),
        ("rv20_calm_x_breakout40", [
            ("both", rv_calm & cond_map["breakout_40"]),
            ("calm_only", rv_calm & ~cond_map["breakout_40"]),
            ("brk40_only", ~rv_calm & cond_map["breakout_40"]),
            ("neither", ~rv_calm & ~cond_map["breakout_40"]),
        ]),
        ("amt_tier_x_ret5", [
            (f"{tn}_ret5_le_35", _tier_mask(amt, lo, hi) & cond_map["ret5_le_035"])
            for tn, lo, hi in LIQ_TIERS_DISJOINT
        ] + [
            (f"{tn}_ret5_gt_35", _tier_mask(amt, lo, hi) & ~cond_map["ret5_le_035"])
            for tn, lo, hi in LIQ_TIERS_DISJOINT
        ]),
        ("amt_tier_x_breakout40", [
            (f"{tn}_brk40", _tier_mask(amt, lo, hi) & cond_map["breakout_40"])
            for tn, lo, hi in LIQ_TIERS_DISJOINT
        ] + [
            (f"{tn}_no_brk40", _tier_mask(amt, lo, hi) & ~cond_map["breakout_40"])
            for tn, lo, hi in LIQ_TIERS_DISJOINT
        ]),
    ]
    for sp_name, sp_mask in split_masks:
        base_sub = base_liq_pool & sp_mask
        base_tb_mean = float(np.nanmean(tb_ret[base_sub])) if np.isfinite(tb_ret[base_sub]).any() else float("nan")
        for inter_name, cells in interaction_defs:
            for cell_name, cm in cells:
                sub_m = base_liq_pool & cm & sp_mask
                stats = _summarize_event_slice(sub_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full, tb_lower)
                inter_rows.append({
                    "split": sp_name,
                    "interaction": inter_name,
                    "cell": cell_name,
                    "n_signals": int(sub_m.sum()),
                    **stats,
                    "excess_tb_vs_base_pool": stats["fixed_tb_gross_mean"] - base_tb_mean if np.isfinite(base_tb_mean) else float("nan"),
                })
    inter_df = pd.DataFrame(inter_rows)

    # 4. Disjoint & cumulative liquidity tier decomposition with matched random baselines.
    _prog(7, "分解流动性分层衰减与同池同容量随机对照...")
    liq_rows: list[dict] = []
    for sp_name, sp_mask in split_masks:
        for band_type, defs in (("disjoint", LIQ_TIERS_DISJOINT), ("cumulative", LIQ_TIERS_CUMULATIVE)):
            for tier_name, lo, hi in defs:
                tm = _tier_mask(amt, lo, hi) & sp_mask
                pool_m = base_liq_pool & tm
                g_m = rule_g_dedup & tm
                p_stats = _summarize_event_slice(pool_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full, tb_lower)
                g_stats = _summarize_event_slice(g_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full, tb_lower)
                rm_tb = _matched_random_mean_dist(g_m, pool_m, dates, tb_ret, n_seeds=n_random_seeds, seed=seed + len(liq_rows))
                rm_ch = _matched_random_mean_dist(g_m, pool_m, dates, ch_ret, n_seeds=n_random_seeds, seed=seed + 1000 + len(liq_rows))
                d_tb = _daily_paired_mbb_diff(dates[g_m], tb_ret[g_m], dates[pool_m], tb_ret[pool_m], block_len=block_len, n_boot=n_boot, rng=rng)
                liq_rows.append({
                    "split": sp_name,
                    "band_type": band_type,
                    "liquidity_tier": tier_name,
                    "pool_n": int(pool_m.sum()),
                    "rule_g_n": int(g_m.sum()),
                    "rule_g_share_of_pool": float(g_m.sum() / pool_m.sum()) if pool_m.sum() > 0 else float("nan"),
                    "pool_tb_mean": p_stats["fixed_tb_gross_mean"],
                    "pool_ch_mean": p_stats["chandelier_gross_mean"],
                    "rule_g_tb_mean": g_stats["fixed_tb_gross_mean"],
                    "rule_g_tb_trimmed1": g_stats["fixed_tb_trimmed1_mean"],
                    "rule_g_ch_mean": g_stats["chandelier_gross_mean"],
                    "rule_g_touch_30": g_stats["touch_30_rate"],
                    "rule_g_touch_50": g_stats["touch_50_rate"],
                    "matched_rand_tb_mean": rm_tb["mean"],
                    "matched_rand_tb_p95": rm_tb["p95"],
                    "rule_g_vs_rand_tb_pct": rm_tb["empirical_pct"],
                    "matched_rand_ch_mean": rm_ch["mean"],
                    "rule_g_vs_rand_ch_pct": rm_ch["empirical_pct"],
                    "daily_excess_tb_mean": d_tb["diff_mean"],
                    "daily_excess_tb_ci95_lo": d_tb["ci95_lo"],
                    "daily_excess_tb_ci95_hi": d_tb["ci95_hi"],
                    "daily_excess_tb_p": d_tb["p_two_sided"],
                    "median_raw_close": float(np.nanmedian(raw_c[g_m])) if g_m.any() and np.isfinite(raw_c[g_m]).any() else float("nan"),
                    "median_rv20": float(np.nanmedian(rv20[g_m])) if g_m.any() and np.isfinite(rv20[g_m]).any() else float("nan"),
                    "median_range20": float(np.nanmedian(rng20[g_m])) if g_m.any() and np.isfinite(rng20[g_m]).any() else float("nan"),
                    "gem_share": float(np.mean(is_gem[g_m])) if g_m.any() else float("nan"),
                    "ca_prev_5s_share": float(np.mean(ca_prev[g_m])) if g_m.any() else float("nan"),
                    "post_resume_share": float(np.mean(post_res[g_m])) if g_m.any() else float("nan"),
                })
    liq_df = pd.DataFrame(liq_rows)

    # 5. Distinct structural ignition archetypes for mid/large liquidity (Discovery -> Holdout, never re-ranked on Holdout!).
    _prog(8, "检验中高流动性异构启动模板 (Discovery 筛选 -> Holdout 独立验证)...")
    archetypes: list[tuple[str, str, np.ndarray]] = [
        ("H1_VOL_SQUEEZE_BRK20", "波动率压缩突破(20日振幅<=20%, RV20<4%, 突破20日高)", (
            np.isfinite(rng20) & (rng20 <= 0.20) & np.isfinite(rv20) & (rv20 < 0.04)
            & brk20 & np.isfinite(vr20) & (vr20 >= 1.8) & np.isfinite(ret5) & (ret5 <= 0.15)
            & np.isfinite(cpos) & (cpos >= 0.65)
        )),
        ("H2_ACCUM_CMF_PERSIST", "资金持续吸筹(CMF10>=0.15, 上涨成交占比>=60%, 放量>=3天)", (
            np.isfinite(cmf10) & (cmf10 >= 0.15) & np.isfinite(up_amt10) & (up_amt10 >= 0.60)
            & np.isfinite(pers5) & (pers5 >= 3) & above_ma20 & np.isfinite(ret5) & (ret5 <= 0.15)
        )),
        ("H3_PULLBACK_UPTREND", "趋势内缩量回调(站上MA20, 20日涨>=8%, 5日回调-8%~+2%, VR5<=1)", (
            above_ma20 & np.isfinite(ret20) & (ret20 >= 0.08)
            & np.isfinite(ret5) & (ret5 >= -0.08) & (ret5 <= 0.02)
            & np.isfinite(vr5) & (vr5 <= 1.0) & np.isfinite(rv20) & (rv20 < 0.05)
        )),
        ("H4_RS_LEADER_CALM", "低波相对强弱领涨(RS20>=+5%, RV20<4.5%, 突破20日高, AR20>=1.5)", (
            np.isfinite(rs20) & (rs20 >= 0.05) & np.isfinite(rv20) & (rv20 < 0.045)
            & brk20 & np.isfinite(ar20_m) & (ar20_m >= 1.5) & np.isfinite(cpos) & (cpos >= 0.60)
        )),
        ("H5_DUAL_REGIME_G_CALM", "市场双重开关 + 冷静RuleG(RV20<6%)", (
            rule_g_raw & np.isfinite(rv20) & (rv20 < 0.06) & regime_on
        )),
        ("H6_BIG_FLOW_BREAKOUT", "大资金放量上涨突破(AR20>=3, VR20>=2.5, 40日高, 放量阳>=3天)", (
            np.isfinite(ar20_m) & (ar20_m >= 3.0) & np.isfinite(vr20) & (vr20 >= 2.5)
            & brk40 & np.isfinite(pers_up5) & (pers_up5 >= 3) & np.isfinite(ret5) & (ret5 <= 0.20)
        )),
        ("H7_BASE_BREAK_LONG_COIL", "近120日高平台蓄势(距高>=-10%, 振幅<=18%, VR10>=1.5)", (
            np.isfinite(dist120) & (dist120 >= -0.10) & np.isfinite(rng20) & (rng20 <= 0.18)
            & np.isfinite(vr10_m) & (vr10_m >= 1.5) & np.isfinite(cpos) & (cpos >= 0.70)
            & np.isfinite(ret5) & (ret5 <= 0.12)
        )),
        ("H8_RULE_G_REF", "原生 Rule G 参考对照", rule_g_raw),
    ]

    hl_rows: list[dict] = []
    for arch_id, arch_desc, arch_raw in archetypes:
        arch_d = _dedup(base_liq_pool & arch_raw)
        for tier_name, lo, hi in LIQ_TIERS_DISJOINT:
            tm = _tier_mask(amt, lo, hi)
            for sp_name, sp_mask in split_masks:
                pool_m = base_liq_pool & tm & sp_mask
                sig_m = arch_d & tm & sp_mask
                stats = _summarize_event_slice(sig_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full, tb_lower)
                rm_tb = _matched_random_mean_dist(sig_m, pool_m, dates, tb_ret, n_seeds=n_random_seeds, seed=seed + 2000 + len(hl_rows))
                d_tb = _daily_paired_mbb_diff(dates[sig_m], tb_ret[sig_m], dates[pool_m], tb_ret[pool_m], block_len=block_len, n_boot=n_boot, rng=rng)
                d_ch = _daily_paired_mbb_diff(dates[sig_m], ch_ret[sig_m], dates[pool_m], ch_ret[pool_m], block_len=block_len, n_boot=n_boot, rng=rng)
                hl_rows.append({
                    "archetype": arch_id,
                    "description": arch_desc,
                    "liquidity_tier": tier_name,
                    "split": sp_name,
                    "n_signals": int(sig_m.sum()),
                    **stats,
                    "matched_rand_tb_mean": rm_tb["mean"],
                    "emp_pct_vs_rand_tb": rm_tb["empirical_pct"],
                    "excess_tb_daily_mean": d_tb["diff_mean"],
                    "excess_tb_ci95_lo": d_tb["ci95_lo"],
                    "excess_tb_ci95_hi": d_tb["ci95_hi"],
                    "excess_tb_p": d_tb["p_two_sided"],
                    "excess_ch_daily_mean": d_ch["diff_mean"],
                    "excess_ch_ci95_lo": d_ch["ci95_lo"],
                    "excess_ch_ci95_hi": d_ch["ci95_hi"],
                    "excess_ch_p": d_ch["p_two_sided"],
                })
    hl_df = pd.DataFrame(hl_rows)
    if not hl_df.empty:
        # FDR adjustment strictly on Discovery tests (never let Holdout influence selection!).
        hl_df["bh_q_value_disc_tb"] = np.nan
        disc_idx = hl_df.index[hl_df["split"] == "discovery"].tolist()
        if disc_idx:
            hl_df.loc[disc_idx, "bh_q_value_disc_tb"] = _benjamini_hochberg(hl_df.loc[disc_idx, "excess_tb_p"].tolist())
        promoted_keys = set(
            zip(
                hl_df.loc[(hl_df["split"] == "discovery") & (hl_df["excess_tb_daily_mean"] > 0) & (hl_df["bh_q_value_disc_tb"] <= 0.10), "archetype"],
                hl_df.loc[(hl_df["split"] == "discovery") & (hl_df["excess_tb_daily_mean"] > 0) & (hl_df["bh_q_value_disc_tb"] <= 0.10), "liquidity_tier"],
            )
        )
        hl_df["selected_on_discovery"] = [
            (a, t) in promoted_keys for a, t in zip(hl_df["archetype"], hl_df["liquidity_tier"])
        ]

    # Write CSV outputs.
    _atomic_write_csv(gap_df, out_dir / "rule_g_gap_buckets.csv")
    _atomic_write_csv(ablation_df, out_dir / "rule_g_condition_ablation.csv")
    _atomic_write_csv(inter_df, out_dir / "rule_g_interactions.csv")
    _atomic_write_csv(liq_df, out_dir / "rule_g_liquidity_tiers.csv")
    _atomic_write_csv(hl_df, out_dir / "rule_g_high_liq_candidates.csv")

    elapsed = round(time.perf_counter() - t0, 2)
    tested_hypotheses_n = int(
        len(ablation_df[ablation_df["mode"] != "baseline"])
        + len(hl_df[hl_df["split"] == "discovery"])
        + len(gap_df[gap_df["entry_gap_bucket"] != "flat_-2_to_+2pct"])
    )
    bonferroni_alpha = float(0.05 / max(1, tested_hypotheses_n))

    summary = {
        "schema_version": RULE_G_STUDY_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "policy_version": policy_version,
        "code_commit": code_commit,
        "elapsed_seconds": elapsed,
        "cost_mode": "gross_no_cost",
        "entry_mode": "strict_t_plus_1_open",
        "horizon": int(horizon),
        "fixed_pt": float(fixed_pt),
        "fixed_sl": float(fixed_sl),
        "cooldown_sessions": int(cooldown_sessions),
        "discovery_frac": float(discovery_frac),
        "holdout_start": str(holdout_start),
        "discovery_end_exclusive": str(holdout_start),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "n_random_seeds": int(n_random_seeds),
        "panel_rows": int(len(panel)),
        "rule_g_dedup_signals": int(rule_g_dedup.sum()),
        "tested_hypotheses_n": tested_hypotheses_n,
        "bonferroni_alpha_005": bonferroni_alpha,
        "discovery_selected_archetype_tiers": int(hl_df["selected_on_discovery"].sum() // 2) if not hl_df.empty else 0,
    }
    _atomic_write_text(out_dir / "rule_g_study_summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    def _pct(v: object, signed: bool = False) -> str:
        if v is None or pd.isna(v) or not np.isfinite(float(v)):
            return "—"
        return f"{float(v)*100:+.2f}%" if signed else f"{float(v)*100:.2f}%"

    md = [
        "# Stage A：Rule G 过滤池条件归因、跳空分档与流动性衰减研究报告",
        "",
        f"- 数据包：`{dataset_version}` (`{policy_version}` / `{code_commit}`) | 耗时：**{elapsed:.2f}s** | 口径：**纯毛收益（忽略交易成本），严格 T+1 开盘入场**",
        f"- Purged 切分：Discovery `< {holdout_start}`（已剔除窗口跨越切分日的尾部样本）| Holdout `>= {holdout_start}`（不参与筛选/排序）",
        f"- 多重检验披露：累计检验假设 **{tested_hypotheses_n}** 项 | Bonferroni 参考阈值 `p <= {bonferroni_alpha:.6f}` | 另附 Benjamini-Hochberg `q` 值",
        "- 说明：本报告为纯研究诊断，**未修改任何实盘/冻结规则**；高开 `>+5%` 亦未硬拦截。",
        "",
        "## 1. Rule G 开盘跳空分档（全流动性 `amt>=1m`）",
        "",
        "| 切分 | 跳空区间 | 样本n | 30%触达 | 50%触达 | Fixed-TB毛均 | Chandelier毛均 | 退出前MFE | 退出前MAE | 相对平开TB差(95%CI) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    g_sub = gap_df[(gap_df["population"] == "Rule_G") & (gap_df["liquidity_tier"] == "all")]
    for _, r in g_sub.iterrows():
        ci = f"{_pct(r['diff_vs_flat_tb_mean'], True)} [{_pct(r['diff_vs_flat_tb_ci95_lo'], True)}, {_pct(r['diff_vs_flat_tb_ci95_hi'], True)}]"
        md.append(
            f"| `{r['split']}` | `{r['entry_gap_bucket']}` | {int(r['n_tb'])} | {_pct(r['touch_30_rate'])} | {_pct(r['touch_50_rate'])} "
            f"| {_pct(r['fixed_tb_gross_mean'], True)} | {_pct(r['chandelier_gross_mean'], True)} "
            f"| {_pct(r['mfe_until_exit_mean'], True)} | {_pct(r['mae_until_exit_mean'], True)} | {ci} |"
        )

    md.extend([
        "",
        "## 2. Rule G 留一法归因（Discovery vs Holdout）",
        "",
        "| 切分 | 条件变化 | 样本n | Fixed-TB毛均 | 相对完整G | Chandelier毛均 | 30%触达 | 相对基准日均超额 | BH q值 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    ab_sub = ablation_df[ablation_df["mode"].isin(("baseline", "leave_one_out")) & ablation_df["split"].isin(("discovery", "holdout"))]
    for _, r in ab_sub.iterrows():
        qv = "—" if pd.isna(r.get("bh_q_value_tb")) else f"{float(r['bh_q_value_tb']):.4f}"
        md.append(
            f"| `{r['split']}` | `{r['condition']}` | {int(r['n_tb'])} | {_pct(r['fixed_tb_gross_mean'], True)} "
            f"| {_pct(r['delta_vs_rule_g_tb'], True)} | {_pct(r['chandelier_gross_mean'], True)} "
            f"| {_pct(r['touch_30_rate'])} | {_pct(r['excess_tb_vs_ref'], True)} | {qv} |"
        )

    md.extend([
        "",
        "## 3. 流动性互斥分层（1m–3m / 3m–10m / >=10m）与同池随机对照",
        "",
        "| 切分 | 成交额分层 | 池n | RuleG n | RuleG TB毛均 | 同池随机TB | 经验分位 | RuleG CH毛均 | GEM占比 | 股价中位 | 波动中位 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    lq_sub = liq_df[liq_df["band_type"] == "disjoint"]
    for _, r in lq_sub.iterrows():
        px_med = "—" if pd.isna(r["median_raw_close"]) else f"{float(r['median_raw_close']):.2f}"
        md.append(
            f"| `{r['split']}` | `{r['liquidity_tier']}` | {int(r['pool_n'])} | {int(r['rule_g_n'])} "
            f"| {_pct(r['rule_g_tb_mean'], True)} | {_pct(r['matched_rand_tb_mean'], True)} | {_pct(r['rule_g_vs_rand_tb_pct'])} "
            f"| {_pct(r['rule_g_ch_mean'], True)} | {_pct(r['gem_share'])} | {px_med} | {_pct(r['median_rv20'])} |"
        )

    md.extend([
        "",
        "## 4. 中高流动性异构启动模板（`amt_3m_10m` & `amt_>=10m`）",
        "",
        "| 模板 | 分层 | 切分 | 样本n | TB毛均 | CH毛均 | 30%触达 | 相对同池TB超额 | Discovery入选 | BH q值(Disc) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ])
    hl_sub = hl_df[hl_df["liquidity_tier"].isin(("amt_3m_10m", "amt_>=10m"))]
    for _, r in hl_sub.iterrows():
        qv = "—" if pd.isna(r.get("bh_q_value_disc_tb")) else f"{float(r['bh_q_value_disc_tb']):.4f}"
        sel = "YES" if bool(r.get("selected_on_discovery", False)) else "no"
        md.append(
            f"| `{r['archetype']}` | `{r['liquidity_tier']}` | `{r['split']}` | {int(r['n_tb'])} "
            f"| {_pct(r['fixed_tb_gross_mean'], True)} | {_pct(r['chandelier_gross_mean'], True)} "
            f"| {_pct(r['touch_30_rate'])} | {_pct(r['excess_tb_daily_mean'], True)} | {sel} | {qv} |"
        )
    _atomic_write_text(out_dir / "rule_g_study_report.md", "\n".join(md) + "\n")
    return {"summary": summary, "output_dir": str(out_dir), "report_md": str(out_dir / "rule_g_study_report.md")}
