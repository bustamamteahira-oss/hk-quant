from __future__ import annotations

import json
import logging
import math
import subprocess
import time
from datetime import date
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from ..progress import ProgressBar
from .surge_study import (
    OUTCOME_AMBIGUOUS,
    OUTCOME_LOWER_HIT,
    OUTCOME_TIMEOUT,
    OUTCOME_UPPER_HIT,
    STATUS_COMPLETE,
    STUDY_SCHEMA_VERSION,
    build_unified_surge_features,
    compute_causal_market_regime,
    compute_vectorized_triple_barrier_and_speed,
    deduplicate_causal_mask,
    validate_bundle_dir,
)

_NORMAL = NormalDist()


def _bonferroni_z_bar(n_tests: int, alpha: float = 0.05) -> float:
    """Exact two-sided Bonferroni critical z-value at family-wise error rate ``alpha``."""
    m = max(int(n_tests), 1)
    tail = max(min(alpha / (2.0 * m), 0.24), 1e-12)
    return float(_NORMAL.inv_cdf(1.0 - tail))


def _dedup_sorted_subset(
    code_id: np.ndarray,
    sidx: np.ndarray,
    sorted_idx: np.ndarray,
    cooldown_sessions: int,
) -> np.ndarray:
    """Fast strictly causal per-security cooldown deduplication on (code_id, sidx)-sorted indices."""
    if cooldown_sessions <= 1 or len(sorted_idx) == 0:
        return sorted_idx
    kept: list[int] = []
    last_code = -1
    last_sidx = -10**9
    for idx in sorted_idx:
        ii = int(idx)
        c = int(code_id[ii])
        s = int(sidx[ii])
        if c != last_code or (s - last_sidx) >= cooldown_sessions:
            kept.append(ii)
            last_code = c
            last_sidx = s
    return np.asarray(kept, dtype=sorted_idx.dtype)


def _overlap_adjusted_diff_se(
    mean_s: float,
    var_s: float,
    n_s: int,
    sum_b: float,
    sum_sq_b: float,
    n_b: int,
) -> float:
    """Exact SE of ``mean(S) - mean(B)`` when ``S`` is a subset of ``B`` (via disjoint complement ``C = B \\ S``).

    Note: removes subset-overlap covariance, though cross-sectional / serial dependence remains;
    always pair with ``_paired_moving_block_bootstrap_diff`` for uncertainty intervals.
    """
    if n_s < 2 or n_b <= n_s or not (np.isfinite(mean_s) and np.isfinite(var_s)):
        return np.nan
    n_c = n_b - n_s
    if n_c < 2:
        return np.nan
    sum_s = mean_s * n_s
    sum_sq_s = var_s * (n_s - 1) + n_s * mean_s * mean_s
    sum_c = sum_b - sum_s
    sum_sq_c = sum_sq_b - sum_sq_s
    mean_c = sum_c / n_c
    var_c = max(0.0, (sum_sq_c - n_c * mean_c * mean_c) / float(n_c - 1))
    scale = 1.0 - (float(n_s) / float(n_b))
    se_sq = (scale * scale) * ((max(0.0, var_s) / float(n_s)) + (var_c / float(n_c)))
    return math.sqrt(se_sq) if se_sq > 0.0 else np.nan


def _paired_moving_block_bootstrap_diff(
    strat_sum_by_day: np.ndarray,
    strat_cnt_by_day: np.ndarray,
    base_sum_by_day: np.ndarray,
    base_cnt_by_day: np.ndarray,
    *,
    block_len: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Circular moving-block bootstrap resampling strategy AND baseline together across contiguous date blocks.

    Each resample concatenates full length-``bl`` blocks plus a truncated tail block of length
    ``n_d % bl`` so EVERY bootstrap series has exact length ``n_d`` (standard MBB truncation).
    Returns ``(se, z_stat, ci_lo, ci_hi)`` for ``mean(strategy) - mean(baseline)``.
    """
    n_d = len(strat_cnt_by_day)
    tot_s = float(strat_cnt_by_day.sum())
    tot_b = float(base_cnt_by_day.sum())
    bl = int(block_len)
    if bl < 2 or n_d < 2 * bl or tot_s < 2.0 or tot_b < 2.0:
        return (np.nan, np.nan, np.nan, np.nan)
    point_diff = float(strat_sum_by_day.sum() / tot_s) - float(base_sum_by_day.sum() / tot_b)
    n_full = n_d // bl
    rem = n_d % bl

    # Precompute circular block sums for O(n_boot * n_full) vectorized resampling with exact length n_d.
    pad = bl - 1
    s_sum_p = np.concatenate([strat_sum_by_day, strat_sum_by_day[:pad]])
    s_cnt_p = np.concatenate([strat_cnt_by_day, strat_cnt_by_day[:pad]])
    b_sum_p = np.concatenate([base_sum_by_day, base_sum_by_day[:pad]])
    b_cnt_p = np.concatenate([base_cnt_by_day, base_cnt_by_day[:pad]])

    cs_ss = np.concatenate([[0.0], np.cumsum(s_sum_p)])
    cs_sc = np.concatenate([[0.0], np.cumsum(s_cnt_p)])
    cs_bs = np.concatenate([[0.0], np.cumsum(b_sum_p)])
    cs_bc = np.concatenate([[0.0], np.cumsum(b_cnt_p)])

    rng = np.random.default_rng(seed)
    boot_ss = np.zeros(n_boot, dtype="float64")
    boot_sc = np.zeros(n_boot, dtype="float64")
    boot_bs = np.zeros(n_boot, dtype="float64")
    boot_bc = np.zeros(n_boot, dtype="float64")
    if n_full > 0:
        blk_ss = cs_ss[bl : bl + n_d] - cs_ss[:n_d]
        blk_sc = cs_sc[bl : bl + n_d] - cs_sc[:n_d]
        blk_bs = cs_bs[bl : bl + n_d] - cs_bs[:n_d]
        blk_bc = cs_bc[bl : bl + n_d] - cs_bc[:n_d]
        starts = rng.integers(0, n_d, size=(n_boot, n_full))
        boot_ss += blk_ss[starts].sum(axis=1)
        boot_sc += blk_sc[starts].sum(axis=1)
        boot_bs += blk_bs[starts].sum(axis=1)
        boot_bc += blk_bc[starts].sum(axis=1)
    if rem > 0:
        tail_ss = cs_ss[rem : rem + n_d] - cs_ss[:n_d]
        tail_sc = cs_sc[rem : rem + n_d] - cs_sc[:n_d]
        tail_bs = cs_bs[rem : rem + n_d] - cs_bs[:n_d]
        tail_bc = cs_bc[rem : rem + n_d] - cs_bc[:n_d]
        t_starts = rng.integers(0, n_d, size=n_boot)
        boot_ss += tail_ss[t_starts]
        boot_sc += tail_sc[t_starts]
        boot_bs += tail_bs[t_starts]
        boot_bc += tail_bc[t_starts]

    s_active_days = int((strat_cnt_by_day > 0.0).sum())
    if s_active_days < 5:
        return (np.nan, np.nan, np.nan, np.nan)
    valid = (boot_sc > 0.0) & (boot_bc > 0.0)
    min_valid = max(5, int(math.ceil(0.80 * n_boot)))
    if valid.sum() < min_valid:
        return (np.nan, np.nan, np.nan, np.nan)
    diffs = (boot_ss[valid] / boot_sc[valid]) - (boot_bs[valid] / boot_bc[valid])
    se = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else np.nan
    z_b = float(point_diff / se) if (np.isfinite(se) and se > 1e-12) else np.nan
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return (se, z_b, float(ci_lo), float(ci_hi))

LOG = logging.getLogger(__name__)

# Diverse (profit_take, stop_loss) exit pairs spanning tight/wide and symmetric/asymmetric R:R.
DEFAULT_BARRIER_PAIRS: tuple[tuple[float, float], ...] = (
    (0.12, -0.06),
    (0.15, -0.08),
    (0.15, -0.10),
    (0.20, -0.10),
    (0.20, -0.12),
    (0.25, -0.12),
    (0.30, -0.15),
    (0.35, -0.15),
    (0.40, -0.15),
    (0.50, -0.20),
)
DEFAULT_HORIZONS: tuple[int, ...] = (5, 10, 15, 20, 30)

# Extra pairs/horizons used if caller asks for > 50 exits.
EXTENDED_BARRIER_PAIRS: tuple[tuple[float, float], ...] = (
    *DEFAULT_BARRIER_PAIRS,
    (0.10, -0.05),
    (0.25, -0.15),
    (0.30, -0.10),
    (0.60, -0.25),
)
EXTENDED_HORIZONS: tuple[int, ...] = (5, 10, 15, 20, 30, 40)

SIGNAL_PARAM_SPACE: dict[str, tuple[Any, ...]] = {
    "lookback": (5, 10, 20, 40),
    "vr_mode": ("mean", "median"),
    "vr_min": (None, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0),
    "ar_min": (None, 1.5, 2.0, 2.5, 3.0, 4.0),
    "z_hkd": (300_000, 500_000, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 10_000_000),
    "active_days_min": (8, 10, 12, 15),
    "breakout_mode": ("none", "brk_10", "near_brk_10", "brk_20", "brk_40"),
    "close_pos_min": (None, 0.50, 0.60, 0.70, 0.80),
    "range_20_max": (None, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
    "persist_5d_min": (0, 1, 2, 3, 4),
    "ret_5d_max": (None, 0.10, 0.15, 0.20, 0.25, 0.35),
    "ret_20d_min": (None, -0.05, 0.0, 0.05),
    "rv20_max": (None, 0.025, 0.035, 0.045, 0.06, 0.08),
    "regime_filter": ("none", "breadth_40", "breadth_50", "ew_ma60", "dual_b45_ma60"),
    "clean_only": (False, True),
}

ANCHOR_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "anchor_name": "ANCHOR_G_HYBRID",
        "lookback": 20, "vr_mode": "mean", "vr_min": 2.0, "ar_min": None,
        "z_hkd": 1_000_000, "active_days_min": 10, "breakout_mode": "brk_40",
        "close_pos_min": 0.70, "range_20_max": 0.40, "persist_5d_min": 3,
        "ret_5d_max": 0.35, "ret_20d_min": None, "rv20_max": None,
        "regime_filter": "none", "clean_only": False,
    },
    {
        "anchor_name": "ANCHOR_G_DUAL_REGIME_RV6",
        "lookback": 20, "vr_mode": "mean", "vr_min": 2.0, "ar_min": None,
        "z_hkd": 1_000_000, "active_days_min": 10, "breakout_mode": "brk_40",
        "close_pos_min": 0.70, "range_20_max": 0.40, "persist_5d_min": 3,
        "ret_5d_max": 0.35, "ret_20d_min": None, "rv20_max": 0.06,
        "regime_filter": "dual_b45_ma60", "clean_only": False,
    },
    {
        "anchor_name": "ANCHOR_F_CALM_POOL",
        "lookback": 20, "vr_mode": "mean", "vr_min": 2.0, "ar_min": None,
        "z_hkd": 1_000_000, "active_days_min": 10, "breakout_mode": "brk_40",
        "close_pos_min": 0.70, "range_20_max": None, "persist_5d_min": 0,
        "ret_5d_max": None, "ret_20d_min": None, "rv20_max": 0.06,
        "regime_filter": "none", "clean_only": False,
    },
    {
        "anchor_name": "ANCHOR_D_LOW_VOL_BRK",
        "lookback": 20, "vr_mode": "mean", "vr_min": 2.0, "ar_min": 2.0,
        "z_hkd": 1_000_000, "active_days_min": 10, "breakout_mode": "near_brk_10",
        "close_pos_min": 0.70, "range_20_max": 0.30, "persist_5d_min": 2,
        "ret_5d_max": None, "ret_20d_min": None, "rv20_max": None,
        "regime_filter": "none", "clean_only": False,
    },
)


def _current_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=3, check=False,
        )
        sha = res.stdout.strip()
        return sha if res.returncode == 0 and sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_exit_grid(n_exits: int = 50) -> list[dict[str, Any]]:
    """Build deterministic palette of (horizon, profit_take, stop_loss) exit configurations."""
    pairs = DEFAULT_BARRIER_PAIRS if n_exits <= 50 else EXTENDED_BARRIER_PAIRS
    horizons = DEFAULT_HORIZONS if n_exits <= 50 else EXTENDED_HORIZONS
    grid: list[dict[str, Any]] = []
    for pt, sl in pairs:
        for h in horizons:
            grid.append({
                "horizon": int(h),
                "profit_take": float(pt),
                "stop_loss": float(sl),
                "label": f"h{h}_pt{int(round(pt*100))}_sl{int(round(abs(sl)*100))}",
            })
    if n_exits < len(grid):
        # Evenly spread subset while guaranteeing default (h=20, pt=0.30, sl=-0.15) is included.
        idx = np.linspace(0, len(grid) - 1, num=max(1, n_exits), dtype=int)
        chosen = [grid[i] for i in dict.fromkeys(idx.tolist())]
        default_cfg = {"horizon": 20, "profit_take": 0.30, "stop_loss": -0.15, "label": "h20_pt30_sl15"}
        if not any(c["label"] == default_cfg["label"] for c in chosen):
            chosen[0] = default_cfg
        return chosen
    return grid[:n_exits]


def sample_signal_configs(
    n_signals: int,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample unique causal entry signal configurations via reproducible Monte Carlo RNG.

    Biases optional secondary filters toward staying unconstrained (~55% off) so sampled
    rules resemble sparse, interpretable strategies (3–7 active conditions) rather than
    empty 12-filter intersections.
    """
    rng = np.random.default_rng(int(seed))
    keys = list(SIGNAL_PARAM_SPACE.keys())
    optional_off_keys = {
        "ar_min", "close_pos_min", "range_20_max", "ret_5d_max",
        "ret_20d_min", "rv20_max",
    }
    configs: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    max_attempts = max(n_signals * 20, 500)
    attempts = 0
    while len(configs) < n_signals and attempts < max_attempts:
        attempts += 1
        cfg: dict[str, Any] = {}
        for k in keys:
            choices = SIGNAL_PARAM_SPACE[k]
            if k in optional_off_keys and None in choices and rng.random() < 0.55:
                cfg[k] = None
            elif k == "breakout_mode" and rng.random() < 0.35:
                cfg[k] = "none"
            elif k == "persist_5d_min" and rng.random() < 0.45:
                cfg[k] = 0
            elif k == "regime_filter" and rng.random() < 0.45:
                cfg[k] = "none"
            elif k == "clean_only":
                cfg[k] = bool(rng.random() < 0.35)
            else:
                if k in optional_off_keys:
                    non_off = [c for c in choices if c is not None]
                elif k in ("breakout_mode", "regime_filter"):
                    non_off = [c for c in choices if c != "none"]
                elif k == "persist_5d_min":
                    non_off = [c for c in choices if c != 0]
                else:
                    non_off = list(choices)
                cfg[k] = non_off[int(rng.integers(0, len(non_off)))]
        # Keep configurations economically meaningful: require at least one volume/amount/price trigger.
        if cfg["vr_min"] is None and cfg["ar_min"] is None and cfg["breakout_mode"] == "none":
            cfg["vr_min"] = float(rng.choice([1.5, 2.0, 3.0]))
        sig_key = tuple(cfg[k] for k in keys)
        if sig_key in seen:
            continue
        seen.add(sig_key)
        cfg["anchor_name"] = ""
        configs.append(cfg)
    return configs


def _extract_feature_cache(panel: pd.DataFrame, regime_daily: pd.DataFrame) -> dict[str, np.ndarray]:
    """Pre-extract compact float/bool arrays used to evaluate 2,000+ masks in milliseconds."""
    td_s = panel["trade_date"]
    if not regime_daily.empty:
        rmap = regime_daily.set_index("trade_date")
        r_b40 = td_s.map(rmap["regime_breadth_40"]).fillna(False).to_numpy(dtype=bool)
        r_b50 = td_s.map(rmap["regime_breadth_50"]).fillna(False).to_numpy(dtype=bool)
        r_ma60 = td_s.map(rmap["regime_ew_ma60"]).fillna(False).to_numpy(dtype=bool)
        r_dual = td_s.map(rmap["regime_on_dual"]).fillna(False).to_numpy(dtype=bool)
    else:
        n = len(panel)
        r_b40 = r_b50 = r_ma60 = r_dual = np.zeros(n, dtype=bool)

    high10 = pd.to_numeric(panel["high_max_10_prev"], errors="coerce").to_numpy(dtype="float64")
    tr_c = pd.to_numeric(panel["tr_close"], errors="coerce").to_numpy(dtype="float64")
    near_brk10 = np.isfinite(high10) & (high10 > 0) & np.isfinite(tr_c) & (tr_c >= 0.95 * high10)

    return {
        "amount": pd.to_numeric(panel["amount"], errors="coerce").to_numpy(dtype="float64"),
        "raw_close": pd.to_numeric(panel["raw_close"], errors="coerce").to_numpy(dtype="float64"),
        "active_days_20": pd.to_numeric(panel["active_days_20"], errors="coerce").to_numpy(dtype="float64"),
        "vr_5_mean": pd.to_numeric(panel["vr5_mean"], errors="coerce").to_numpy(dtype="float64"),
        "vr_5_median": pd.to_numeric(panel["vr5_med"], errors="coerce").to_numpy(dtype="float64"),
        "vr_10_mean": pd.to_numeric(panel["vr10_mean"], errors="coerce").to_numpy(dtype="float64"),
        "vr_10_median": pd.to_numeric(panel["vr10_med"], errors="coerce").to_numpy(dtype="float64"),
        "vr_20_mean": pd.to_numeric(panel["vr20_mean"], errors="coerce").to_numpy(dtype="float64"),
        "vr_20_median": pd.to_numeric(panel["vr20_med"], errors="coerce").to_numpy(dtype="float64"),
        "vr_40_mean": pd.to_numeric(panel["vr40_mean"], errors="coerce").to_numpy(dtype="float64"),
        "vr_40_median": pd.to_numeric(panel["vr40_med"], errors="coerce").to_numpy(dtype="float64"),
        "ar_5": pd.to_numeric(panel["ar5_med"], errors="coerce").to_numpy(dtype="float64"),
        "ar_10": pd.to_numeric(panel["ar10_med"], errors="coerce").to_numpy(dtype="float64"),
        "ar_20": pd.to_numeric(panel["ar20_med"], errors="coerce").to_numpy(dtype="float64"),
        "ar_40": pd.to_numeric(panel["ar40_med"], errors="coerce").to_numpy(dtype="float64"),
        "brk_10": panel["breakout_10"].fillna(False).to_numpy(dtype=bool),
        "near_brk_10": near_brk10,
        "brk_20": panel["breakout_20"].fillna(False).to_numpy(dtype=bool),
        "brk_40": panel["breakout_40"].fillna(False).to_numpy(dtype=bool),
        "close_pos": pd.to_numeric(panel["close_pos"], errors="coerce").to_numpy(dtype="float64"),
        "range_20_prev": pd.to_numeric(panel["range_20_prev"], errors="coerce").to_numpy(dtype="float64"),
        "persist_amt_5d": pd.to_numeric(panel["persist_amt_5d"], errors="coerce").to_numpy(dtype="float64"),
        "ret_5d": pd.to_numeric(panel["ret_5d"], errors="coerce").to_numpy(dtype="float64"),
        "ret_20d": pd.to_numeric(panel["ret_20d"], errors="coerce").to_numpy(dtype="float64"),
        "rv_20_prev": pd.to_numeric(panel["rv_20_prev"], errors="coerce").to_numpy(dtype="float64"),
        "ca_prev_5s": panel["ca_prev_5s"].fillna(False).to_numpy(dtype=bool),
        "is_post_resume": panel["is_post_resume"].fillna(False).to_numpy(dtype=bool),
        "regime_breadth_40": r_b40,
        "regime_breadth_50": r_b50,
        "regime_ew_ma60": r_ma60,
        "regime_dual_b45_ma60": r_dual,
    }


def _eval_signal_mask(fc: dict[str, np.ndarray], cfg: dict[str, Any], base_mask: np.ndarray) -> np.ndarray:
    m = base_mask & (fc["active_days_20"] >= float(cfg["active_days_min"])) & (fc["amount"] >= float(cfg["z_hkd"]))
    lb = int(cfg["lookback"])
    if cfg["vr_min"] is not None:
        m &= fc[f"vr_{lb}_{cfg['vr_mode']}"] >= float(cfg["vr_min"])
    if cfg["ar_min"] is not None:
        m &= fc[f"ar_{lb}"] >= float(cfg["ar_min"])
    bm = cfg["breakout_mode"]
    if bm != "none":
        m &= fc[bm]
    if cfg["close_pos_min"] is not None:
        m &= fc["close_pos"] >= float(cfg["close_pos_min"])
    if cfg["range_20_max"] is not None:
        m &= fc["range_20_prev"] <= float(cfg["range_20_max"])
    if int(cfg["persist_5d_min"]) > 0:
        m &= fc["persist_amt_5d"] >= float(cfg["persist_5d_min"])
    if cfg["ret_5d_max"] is not None:
        ret5 = fc["ret_5d"]
        m &= np.isfinite(ret5) & (ret5 <= float(cfg["ret_5d_max"]))
    if cfg["ret_20d_min"] is not None:
        ret20 = fc["ret_20d"]
        m &= np.isfinite(ret20) & (ret20 >= float(cfg["ret_20d_min"]))
    if cfg["rv20_max"] is not None:
        rv20 = fc["rv_20_prev"]
        m &= np.isfinite(rv20) & (rv20 <= float(cfg["rv20_max"]))
    rf = cfg["regime_filter"]
    if rf != "none":
        m &= fc[f"regime_{rf}"]
    if cfg["clean_only"]:
        m &= (~fc["ca_prev_5s"]) & (~fc["is_post_resume"])
    return m


def _compute_split_stats(
    gret: np.ndarray,
    ocode: np.ndarray,
    mask: np.ndarray,
    base_mean: float,
    *,
    base_std: float = np.nan,
    base_n: int = 0,
) -> dict[str, Any]:
    r = gret[mask]
    oc = ocode[mask]
    valid = np.isfinite(r) & (oc > 0)
    n_v = int(valid.sum())
    if n_v == 0:
        return {
            "n": 0, "gross_mean": np.nan, "gross_median": np.nan,
            "excess_gross": np.nan, "u_over_ul": np.nan,
            "upper_rate": np.nan, "lower_rate": np.nan,
            "ambig_rate": np.nan, "timeout_rate": np.nan,
            "t_stat_excess": np.nan,
        }
    rv = r[valid].astype("float64")
    ov = oc[valid]
    mean_r = float(rv.mean())
    excess = mean_r - base_mean if np.isfinite(base_mean) else np.nan
    std_r = float(rv.std(ddof=1)) if n_v > 1 else np.nan
    se_sq = (std_r * std_r / n_v) if (n_v > 1 and np.isfinite(std_r)) else np.nan
    if np.isfinite(se_sq) and base_n > 1 and np.isfinite(base_std):
        se_sq += (base_std * base_std) / float(base_n)
    se = math.sqrt(se_sq) if (np.isfinite(se_sq) and se_sq > 0.0) else np.nan
    t_exc = (excess / se) if (np.isfinite(se) and se > 1e-12 and np.isfinite(excess)) else np.nan
    u = int((ov == OUTCOME_UPPER_HIT).sum())
    dn = int((ov == OUTCOME_LOWER_HIT).sum())
    amb = int((ov == OUTCOME_AMBIGUOUS).sum())
    tout = int((ov == OUTCOME_TIMEOUT).sum())
    return {
        "n": n_v,
        "gross_mean": mean_r,
        "gross_median": float(np.median(rv)),
        "excess_gross": excess,
        "u_over_ul": (u / (u + dn)) if (u + dn) > 0 else np.nan,
        "upper_rate": u / n_v,
        "lower_rate": dn / n_v,
        "ambig_rate": amb / n_v,
        "timeout_rate": tout / n_v,
        "t_stat_excess": t_exc,
    }


def _make_chronological_splits(
    trade_dates: np.ndarray,
    *,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> tuple[date, date, date, date, np.ndarray, np.ndarray, np.ndarray]:
    uniq = sorted({d for d in trade_dates.tolist() if d is not None})
    if len(uniq) < 10:
        raise ValueError(f"Insufficient unique trade dates ({len(uniq)}) for 3-way split")
    i_val = max(1, min(len(uniq) - 2, int(len(uniq) * train_frac)))
    i_test = max(i_val + 1, min(len(uniq) - 1, int(len(uniq) * (train_frac + val_frac))))
    val_start = uniq[i_val]
    test_start = uniq[i_test]
    train_end = uniq[i_val - 1]
    val_end = uniq[i_test - 1]
    td_arr = np.asarray(trade_dates, dtype=object)
    raw_train = td_arr < val_start
    raw_val = (td_arr >= val_start) & (td_arr < test_start)
    raw_test = td_arr >= test_start
    return train_end, val_start, val_end, test_start, raw_train, raw_val, raw_test


def _purge_before(raw_mask: np.ndarray, win_end_dates: np.ndarray, cutoff: date) -> np.ndarray:
    """Drop rows whose label window reaches into or beyond ``cutoff`` (no future leak)."""
    ok_end = np.array([(d is not None and d < cutoff) for d in win_end_dates], dtype=bool)
    return raw_mask & ok_end


def run_monte_carlo_search(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path = "reports/monte_carlo_latest",
    n_signals: int = 2000,
    n_exits: int = 50,
    seed: int = 42,
    min_train_signals: int = 150,
    top_k: int = 200,
    cooldown_sessions: int = 10,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    ca_proximity_sessions: int = 5,
    max_entry_session_gap: int = 5,
    strict_t1_only: bool = True,
    n_boot: int = 2000,
    _panel_override: pd.DataFrame | None = None,
    _sidx_to_date_override: dict[int, date] | None = None,
) -> dict[str, Any]:
    """Run a 2-stage leak-free Monte Carlo search across (signal x exit) parameter space.

    Stage 1 screens all ``n_signals * n_exits`` combinations strictly on the purged training
    split (subtracting the exact same-barrier baseline return).
    Stage 2 runs exact causal cooldown deduplication on the top diverse candidates plus
    named anchor strategies (`G`, `G+regime+rv6`, `F_CALM`, `D`) across purged Train /
    Validation / Holdout Test splits and reports both wide and ``(z_hkd, active_days_min)``
    cooldown-deduplicated matched baselines alongside exact-length paired MBB 95% CIs.
    """
    t0 = time.perf_counter()
    if n_signals <= 0 or n_exits <= 0:
        raise ValueError("n_signals and n_exits must be positive")
    if not (0.2 < train_frac < 0.9) or not (0.05 < val_frac < 0.6) or (train_frac + val_frac >= 0.98):
        raise ValueError("Invalid train_frac/val_frac")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if _panel_override is not None and _sidx_to_date_override is not None:
        panel = _panel_override
        sidx_to_date = _sidx_to_date_override
        bname = "override"
        policy_ver = "unknown"
    else:
        bdir, manifest = validate_bundle_dir(bundle_dir)
        bname = bdir.name
        policy_ver = str(manifest.get("policy_version") or "unknown")
        cal_df = pd.read_parquet(bdir / "trading_calendar.parquet")
        cal_df = cal_df[cal_df["exchange"] == "XHKG"].sort_values("session_index")
        cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
        sidx_to_date = dict(zip(cal_df["session_index"].astype(int), cal_df["trade_date"]))
        panel = build_unified_surge_features(bdir, ca_proximity_sessions=ca_proximity_sessions)

    if panel.empty:
        raise ValueError("Feature panel is empty")

    panel = panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
    n_rows = len(panel)
    regime_daily = compute_causal_market_regime(panel)
    fc_full = _extract_feature_cache(panel, regime_daily)
    code_id = pd.factorize(panel["stock_code"].astype(str), sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    trade_dates = panel["trade_date"].to_numpy(dtype=object)
    years_full = np.array([d.year for d in trade_dates], dtype="int32")

    # Minimal eligibility mask shrinks memory & barrier runtime ~3-4x with zero loss for search space.
    elig_mask = (
        np.isfinite(fc_full["active_days_20"]) & (fc_full["active_days_20"] >= 8.0)
        & np.isfinite(fc_full["amount"]) & (fc_full["amount"] >= 300_000.0)
        & np.isfinite(fc_full["raw_close"]) & (fc_full["raw_close"] >= 0.10)
    )
    elig_idx = np.flatnonzero(elig_mask)
    n_elig = len(elig_idx)
    if n_elig == 0:
        raise ValueError("No eligible rows (active_days_20>=8, amount>=300k, raw_close>=0.10)")

    # Count delayed-resume entries (1 < gap <= max_entry_session_gap) for strict T+1 stratification.
    e_pos_el = elig_idx + 1
    in_b_el = e_pos_el < n_rows
    safe_e_el = np.where(in_b_el, e_pos_el, 0)
    same_el = in_b_el & (code_id[safe_e_el] == code_id[elig_idx])
    gap_el = np.where(same_el, sidx[safe_e_el] - sidx[elig_idx], -1)
    delayed_resume_cnt = int((same_el & (gap_el > 1) & (gap_el <= max_entry_session_gap)).sum())
    eff_max_entry_gap = 1 if strict_t1_only else max_entry_session_gap

    train_end, val_start, val_end, test_start, raw_tr, raw_va, raw_te = _make_chronological_splits(
        trade_dates, train_frac=train_frac, val_frac=val_frac,
    )
    fc_elig = {k: v[elig_idx] for k, v in fc_full.items()}
    elig_tr_raw = raw_tr[elig_idx]
    elig_va_raw = raw_va[elig_idx]
    elig_te_raw = raw_te[elig_idx]

    exit_grid = build_exit_grid(n_exits)
    n_e = len(exit_grid)
    # Group exits by unique (pt, sl) so each pair runs compute_vectorized_triple_barrier_and_speed ONCE.
    by_pair: dict[tuple[float, float], list[int]] = {}
    for e_i, ecfg in enumerate(exit_grid):
        by_pair.setdefault((ecfg["profit_take"], ecfg["stop_loss"]), []).append(e_i)

    # Compact matrices on eligible rows only: ~5 bytes * n_elig * n_exits.
    ret_mat = np.full((n_elig, n_e), np.nan, dtype="float32")
    oc_mat = np.zeros((n_elig, n_e), dtype="uint8")
    tr_ok_mat = np.zeros((n_elig, n_e), dtype=bool)
    va_ok_mat = np.zeros((n_elig, n_e), dtype=bool)
    te_ok_mat = np.zeros((n_elig, n_e), dtype=bool)

    for (pt, sl), e_indices in by_pair.items():
        horizons = tuple(sorted({exit_grid[i]["horizon"] for i in e_indices}))
        res_map = compute_vectorized_triple_barrier_and_speed(
            panel,
            sidx_to_date,
            horizons=horizons,
            profit_take=pt,
            stop_loss=sl,
            eval_mask=elig_mask,
            max_entry_session_gap=eff_max_entry_gap,
            price_prefix="tr_",
            complete_status=STATUS_COMPLETE,
        )
        for e_i in e_indices:
            h = exit_grid[e_i]["horizon"]
            hd = res_map[h]
            gr_e = hd["gross_return"][elig_idx]
            oc_e = hd["outcome_code"][elig_idx]
            st_e = hd["label_status"][elig_idx]
            wend_e = hd["window_end_date"][elig_idx]
            is_comp = (st_e == STATUS_COMPLETE) & np.isfinite(gr_e) & (oc_e > 0)
            ret_mat[:, e_i] = np.where(is_comp, gr_e, np.nan).astype("float32")
            oc_mat[:, e_i] = np.where(is_comp, oc_e, 0).astype("uint8")
            tr_ok_mat[:, e_i] = is_comp & _purge_before(elig_tr_raw, wend_e, val_start)
            va_ok_mat[:, e_i] = is_comp & _purge_before(elig_va_raw, wend_e, test_start)
            te_ok_mat[:, e_i] = is_comp & elig_te_raw

    # Exact per-exit baselines (mean, std, sum, sum_sq, n) on eligible universe (same barrier, same split).
    base_tr = np.full(n_e, np.nan, dtype="float64")
    base_va = np.full(n_e, np.nan, dtype="float64")
    base_te = np.full(n_e, np.nan, dtype="float64")
    base_tr_sum = np.zeros(n_e, dtype="float64")
    base_tr_sum_sq = np.zeros(n_e, dtype="float64")
    base_tr_std = np.full(n_e, np.nan, dtype="float64")
    base_va_std = np.full(n_e, np.nan, dtype="float64")
    base_te_std = np.full(n_e, np.nan, dtype="float64")
    base_tr_n = np.zeros(n_e, dtype="int64")
    base_va_n = np.zeros(n_e, dtype="int64")
    base_te_n = np.zeros(n_e, dtype="int64")
    for e_i in range(n_e):
        if tr_ok_mat[:, e_i].any():
            vals = ret_mat[tr_ok_mat[:, e_i], e_i].astype("float64")
            base_tr[e_i] = float(vals.mean())
            base_tr_sum[e_i] = float(vals.sum())
            base_tr_sum_sq[e_i] = float((vals * vals).sum())
            base_tr_n[e_i] = len(vals)
            base_tr_std[e_i] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        if va_ok_mat[:, e_i].any():
            vals = ret_mat[va_ok_mat[:, e_i], e_i].astype("float64")
            base_va[e_i] = float(vals.mean())
            base_va_n[e_i] = len(vals)
            base_va_std[e_i] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        if te_ok_mat[:, e_i].any():
            vals = ret_mat[te_ok_mat[:, e_i], e_i].astype("float64")
            base_te[e_i] = float(vals.mean())
            base_te_n[e_i] = len(vals)
            base_te_std[e_i] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan

    # Map Test dates to contiguous chronological day ids for paired circular moving-block bootstrap.
    te_dates_uniq = sorted({d for d in trade_dates[raw_te].tolist() if d is not None})
    te_date_map = {d: i for i, d in enumerate(te_dates_uniq)}
    n_te_days = len(te_dates_uniq)
    te_day_id_elig = np.array([te_date_map.get(d, -1) for d in trade_dates[elig_idx]], dtype="int32")

    code_elig = code_id[elig_idx]
    sidx_elig = sidx[elig_idx]
    sig_configs = sample_signal_configs(n_signals, seed=seed)
    n_s = len(sig_configs)
    base_elig_tr = elig_tr_raw  # purge checked per exit inside tr_ok_mat

    # Stage 1: Fast vectorized Train-only screening WITH exact causal cooldown deduplication (matches Stage 2!).
    exit_cnt = np.zeros(n_e, dtype="int64")
    exit_sum_exc = np.zeros(n_e, dtype="float64")
    exit_sum_mean = np.zeros(n_e, dtype="float64")
    exit_best_exc = np.full(n_e, -np.inf, dtype="float64")
    exit_best_sig = np.full(n_e, -1, dtype="int32")

    param_stats: dict[tuple[str, str], list[float]] = {}  # [trials, sum_excess, pos_excess_cnt]
    screened_records: list[tuple[float, float, int, int, int, float, float]] = []
    # Tuple: (t_stat_excess, excess_mean, sig_idx, exit_idx, n_valid, mean_ret, u_over_ul)
    n_trials_evaluated = 0
    ones_elig = np.ones(n_elig, dtype=bool)

    pbar_mc = ProgressBar(max(1, n_s), "蒙特卡洛 Stage 1 筛选信号 × 退出", min_interval=1.5)
    pbar_mc.start()
    for s_i, scfg in enumerate(sig_configs):
        if s_i == n_s - 1 or (s_i + 1) % 50 == 0:
            pbar_mc.set(s_i + 1, f"蒙特卡洛 Stage 1 筛选 ({n_trials_evaluated:,} 有效组合)")
        m_tr = _eval_signal_mask(fc_elig, scfg, base_elig_tr)
        idx_raw = np.flatnonzero(m_tr)
        if len(idx_raw) < min_train_signals:
            continue
        idx = _dedup_sorted_subset(code_elig, sidx_elig, idx_raw, cooldown_sessions)
        if len(idx) < min_train_signals:
            continue
        rm = ret_mat[idx]              # (m, n_e)
        om = oc_mat[idx]               # (m, n_e)
        ok = tr_ok_mat[idx]            # (m, n_e)
        nv = ok.sum(axis=0)            # (n_e,)
        valid_e = nv >= min_train_signals
        if not valid_e.any():
            continue

        r_zero = np.where(ok, rm, 0.0).astype("float64")
        sum_r = r_zero.sum(axis=0)
        sum_sq = (r_zero * r_zero).sum(axis=0)
        u_cnt = (ok & (om == OUTCOME_UPPER_HIT)).sum(axis=0)
        l_cnt = (ok & (om == OUTCOME_LOWER_HIT)).sum(axis=0)

        sig_exc_vals: list[float] = []
        for e_i in np.flatnonzero(valid_e):
            n_v = int(nv[e_i])
            mean_r = float(sum_r[e_i] / n_v)
            var_r = max(0.0, float((sum_sq[e_i] - n_v * mean_r * mean_r) / max(1, n_v - 1)))
            exc = mean_r - float(base_tr[e_i]) if np.isfinite(base_tr[e_i]) else np.nan
            if not np.isfinite(exc):
                continue
            se = _overlap_adjusted_diff_se(
                mean_r, var_r, n_v,
                float(base_tr_sum[e_i]), float(base_tr_sum_sq[e_i]), int(base_tr_n[e_i]),
            )
            t_exc = (exc / se) if (np.isfinite(se) and se > 1e-12) else 0.0
            ul_den = int(u_cnt[e_i] + l_cnt[e_i])
            ul = float(u_cnt[e_i] / ul_den) if ul_den > 0 else np.nan

            n_trials_evaluated += 1
            exit_cnt[e_i] += 1
            exit_sum_exc[e_i] += exc
            exit_sum_mean[e_i] += mean_r
            if exc > exit_best_exc[e_i]:
                exit_best_exc[e_i] = exc
                exit_best_sig[e_i] = s_i
            sig_exc_vals.append(exc)
            screened_records.append((t_exc, exc, s_i, int(e_i), n_v, mean_r, ul))

        if sig_exc_vals:
            avg_exc = float(np.mean(sig_exc_vals))
            is_pos = 1.0 if avg_exc > 0.0 else 0.0
            for k in SIGNAL_PARAM_SPACE:
                if k in ("lookback", "vr_mode") and scfg["vr_min"] is None:
                    continue
                pkey = (k, "None" if scfg[k] is None else str(scfg[k]))
                acc = param_stats.get(pkey)
                if acc is None:
                    param_stats[pkey] = [1.0, avg_exc, is_pos]
                else:
                    acc[0] += 1.0
                    acc[1] += avg_exc
                    acc[2] += is_pos

    n_trials_total = n_s * n_e
    # Heuristic two-sided Bonferroni critical z at alpha = 0.05 (correlation-adjusted via paired block bootstrap below).
    mt_bar = _bonferroni_z_bar(max(2, n_trials_evaluated), alpha=0.05) if n_trials_evaluated > 1 else 0.0

    # Select diverse Top-K candidates purely from training split: 75% by t_stat_excess, 25% by excess_mean.
    by_t = sorted(screened_records, key=lambda x: x[0], reverse=True)
    by_exc = sorted(screened_records, key=lambda x: x[1], reverse=True)
    n_t = int(round(top_k * 0.75))
    chosen_pairs: list[tuple[str, dict[str, Any], int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for _, _, s_i, e_i, _, _, _ in by_t[:n_t] + by_exc[:top_k]:
        if len(chosen_pairs) >= top_k:
            break
        if (s_i, e_i) in seen_pairs:
            continue
        seen_pairs.add((s_i, e_i))
        chosen_pairs.append(("mc_discovered", sig_configs[s_i], e_i))

    # Append named anchors evaluated at default (h=20, pt=0.30, sl=-0.15) if present else exit 0.
    anchor_e_idx = next(
        (i for i, e in enumerate(exit_grid) if e["horizon"] == 20 and abs(e["profit_take"] - 0.30) < 1e-9 and abs(e["stop_loss"] + 0.15) < 1e-9),
        0,
    )
    for acfg in ANCHOR_CONFIGS:
        chosen_pairs.append((acfg["anchor_name"], acfg, anchor_e_idx))

    # Stage 2: Exact causal cooldown deduplication + purged Train / Val / Test evaluation
    # against BOTH wide baseline AND (z_hkd, active_days_min) cooldown-deduplicated matched baseline.
    top_rows: list[dict[str, Any]] = []
    sig_dedup_cache: dict[str, np.ndarray] = {}
    matched_dedup_cache: dict[tuple[int, int], np.ndarray] = {}
    matched_stats_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
    te_base_by_exit: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    years_elig = years_full[elig_idx]

    def _get_matched_base_dedup(z_val: int, act_min: int) -> np.ndarray:
        key_za = (int(z_val), int(act_min))
        cached = matched_dedup_cache.get(key_za)
        if cached is not None:
            return cached
        bm = (
            np.isfinite(fc_elig["amount"]) & (fc_elig["amount"] >= float(z_val))
            & np.isfinite(fc_elig["active_days_20"]) & (fc_elig["active_days_20"] >= float(act_min))
        )
        b_dedup = np.zeros(n_elig, dtype=bool)
        b_idx = _dedup_sorted_subset(code_elig, sidx_elig, np.flatnonzero(bm), cooldown_sessions)
        b_dedup[b_idx] = True
        matched_dedup_cache[key_za] = b_dedup
        return b_dedup

    def _get_matched_base_split(z_val: int, act_min: int, e_i: int) -> dict[str, Any]:
        key_e = (int(z_val), int(act_min), int(e_i))
        cached = matched_stats_cache.get(key_e)
        if cached is not None:
            return cached
        b_dedup = _get_matched_base_dedup(z_val, act_min)
        gret_e = ret_mat[:, e_i]
        info: dict[str, Any] = {}
        for sp_name, ok_mat in (("tr", tr_ok_mat), ("va", va_ok_mat), ("te", te_ok_mat)):
            m = b_dedup & ok_mat[:, e_i] & np.isfinite(gret_e)
            vals = gret_e[m].astype("float64")
            info[f"{sp_name}_n"] = int(len(vals))
            info[f"{sp_name}_mean"] = float(vals.mean()) if len(vals) > 0 else np.nan
            info[f"{sp_name}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        if n_te_days >= 5:
            bm = b_dedup & te_ok_mat[:, e_i] & (te_day_id_elig >= 0) & np.isfinite(gret_e)
            bd = te_day_id_elig[bm]
            bv = gret_e[bm].astype("float64")
            info["te_day_sum"] = np.bincount(bd, weights=bv, minlength=n_te_days)
            info["te_day_cnt"] = np.bincount(bd, minlength=n_te_days).astype("float64")
        else:
            info["te_day_sum"] = None
            info["te_day_cnt"] = None
        matched_stats_cache[key_e] = info
        return info

    for source_tag, scfg, e_i in chosen_pairs:
        cache_key = json.dumps({k: scfg[k] for k in SIGNAL_PARAM_SPACE}, sort_keys=True)
        dedup_elig = sig_dedup_cache.get(cache_key)
        if dedup_elig is None:
            full_mask = _eval_signal_mask(fc_full, scfg, elig_mask)
            dedup_full = deduplicate_causal_mask(code_id, sidx, full_mask, cooldown_sessions=cooldown_sessions)
            dedup_elig = dedup_full[elig_idx]
            sig_dedup_cache[cache_key] = dedup_elig

        gret = ret_mat[:, e_i]
        oc = oc_mat[:, e_i]
        tr_mask_e = dedup_elig & tr_ok_mat[:, e_i]
        tr_s = _compute_split_stats(
            gret, oc, tr_mask_e, float(base_tr[e_i]),
            base_std=float(base_tr_std[e_i]), base_n=int(base_tr_n[e_i]),
        )
        # Override Train t_stat_excess with overlap-adjusted disjoint-complement SE (strict subset S <= B_wide).
        if tr_s["n"] >= 2 and np.isfinite(tr_s["gross_mean"]) and np.isfinite(tr_s["excess_gross"]):
            tr_vals = gret[tr_mask_e & np.isfinite(gret) & (oc > 0)].astype("float64")
            tr_var = float(tr_vals.var(ddof=1)) if len(tr_vals) > 1 else np.nan
            se_oa = _overlap_adjusted_diff_se(
                tr_s["gross_mean"], tr_var, tr_s["n"],
                float(base_tr_sum[e_i]), float(base_tr_sum_sq[e_i]), int(base_tr_n[e_i]),
            )
            tr_s["t_stat_excess"] = (tr_s["excess_gross"] / se_oa) if (np.isfinite(se_oa) and se_oa > 1e-12) else np.nan

        va_s = _compute_split_stats(
            gret, oc, dedup_elig & va_ok_mat[:, e_i], float(base_va[e_i]),
            base_std=float(base_va_std[e_i]), base_n=int(base_va_n[e_i]),
        )
        te_mask_e = dedup_elig & te_ok_mat[:, e_i]
        te_s = _compute_split_stats(
            gret, oc, te_mask_e, float(base_te[e_i]),
            base_std=float(base_te_std[e_i]), base_n=int(base_te_n[e_i]),
        )

        # Matched (z_hkd, active_days_min) cooldown-deduplicated baseline (Welch SE + exact-length paired MBB CI).
        mb = _get_matched_base_split(int(scfg["z_hkd"]), int(scfg["active_days_min"]), e_i)
        tr_mb_mean, va_mb_mean, te_mb_mean = mb["tr_mean"], mb["va_mean"], mb["te_mean"]
        tr_mexc = (tr_s["gross_mean"] - tr_mb_mean) if (np.isfinite(tr_s["gross_mean"]) and np.isfinite(tr_mb_mean)) else np.nan
        va_mexc = (va_s["gross_mean"] - va_mb_mean) if (np.isfinite(va_s["gross_mean"]) and np.isfinite(va_mb_mean)) else np.nan
        te_mexc = (te_s["gross_mean"] - te_mb_mean) if (np.isfinite(te_s["gross_mean"]) and np.isfinite(te_mb_mean)) else np.nan

        # Welch two-sample SE on Train vs matched cooldown-deduplicated baseline (phase shifts -> NOT strict subset).
        tr_mt_z = np.nan
        if tr_s["n"] >= 2 and mb["tr_n"] >= 2 and np.isfinite(tr_mexc):
            tr_vals_m = gret[tr_mask_e & np.isfinite(gret) & (oc > 0)].astype("float64")
            tr_var_m = float(tr_vals_m.var(ddof=1)) if len(tr_vals_m) > 1 else np.nan
            mb_var_m = (float(mb["tr_std"]) ** 2) if np.isfinite(mb["tr_std"]) else np.nan
            if np.isfinite(tr_var_m) and np.isfinite(mb_var_m):
                se_m = math.sqrt(max(0.0, tr_var_m) / float(tr_s["n"]) + max(0.0, mb_var_m) / float(mb["tr_n"]))
                tr_mt_z = float(tr_mexc / se_m) if se_m > 1e-12 else np.nan

        # Exact-length paired circular moving-block bootstrap CI (requires >= 2 full blocks of declared block_len).
        ecfg = exit_grid[e_i]
        bl_h = max(5, int(ecfg["horizon"]))
        if n_te_days < 2 * bl_h:
            te_boot_se = te_boot_z = te_ci_lo = te_ci_hi = np.nan
            te_mboot_se = te_mboot_z = te_mci_lo = te_mci_hi = np.nan
            test_ci_status = "insufficient_test_span"
            test_mci_status = "insufficient_test_span"
        else:
            b_pair = te_base_by_exit.get(e_i)
            if b_pair is None:
                bm = te_ok_mat[:, e_i] & (te_day_id_elig >= 0) & np.isfinite(gret)
                bd = te_day_id_elig[bm]
                bv = gret[bm].astype("float64")
                b_pair = (
                    np.bincount(bd, weights=bv, minlength=n_te_days),
                    np.bincount(bd, minlength=n_te_days).astype("float64"),
                )
                te_base_by_exit[e_i] = b_pair
            sm = te_mask_e & (te_day_id_elig >= 0) & np.isfinite(gret) & (oc > 0)
            sd = te_day_id_elig[sm]
            sv = gret[sm].astype("float64")
            s_sum_d = np.bincount(sd, weights=sv, minlength=n_te_days)
            s_cnt_d = np.bincount(sd, minlength=n_te_days).astype("float64")
            te_boot_se, te_boot_z, te_ci_lo, te_ci_hi = _paired_moving_block_bootstrap_diff(
                s_sum_d, s_cnt_d, b_pair[0], b_pair[1],
                block_len=bl_h,
                n_boot=n_boot,
                seed=seed,
            )
            test_ci_status = "ok" if (np.isfinite(te_ci_lo) and np.isfinite(te_ci_hi)) else "insufficient_signals"
            if mb["te_day_sum"] is not None and mb["te_day_cnt"] is not None:
                te_mboot_se, te_mboot_z, te_mci_lo, te_mci_hi = _paired_moving_block_bootstrap_diff(
                    s_sum_d, s_cnt_d, mb["te_day_sum"], mb["te_day_cnt"],
                    block_len=bl_h,
                    n_boot=n_boot,
                    seed=seed,
                )
                test_mci_status = "ok" if (np.isfinite(te_mci_lo) and np.isfinite(te_mci_hi)) else "insufficient_signals"
            else:
                te_mboot_se = te_mboot_z = te_mci_lo = te_mci_hi = np.nan
                test_mci_status = "insufficient_signals"

        # Yearly consistency across all valid purged/complete rows (post-hoc descriptive).
        all_ok = dedup_elig & (tr_ok_mat[:, e_i] | va_ok_mat[:, e_i] | te_ok_mat[:, e_i])
        yr_pos = 0
        yr_tot = 0
        for yr in sorted(set(years_elig[all_ok].tolist())):
            ym = all_ok & (years_elig == yr)
            rv = gret[ym].astype("float64")
            rv = rv[np.isfinite(rv)]
            if len(rv) >= 5:
                yr_tot += 1
                if float(rv.mean()) > 0.0:
                    yr_pos += 1

        # Unified Stage 2 selection criterion: MATCHED (z_hkd, active_days_min) cooldown-deduplicated baseline!
        # Wide-baseline flags are retained separately for reference.
        scope_tr = "matched" if (np.isfinite(tr_mb_mean) and int(mb["tr_n"]) >= 2) else "unavailable"
        scope_va = "matched" if (np.isfinite(va_mb_mean) and int(mb["va_n"]) >= 2) else "unavailable"
        scope_te = "matched" if (np.isfinite(te_mb_mean) and int(mb["te_n"]) >= 2) else "unavailable"
        wide_tv_pos = (
            np.isfinite(tr_s["excess_gross"]) and tr_s["excess_gross"] > 0
            and np.isfinite(va_s["excess_gross"]) and va_s["excess_gross"] > 0
        )
        wide_passes_mt = bool(np.isfinite(tr_s["t_stat_excess"]) and tr_s["t_stat_excess"] >= mt_bar)
        tv_pos = (
            scope_tr == "matched" and scope_va == "matched"
            and np.isfinite(tr_mexc) and tr_mexc > 0
            and np.isfinite(va_mexc) and va_mexc > 0
        )
        all_pos = bool(tv_pos and scope_te == "matched" and np.isfinite(te_mexc) and te_mexc > 0)
        passes_mt = bool(scope_tr == "matched" and np.isfinite(tr_mt_z) and tr_mt_z >= mt_bar)
        retention = (
            float(te_s["gross_mean"] / tr_s["gross_mean"])
            if (np.isfinite(tr_s["gross_mean"]) and tr_s["gross_mean"] > 0.001 and np.isfinite(te_s["gross_mean"]))
            else np.nan
        )

        top_rows.append({
            "source_tag": source_tag,
            "baseline_scope_train": scope_tr,
            "baseline_scope_val": scope_va,
            "baseline_scope_test": scope_te,
            "exit_label": ecfg["label"],
            "horizon": ecfg["horizon"],
            "profit_take": ecfg["profit_take"],
            "stop_loss": ecfg["stop_loss"],
            "lookback": scfg["lookback"],
            "vr_mode": scfg["vr_mode"],
            "vr_min": scfg["vr_min"],
            "ar_min": scfg["ar_min"],
            "z_hkd": scfg["z_hkd"],
            "active_days_min": scfg["active_days_min"],
            "breakout_mode": scfg["breakout_mode"],
            "close_pos_min": scfg["close_pos_min"],
            "range_20_max": scfg["range_20_max"],
            "persist_5d_min": scfg["persist_5d_min"],
            "ret_5d_max": scfg["ret_5d_max"],
            "ret_20d_min": scfg["ret_20d_min"],
            "rv20_max": scfg["rv20_max"],
            "regime_filter": scfg["regime_filter"],
            "clean_only": bool(scfg["clean_only"]),
            "train_n": tr_s["n"],
            "train_gross_mean": tr_s["gross_mean"],
            "train_baseline_gross": float(base_tr[e_i]),
            "train_matched_baseline_gross": tr_mb_mean,
            "train_excess_gross": tr_s["excess_gross"],
            "train_matched_excess_gross": tr_mexc,
            "train_u_over_ul": tr_s["u_over_ul"],
            "train_timeout_rate": tr_s["timeout_rate"],
            "train_t_stat_excess": tr_s["t_stat_excess"],
            "train_matched_t_stat_excess": tr_mt_z,
            "wide_train_val_pos_splits": bool(wide_tv_pos),
            "wide_passes_mt_bar": wide_passes_mt,
            "passes_mt_bar": passes_mt,
            "val_n": va_s["n"],
            "val_gross_mean": va_s["gross_mean"],
            "val_baseline_gross": float(base_va[e_i]),
            "val_matched_baseline_gross": va_mb_mean,
            "val_excess_gross": va_s["excess_gross"],
            "val_matched_excess_gross": va_mexc,
            "val_u_over_ul": va_s["u_over_ul"],
            "val_timeout_rate": va_s["timeout_rate"],
            "train_val_pos_splits": bool(tv_pos),
            "test_n": te_s["n"],
            "test_gross_mean": te_s["gross_mean"],
            "test_baseline_gross": float(base_te[e_i]),
            "test_matched_baseline_gross": te_mb_mean,
            "test_excess_gross": te_s["excess_gross"],
            "test_matched_excess_gross": te_mexc,
            "test_boot_se": te_boot_se,
            "test_boot_z": te_boot_z,
            "test_ci_lo": te_ci_lo,
            "test_ci_hi": te_ci_hi,
            "test_ci_status": test_ci_status,
            "test_matched_boot_se": te_mboot_se,
            "test_matched_boot_z": te_mboot_z,
            "test_matched_ci_lo": te_mci_lo,
            "test_matched_ci_hi": te_mci_hi,
            "test_matched_ci_status": test_mci_status,
            "test_u_over_ul": te_s["u_over_ul"],
            "test_timeout_rate": te_s["timeout_rate"],
            "all_pos_splits": bool(all_pos),
            "train_to_test_retention": retention,
            "yearly_pos_count": yr_pos,
            "yearly_total_count": yr_tot,
            "params_json": cache_key,
        })

    # Sort STRICTLY on Train+Val matched baseline metrics (zero Test-set leakage!).
    top_df = pd.DataFrame(top_rows)
    if not top_df.empty:
        top_df = top_df.sort_values(
            ["source_tag", "train_val_pos_splits", "passes_mt_bar", "val_matched_excess_gross", "train_matched_t_stat_excess"],
            ascending=[True, False, False, False, False],
            na_position="last",
        ).reset_index(drop=True)
    top_csv = out_dir / "mc_top_strategies.csv"
    top_df.to_csv(top_csv, index=False)

    frontier_rows: list[dict[str, Any]] = []
    for e_i, ecfg in enumerate(exit_grid):
        cnt = int(exit_cnt[e_i])
        frontier_rows.append({
            "exit_label": ecfg["label"],
            "horizon": ecfg["horizon"],
            "profit_take": ecfg["profit_take"],
            "stop_loss": ecfg["stop_loss"],
            "screened_signals": cnt,
            "train_baseline_gross": float(base_tr[e_i]),
            "val_baseline_gross": float(base_va[e_i]),
            "test_baseline_gross": float(base_te[e_i]),
            "mean_gross_across_signals": (float(exit_sum_mean[e_i] / cnt) if cnt > 0 else np.nan),
            "mean_excess_across_signals": (float(exit_sum_exc[e_i] / cnt) if cnt > 0 else np.nan),
            "best_train_excess": (float(exit_best_exc[e_i]) if cnt > 0 and np.isfinite(exit_best_exc[e_i]) else np.nan),
        })
    frontier_df = pd.DataFrame(frontier_rows).sort_values("mean_excess_across_signals", ascending=False, na_position="last")
    frontier_csv = out_dir / "mc_exit_frontier.csv"
    frontier_df.to_csv(frontier_csv, index=False)

    imp_rows: list[dict[str, Any]] = []
    for (param_name, param_val), (cnt, sum_exc, pos_cnt) in param_stats.items():
        if cnt <= 0:
            continue
        imp_rows.append({
            "param": param_name,
            "value": param_val,
            "signal_count": int(cnt),
            "mean_excess_gross": float(sum_exc / cnt),
            "positive_signal_rate": float(pos_cnt / cnt),
        })
    imp_df = pd.DataFrame(imp_rows).sort_values(["param", "mean_excess_gross"], ascending=[True, False]) if imp_rows else pd.DataFrame()
    imp_csv = out_dir / "mc_feature_importance.csv"
    imp_df.to_csv(imp_csv, index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    n_pass_mt = int(top_df["passes_mt_bar"].sum()) if not top_df.empty else 0
    if not top_df.empty:
        mc_rob_mask = (top_df["source_tag"] == "mc_discovered") & top_df["train_val_pos_splits"] & top_df["passes_mt_bar"]
        n_robust = int(mc_rob_mask.sum())
        n_robust_test_pos = int((mc_rob_mask & top_df["test_matched_excess_gross"].gt(0)).sum())
    else:
        n_robust = 0
        n_robust_test_pos = 0
    del ones_elig

    summary = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "dataset_version": bname,
        "policy_version": policy_ver,
        "code_commit": _current_git_commit(),
        "seed": int(seed),
        "n_rows_panel": int(n_rows),
        "n_eligible_rows": int(n_elig),
        "n_signals": int(n_s),
        "n_exits": int(n_e),
        "n_trials_total": int(n_trials_total),
        "n_trials_evaluated": int(n_trials_evaluated),
        "bonferroni_z_bar": round(mt_bar, 4),
        "bonferroni_method": "heuristic_two_sided_bonferroni_alpha_0.05",
        "baseline_scope": "stage1_wide_300k_act8_stage2_matched_z_hkd_active_days_cooldown_deduped",
        "stage2_selection_baseline": "matched_z_hkd_active_days_cooldown_deduped",
        "selection_scope": "train_val_only_holdout_clean",
        "stage1_deduped": True,
        "strict_t1_only": bool(strict_t1_only),
        "delayed_resume_excluded_count": int(delayed_resume_cnt) if strict_t1_only else 0,
        "t_stat_method": "stage1_overlap_complement_stage2_welch_matched_heuristic",
        "ci_method": "paired_moving_block_bootstrap_exact_length",
        "n_boot": int(n_boot),
        "min_train_signals": int(min_train_signals),
        "cooldown_sessions": int(cooldown_sessions),
        "train_end_date": str(train_end),
        "val_start_date": str(val_start),
        "val_end_date": str(val_end),
        "test_start_date": str(test_start),
        "top_k_evaluated": int(len(chosen_pairs)),
        "top_pass_mt_bar": n_pass_mt,
        "robust_discovered_count": n_robust,
        "robust_test_positive_count": n_robust_test_pos,
        "elapsed_seconds": elapsed,
    }
    summary_json = out_dir / "mc_summary.json"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build concise Chinese markdown report.
    def _fp(v: object, signed: bool = False) -> str:
        if v is None or pd.isna(v):
            return "—"
        return f"{float(v)*100:+.2f}%" if signed else f"{float(v)*100:.2f}%"

    md = [
        "# 蒙特卡洛大规模参数挖掘报告（反过拟合 3 段净化切分）",
        "",
        f"- 数据包：`{bname}` (`{policy_ver}` / `{summary['code_commit']}`) | 耗时：**{elapsed}s** | 随机种子：`{seed}`",
        f"- 搜索规模：**{n_s:,}** 组因果入场（**第一阶段已去重**） × **{n_e}** 组障碍退出 = **{n_trials_total:,}** 组理论组合（训练集满足 `≥{min_train_signals}` 样本实际评估：**{n_trials_evaluated:,}** 组）",
        f"- 入场口径：`strict_t1_only={bool(strict_t1_only)}`（排除延迟复牌入场：`{summary['delayed_resume_excluded_count']:,}` 行）",
        f"- 时间切分（严格净化 Purge + **仅用 Train/Val 排序选优**）：训练截止 `{train_end}` | 验证 `{val_start} ~ {val_end}` | 留出测试 `{test_start}+`",
        f"- 基准与筛选：Stage 1 宽基准（`≥30万 & active≥8`）+ 重叠修正补集 SE；**Stage 2 筛选、排序与 `robust_discovered_count` 已统一基于同 `(z_hkd, active_days_min)` 且同冷却去重的匹配基准**（训练集 Welch 两样本 SE、`z ≥ {mt_bar:.2f}` 双侧 Bonferroni 启发式门槛，非形式化 FWER=5% 保证）；宽基准列保留作对照；测试段提供精确长度配对区块 Bootstrap 95% CI（`n_boot={n_boot}`，要求测试日期数 `≥ 2×block_len` 否则记 `insufficient_test_span`） | Train/Val 匹配双正且过门槛：**{n_robust}** 组（其中测试段匹配超额 > 0：**{n_robust_test_pos}** 组）",
        "- 口径警示：所有收益均为**纯毛收益（不含佣金/印花税/滑点，存在退市幸存者偏差）**；宽基准超额包含流动性/活跃度差异，决策请优先对照 `train/val/test_matched_excess_gross` 与 `test_matched_ci_lo/hi`；任何发现均需锁定参数后进入 `live_recorded` 前向验证。",
        "",
        "## 与锚点策略对照 & Top 稳健发现",
        "",
        "| 标签 | 退出障碍 | 关键入场条件 | 训练n/匹配超额 | 验证n/匹配超额 | 测试n/匹配超额 | 宽超额(测试对照) | 测试毛均 | CI状态 | 过门槛 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    if not top_df.empty:
        anchors_df = top_df[top_df["source_tag"] != "mc_discovered"]
        best_mc = top_df[(top_df["source_tag"] == "mc_discovered")].head(15)
        for _, r in pd.concat([anchors_df, best_mc], ignore_index=True).iterrows():
            cond = (
                f"lb={int(r['lookback'])}/{r['vr_mode']} vr≥{r['vr_min']} ar≥{r['ar_min']} "
                f"z≥{int(r['z_hkd']/10000)}w {r['breakout_mode']} p5≥{int(r['persist_5d_min'])} "
                f"rng≤{r['range_20_max']} rv≤{r['rv20_max']} reg={r['regime_filter']}"
            )
            md.append(
                f"| `{r['source_tag']}` | `{r['exit_label']}` | `{cond}` "
                f"| {int(r['train_n'])}/{_fp(r['train_matched_excess_gross'], True)} "
                f"| {int(r['val_n'])}/{_fp(r['val_matched_excess_gross'], True)} "
                f"| {int(r['test_n'])}/{_fp(r['test_matched_excess_gross'], True)} "
                f"| {_fp(r['test_excess_gross'], True)} "
                f"| {_fp(r['test_gross_mean'], True)} "
                f"| `{r.get('test_matched_ci_status', '—')}` "
                f"| {'✅' if bool(r['passes_mt_bar']) else '—'} |"
            )
    report_md = out_dir / "mc_report.md"
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    pbar_mc.finish(f"蒙特卡洛挖掘完成！耗时 {round(time.perf_counter() - t0, 2)}s · 有效评估 {n_trials_evaluated:,} 组")

    return {
        **summary,
        "output_dir": str(out_dir),
        "top_csv": str(top_csv),
        "frontier_csv": str(frontier_csv),
        "importance_csv": str(imp_csv),
        "summary_json": str(summary_json),
        "report_md": str(report_md),
    }
