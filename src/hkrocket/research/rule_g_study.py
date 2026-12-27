from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .exits import CH_BAD_FUTURE, FULL_WINDOW_COMPLETE
from .ml_alpha import (
    _atomic_write_csv,
    _atomic_write_text,
    _enrich_ml_features,
    _event_robustness_stats,
    compute_ratchet_chandelier_exits,
)
from .surge_study import (
    OUTCOME_LOWER_HIT,
    STATUS_BAD_ENTRY,
    STATUS_BAD_FUTURE,
    STATUS_COMPLETE,
    STATUS_GAP_ENTRY,
    STATUS_GAP_WINDOW,
    STATUS_IMMATURE,
    STATUS_INCOMPLETE,
    STATUS_INVALID_BARRIER,
    build_unified_surge_features,
    compute_causal_market_regime,
    compute_vectorized_triple_barrier_and_speed,
    deduplicate_causal_mask,
    validate_bundle_dir,
)

LOG = logging.getLogger(__name__)

RULE_G_STUDY_SCHEMA_VERSION = "2.2.0"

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

ADV20_TIERS_DISJOINT: tuple[tuple[str, float, float], ...] = (
    ("adv20_<1m", 0.0, 1_000_000.0),
    ("adv20_1m_3m", 1_000_000.0, 3_000_000.0),
    ("adv20_3m_10m", 3_000_000.0, 10_000_000.0),
    ("adv20_>=10m", 10_000_000.0, math.inf),
)

LIQ_TIERS_CUMULATIVE: tuple[tuple[str, float, float], ...] = (
    ("amt_>=1m", 1_000_000.0, math.inf),
    ("amt_>=3m", 3_000_000.0, math.inf),
    ("amt_>=10m", 10_000_000.0, math.inf),
)

MID_HIGH_TIERS: frozenset[str] = frozenset({"amt_3m_10m", "amt_>=10m"})
COST_BPS_SCENARIOS: tuple[int, ...] = (0, 40, 60, 80, 150, 250)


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
    calendar_dates: np.ndarray | list[date] | None = None,
    block_len: int = 30,
    n_boot: int = 10_000,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Calendar-aligned circular paired moving-block bootstrap using ONE shared draw batch.

    - Places daily mean differences ``mean_a[d] - mean_b[d]`` onto the full split trading
      calendar and wraps circularly so every calendar day receives equal sampling weight.
    - Generates ``n_boot`` vectorized block draws once, returning:
      1. Percentile 95% CI from ``boot_means``.
      2. ``p_two_sided`` (equal-tailed: ``2 * min(p_lo, p_hi)``, minimum resolution ``2/(B+1)``).
      3. ``p_centered`` (symmetric centered check, minimum resolution ``1/(B+1)``).
    - Also reports ``event_diff_mean`` separately from ``diff_mean`` (daily-mean estimand).
    """
    empty = {
        "diff_mean": float("nan"),
        "event_diff_mean": float("nan"),
        "ci95_lo": float("nan"),
        "ci95_hi": float("nan"),
        "p_two_sided": float("nan"),
        "p_centered": float("nan"),
        "n_days": 0,
        "n_calendar_days": 0,
        "n_boot_valid": 0,
        "p_min_equal_tailed_actual": float("nan"),
    }
    fa = np.isfinite(vals_a)
    fb = np.isfinite(vals_b)
    if not fa.any() or not fb.any():
        return empty

    event_diff = float(np.mean(vals_a[fa]) - np.mean(vals_b[fb]))
    sa = pd.Series(vals_a[fa], index=dates_a[fa]).groupby(level=0).mean()
    sb = pd.Series(vals_b[fb], index=dates_b[fb]).groupby(level=0).mean()
    common = sa.index.intersection(sb.index).sort_values()
    n_common = len(common)
    if n_common < 2:
        return {
            **empty,
            "diff_mean": event_diff if n_common == 0 else float((sa.loc[common] - sb.loc[common]).mean()),
            "event_diff_mean": event_diff,
            "n_days": int(n_common),
            "n_calendar_days": int(len(calendar_dates)) if calendar_dates is not None else int(n_common),
        }

    diff_s = sa.loc[common] - sb.loc[common]
    obs_diff = float(diff_s.mean())

    if calendar_dates is not None and len(calendar_dates) > 0:
        cal_idx = pd.Index(sorted(set(calendar_dates)))
        aligned = diff_s.reindex(cal_idx).to_numpy(dtype="float64")
    else:
        aligned = diff_s.to_numpy(dtype="float64")
    n_cal = len(aligned)
    eff_b = min(int(block_len), n_cal)
    if eff_b < 2 or n_common < 2 * min(int(block_len), n_common):
        return {
            "diff_mean": obs_diff,
            "event_diff_mean": event_diff,
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "p_two_sided": float("nan"),
            "p_centered": float("nan"),
            "n_days": int(n_common),
            "n_calendar_days": int(n_cal),
            "n_boot_valid": 0,
            "p_min_equal_tailed_actual": float("nan"),
        }

    # Circular wrap gives every trading day equal 1/n_cal inclusion weight (no boundary attenuation).
    ext = np.concatenate([aligned, aligned[: eff_b - 1]])
    valid_mask = np.isfinite(ext).astype("float64")
    vals_zero = np.where(np.isfinite(ext), ext, 0.0)
    val_cs = np.concatenate(([0.0], np.cumsum(vals_zero)))
    cnt_cs = np.concatenate(([0.0], np.cumsum(valid_mask)))
    blk_val = val_cs[eff_b : eff_b + n_cal] - val_cs[:n_cal]
    blk_cnt = cnt_cs[eff_b : eff_b + n_cal] - cnt_cs[:n_cal]

    n_full_blocks = n_cal // eff_b
    tail_len = n_cal - n_full_blocks * eff_b
    b_total = int(n_boot)
    boot_means = np.empty(b_total, dtype="float64")

    chunk = 2000
    pos = 0
    while pos < b_total:
        m = min(chunk, b_total - pos)
        if n_full_blocks > 0:
            st = rng.integers(0, n_cal, size=(m, n_full_blocks))
            s_val = blk_val[st].sum(axis=1)
            s_cnt = blk_cnt[st].sum(axis=1)
        else:
            s_val = np.zeros(m, dtype="float64")
            s_cnt = np.zeros(m, dtype="float64")
        if tail_len > 0:
            t_st = rng.integers(0, n_cal, size=m)
            s_val = s_val + (val_cs[t_st + tail_len] - val_cs[t_st])
            s_cnt = s_cnt + (cnt_cs[t_st + tail_len] - cnt_cs[t_st])
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_means[pos : pos + m] = np.where(s_cnt > 0.0, s_val / s_cnt, np.nan)
        pos += m

    ok_boots = boot_means[np.isfinite(boot_means)]
    if ok_boots.size < max(10, int(0.5 * b_total)):
        return {
            "diff_mean": obs_diff,
            "event_diff_mean": event_diff,
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "p_two_sided": float("nan"),
            "p_centered": float("nan"),
            "n_days": int(n_common),
            "n_calendar_days": int(n_cal),
            "n_boot_valid": int(ok_boots.size),
            "p_min_equal_tailed_actual": float("nan"),
        }

    lo = float(np.percentile(ok_boots, 2.5))
    hi = float(np.percentile(ok_boots, 97.5))
    b_eff = float(ok_boots.size)
    p_lo = (np.sum(ok_boots <= 0.0) + 1.0) / (b_eff + 1.0)
    p_hi = (np.sum(ok_boots >= 0.0) + 1.0) / (b_eff + 1.0)
    p_eq_tail = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    p_centered = float((np.sum(np.abs(ok_boots - obs_diff) >= abs(obs_diff)) + 1.0) / (b_eff + 1.0))

    return {
        "diff_mean": obs_diff,
        "event_diff_mean": event_diff,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "p_two_sided": p_eq_tail,
        "p_centered": p_centered,
        "n_days": int(n_common),
        "n_calendar_days": int(n_cal),
        "n_boot_valid": int(ok_boots.size),
        "p_min_equal_tailed_actual": float(2.0 / (b_eff + 1.0)),
    }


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
    """Unconstrained same-day, same-pool capacity-matched random selection distribution."""
    rng = np.random.default_rng(int(seed))
    valid_cand = cand_mask & np.isfinite(ret_vals)
    valid_pool = pool_mask & np.isfinite(ret_vals)
    if not valid_cand.any() or not valid_pool.any():
        return {"mean": float("nan"), "p05": float("nan"), "p95": float("nan"), "empirical_pct": float("nan"), "obs_mean": float("nan")}

    cand_counts = pd.Series(valid_cand.astype(np.int64), index=dates).groupby(level=0).sum()
    cand_counts = cand_counts[cand_counts > 0]
    pool_by_date: dict[object, list[float]] = {}
    for idx in np.flatnonzero(valid_pool):
        d = dates[idx]
        if d in cand_counts.index:
            pool_by_date.setdefault(d, []).append(float(ret_vals[idx]))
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
                tot += float(np.sum(rng.choice(arr, size=k, replace=False)))
        sim_means[s_i] = tot / total_draw

    emp_pct = float(np.mean(sim_means <= obs_mean))
    return {
        "mean": float(np.mean(sim_means)),
        "p05": float(np.percentile(sim_means, 5)),
        "p95": float(np.percentile(sim_means, 95)),
        "empirical_pct": emp_pct,
        "obs_mean": obs_mean,
    }


def _observed_overlap_share(mask: np.ndarray, sidx_arr: np.ndarray, code_id_arr: np.ndarray, horizon: int) -> float:
    """Fraction of fired events whose stock already had a signal within ``< horizon`` prior sessions."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return float("nan")
    cids = code_id_arr[idx]
    sids = sidx_arr[idx]
    order = np.lexsort((sids, cids))
    c_s = cids[order]
    s_s = sids[order]
    same = c_s[1:] == c_s[:-1]
    ov = int(np.sum(same & ((s_s[1:] - s_s[:-1]) < int(horizon))))
    return float(ov / idx.size)


def _constrained_random_mean_dist(
    cand_mask: np.ndarray,
    pool_mask: np.ndarray,
    dates: np.ndarray,
    sidx_arr: np.ndarray,
    code_id_arr: np.ndarray,
    ret_vals: np.ndarray,
    *,
    cooldown_sessions: int = 10,
    horizon: int = 30,
    n_seeds: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Same-day, same-pool capacity-matched random baseline enforcing per-stock cooldown."""
    empty = {
        "mean": float("nan"),
        "p05": float("nan"),
        "p95": float("nan"),
        "empirical_pct": float("nan"),
        "mean_valid_n": 0.0,
        "target_valid_n": 0,
        "fill_rate": float("nan"),
        "overlap_share": float("nan"),
        "obs_overlap_share": float("nan"),
    }
    valid_cand = cand_mask & np.isfinite(ret_vals)
    valid_pool = pool_mask & np.isfinite(ret_vals)
    if not valid_cand.any() or not valid_pool.any():
        return empty

    cand_idx = np.flatnonzero(valid_cand)
    cnt_by_sidx: dict[int, int] = {}
    for idx in cand_idx:
        si = int(sidx_arr[idx])
        cnt_by_sidx[si] = cnt_by_sidx.get(si, 0) + 1
    active_sidx = sorted(cnt_by_sidx.keys())

    pool_cids_by_s: dict[int, list[int]] = {}
    pool_rets_by_s: dict[int, list[float]] = {}
    max_cid = 0
    for idx in np.flatnonzero(valid_pool):
        si = int(sidx_arr[idx])
        if si in cnt_by_sidx:
            cid = int(code_id_arr[idx])
            if cid > max_cid:
                max_cid = cid
            pool_cids_by_s.setdefault(si, []).append(cid)
            pool_rets_by_s.setdefault(si, []).append(float(ret_vals[idx]))

    day_data = [
        (
            si,
            int(cnt_by_sidx[si]),
            np.asarray(pool_cids_by_s[si], dtype="int64"),
            np.asarray(pool_rets_by_s[si], dtype="float64"),
        )
        for si in active_sidx
        if si in pool_cids_by_s and len(pool_cids_by_s[si]) > 0
    ]
    if not day_data:
        return empty

    obs_mean = float(np.mean(ret_vals[valid_cand]))
    obs_ov = _observed_overlap_share(valid_cand, sidx_arr, code_id_arr, horizon)
    target_n = sum(k_req for _, k_req, _, _ in day_data)
    rng = np.random.default_rng(int(seed))
    cd = int(cooldown_sessions)
    hz = int(horizon)
    sim_means = np.full(int(n_seeds), np.nan, dtype="float64")
    sim_counts = np.zeros(int(n_seeds), dtype="float64")
    sim_overlaps = np.zeros(int(n_seeds), dtype="float64")
    last_fire = np.empty(max_cid + 1, dtype="int64")
    sentinel = -10**9

    for s_i in range(int(n_seeds)):
        last_fire.fill(sentinel)
        tot = 0.0
        n_ok = 0
        n_ov = 0
        for si, k_req, cids, rets in day_data:
            plen = cids.size
            if cd <= 1:
                pick_arr = np.arange(plen) if k_req >= plen else rng.choice(plen, size=k_req, replace=False)
            elif k_req <= plen // 3 and plen >= 16:
                picked: list[int] = []
                seen_pos: set[int] = set()
                max_tries = max(20, k_req * 6)
                tries = 0
                while len(picked) < k_req and tries < max_tries:
                    p = int(rng.integers(0, plen))
                    tries += 1
                    if p in seen_pos:
                        continue
                    seen_pos.add(p)
                    if (si - int(last_fire[cids[p]])) >= cd:
                        picked.append(p)
                if len(picked) < k_req:
                    elig = np.flatnonzero((si - last_fire[cids]) >= cd)
                    if seen_pos:
                        elig = elig[~np.isin(elig, list(seen_pos), assume_unique=True)]
                    need = k_req - len(picked)
                    if elig.size <= need:
                        picked.extend(elig.tolist())
                    else:
                        picked.extend(rng.choice(elig, size=need, replace=False).tolist())
                pick_arr = np.asarray(picked, dtype="int64")
            else:
                elig = np.flatnonzero((si - last_fire[cids]) >= cd)
                pick_arr = elig if elig.size <= k_req else rng.choice(elig, size=k_req, replace=False)

            if pick_arr.size:
                p_cids = cids[pick_arr]
                n_ov += int(np.sum((si - last_fire[p_cids]) < hz))
                last_fire[p_cids] = si
                tot += float(np.sum(rets[pick_arr]))
                n_ok += int(pick_arr.size)

        if n_ok > 0:
            sim_means[s_i] = tot / n_ok
            sim_counts[s_i] = float(n_ok)
            sim_overlaps[s_i] = float(n_ov) / float(n_ok)

    fin_mask = np.isfinite(sim_means)
    fin_m = sim_means[fin_mask]
    if fin_m.size == 0:
        return empty
    mean_vn = float(np.mean(sim_counts[fin_mask]))
    return {
        "mean": float(np.mean(fin_m)),
        "p05": float(np.percentile(fin_m, 5)),
        "p95": float(np.percentile(fin_m, 95)),
        "empirical_pct": float(np.mean(fin_m <= obs_mean)),
        "mean_valid_n": mean_vn,
        "target_valid_n": int(target_n),
        "fill_rate": float(mean_vn / target_n) if target_n > 0 else float("nan"),
        "overlap_share": float(np.mean(sim_overlaps[fin_mask])),
        "obs_overlap_share": obs_ov,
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
    tb_right_cens: np.ndarray,
    ch_right_cens: np.ndarray,
    ch_partial_after_exit: np.ndarray,
) -> dict[str, float]:
    n_sig = int(mask.sum())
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
        "n_mfe_full": int(len(sub_mfe_f)),
        "tb_coverage_rate": float(len(sub_tb) / n_sig) if n_sig > 0 else float("nan"),
        "ch_coverage_rate": float(len(sub_ch) / n_sig) if n_sig > 0 else float("nan"),
        "n_right_censored_tb": int((mask & tb_right_cens).sum()),
        "n_right_censored_ch": int((mask & ch_right_cens).sum()),
        "n_ch_partial_after_exit": int((mask & ch_partial_after_exit).sum()),
        "fixed_tb_gross_mean": float(tb_stats["mean"]),
        "fixed_tb_top1_trimmed_mean": float(tb_stats["trim1_mean"]),
        "fixed_tb_gross_median": float(tb_stats["median"]),
        "chandelier_gross_mean": float(ch_stats["mean"]),
        "chandelier_top1_trimmed_mean": float(ch_stats["trim1_mean"]),
        "chandelier_gross_median": float(ch_stats["median"]),
        "touch_30_rate": float(np.mean(sub_mfe_f >= 0.30)) if len(sub_mfe_f) else float("nan"),
        "touch_50_rate": float(np.mean(sub_mfe_f >= 0.50)) if len(sub_mfe_f) else float("nan"),
        "lower_hit_rate": float(np.mean(sub_lo)) if len(sub_lo) else float("nan"),
        "mfe_until_exit_mean": float(np.mean(sub_mfe_e)) if len(sub_mfe_e) else float("nan"),
        "mae_until_exit_mean": float(np.mean(sub_mae_e)) if len(sub_mae_e) else float("nan"),
        "mfe_full_mean": float(np.mean(sub_mfe_f)) if len(sub_mfe_f) else float("nan"),
        "mae_full_mean": float(np.mean(sub_mae_f)) if len(sub_mae_f) else float("nan"),
    }


def _classify_label_status_row(
    population: str,
    split: str,
    liquidity_tier: str,
    mask: np.ndarray,
    tb_st: np.ndarray,
    tb_ret: np.ndarray,
    ch_lab_st: np.ndarray,
    ch_fw_st: np.ndarray,
    ch_ret: np.ndarray,
) -> dict:
    """Mutually exclusive partition of ALL signals for BOTH Fixed-TB and Chandelier.

    Hard-asserts ``n_tb_unclassified == 0`` and ``n_ch_unclassified == 0``.
    """
    n_sig = int(mask.sum())
    t_st = tb_st[mask]
    t_fin = np.isfinite(tb_ret[mask])
    c_ls = ch_lab_st[mask]
    c_fs = ch_fw_st[mask]
    c_fin = np.isfinite(ch_ret[mask])

    tb_comp = (t_st == STATUS_COMPLETE) & t_fin
    tb_imm = t_st == STATUS_IMMATURE
    tb_ge = t_st == STATUS_GAP_ENTRY
    tb_be = t_st == STATUS_BAD_ENTRY
    tb_gw = t_st == STATUS_GAP_WINDOW
    tb_inc = t_st == STATUS_INCOMPLETE
    tb_bf = t_st == STATUS_BAD_FUTURE
    tb_ib = t_st == STATUS_INVALID_BARRIER
    tb_uncl = ~(tb_comp | tb_imm | tb_ge | tb_be | tb_gw | tb_inc | tb_bf | tb_ib)

    ch_c_full = (c_ls == STATUS_COMPLETE) & c_fin & (c_fs == FULL_WINDOW_COMPLETE)
    ch_c_part = (c_ls == STATUS_COMPLETE) & c_fin & (c_fs == "partial_after_exit")
    ch_c_bad = (c_ls == STATUS_COMPLETE) & c_fin & (c_fs == "bad_bar_after_exit")
    ch_c_gap = (c_ls == STATUS_COMPLETE) & c_fin & (c_fs == "gap_after_exit")
    ch_rc = (~c_fin) & np.isin(c_fs, (STATUS_IMMATURE, STATUS_INCOMPLETE, "open_partial"))
    ch_del = (~c_fin) & (c_fs == "delayed_resume_excluded")
    ch_be = (~c_fin) & (c_fs == STATUS_BAD_ENTRY)
    ch_gb = (~c_fin) & (c_fs == "gap_before_exit")
    ch_bb = (~c_fin) & (c_fs == "bad_bar_before_exit")
    ch_uncl = ~(ch_c_full | ch_c_part | ch_c_bad | ch_c_gap | ch_rc | ch_del | ch_be | ch_gb | ch_bb)

    n_tb_uncl = int(tb_uncl.sum())
    n_ch_uncl = int(ch_uncl.sum())
    if n_tb_uncl != 0 or n_ch_uncl != 0:
        bad_tb = sorted(set(str(x) for x in t_st[tb_uncl][:5]))
        bad_ch = sorted(set(f"{ls}/{fs}" for ls, fs in zip(c_ls[ch_uncl][:5], c_fs[ch_uncl][:5])))
        raise AssertionError(
            f"Label status partition failed for ({population}, {split}, {liquidity_tier}): "
            f"tb_unclassified={n_tb_uncl} ({bad_tb}), ch_unclassified={n_ch_uncl} ({bad_ch})"
        )

    tb_total = int(
        tb_comp.sum() + tb_imm.sum() + tb_ge.sum() + tb_be.sum()
        + tb_gw.sum() + tb_inc.sum() + tb_bf.sum() + tb_ib.sum() + n_tb_uncl
    )
    ch_total = int(
        ch_c_full.sum() + ch_c_part.sum() + ch_c_bad.sum() + ch_c_gap.sum()
        + ch_rc.sum() + ch_del.sum() + ch_be.sum() + ch_gb.sum() + ch_bb.sum() + n_ch_uncl
    )
    if tb_total != n_sig or ch_total != n_sig:
        raise AssertionError(
            f"Label status sum mismatch for ({population}, {split}, {liquidity_tier}): "
            f"n_signals={n_sig}, tb_sum={tb_total}, ch_sum={ch_total}"
        )

    n_tb_ok = int(tb_comp.sum())
    n_ch_ok = int(ch_c_full.sum() + ch_c_part.sum() + ch_c_bad.sum() + ch_c_gap.sum())
    return {
        "population": population,
        "split": split,
        "liquidity_tier": liquidity_tier,
        "n_signals": n_sig,
        "tb_coverage_rate": float(n_tb_ok / n_sig) if n_sig > 0 else float("nan"),
        "n_tb_complete": n_tb_ok,
        "n_tb_right_censored": int(tb_imm.sum()),
        "n_tb_gap_entry": int(tb_ge.sum()),
        "n_tb_invalid_entry": int(tb_be.sum()),
        "n_tb_gap_window": int(tb_gw.sum()),
        "n_tb_incomplete_window": int(tb_inc.sum()),
        "n_tb_invalid_future": int(tb_bf.sum()),
        "n_tb_invalid_barrier": int(tb_ib.sum()),
        "n_tb_unclassified": n_tb_uncl,
        "ch_coverage_rate": float(n_ch_ok / n_sig) if n_sig > 0 else float("nan"),
        "n_ch_complete_full": int(ch_c_full.sum()),
        "n_ch_complete_partial_after_exit": int(ch_c_part.sum()),
        "n_ch_complete_bad_bar_after_exit": int(ch_c_bad.sum()),
        "n_ch_complete_gap_after_exit": int(ch_c_gap.sum()),
        "n_ch_right_censored": int(ch_rc.sum()),
        "n_ch_delayed_resume_excluded": int(ch_del.sum()),
        "n_ch_invalid_entry": int(ch_be.sum()),
        "n_ch_gap_before_exit": int(ch_gb.sum()),
        "n_ch_bad_bar_before_exit": int(ch_bb.sum()),
        "n_ch_unclassified": n_ch_uncl,
    }


def _diagnose_bad_bars(
    panel: pd.DataFrame,
    rule_g_dedup: np.ndarray,
    tb_st: np.ndarray,
    ch_lab_st: np.ndarray,
    split_masks: list[tuple[str, np.ndarray]],
    amt: np.ndarray,
    *,
    horizon: int,
    fixed_pt: float,
    fixed_sl: float,
    price_prefix: str = "tr_",
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Diagnose exact root causes, unique bad bars vs window hits, and worst dates.

    Strictly indexes forward bars by XHKG ``session_index`` within ``[sig_sidx + 1, sig_sidx + horizon]``
    (never crossing suspension gaps by raw row offset). Also evaluates a strictly observational
    close-clamp sensitivity that clamps ONLY ``close`` into ``[low, high]`` (preserving original
    ``high`` / ``low`` unchanged, and using clamped ``close`` at timeout) when
    ``abs(close - edge) / edge <= 0.01`` and ``volume > 0``, WITHOUT altering frozen ``exits.py``.
    """
    n = len(panel)
    opens = _safe_num_col(panel, f"{price_prefix}open")
    highs = _safe_num_col(panel, f"{price_prefix}high")
    lows = _safe_num_col(panel, f"{price_prefix}low")
    closes = _safe_num_col(panel, f"{price_prefix}close")
    raw_opens = _safe_num_col(panel, "raw_open")
    raw_highs = _safe_num_col(panel, "raw_high")
    raw_lows = _safe_num_col(panel, "raw_low")
    raw_closes = _safe_num_col(panel, "raw_close")
    vols = _safe_num_col(panel, "volume")
    prov_arr = (
        panel["provider_used"].fillna("").astype(str).to_numpy()
        if "provider_used" in panel.columns
        else np.full(n, "", dtype=object)
    )
    sidx = panel["session_index"].to_numpy(dtype="int64")
    dates = panel["trade_date"].to_numpy()
    codes = panel["stock_code"].astype(str).to_numpy()

    def _bar_reason(o: float, h: float, lo: float, c: float, v: float) -> str:
        if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(lo) and math.isfinite(c) and math.isfinite(v)):
            return "nan_or_non_positive"
        if o <= 0.0 or h <= 0.0 or lo <= 0.0 or c <= 0.0:
            return "nan_or_non_positive"
        if h < lo:
            return "high_lt_low"
        if v <= 0.0:
            return "zero_volume"
        open_out = (o > h) or (o < lo)
        if open_out:
            return "open_outside_hl"
        if c > h:
            return "close_outside_hl_le_1pct" if (c - h) / h <= 0.01 else "close_outside_hl_gt_1pct"
        if c < lo:
            return "close_outside_hl_le_1pct" if (lo - c) / lo <= 0.01 else "close_outside_hl_gt_1pct"
        return "valid"

    def _sim_tb_clamped(sig_pos: int) -> float | None:
        if sig_pos + horizon >= n:
            return None
        sig_code = codes[sig_pos]
        sig_s = int(sidx[sig_pos])
        if codes[sig_pos + 1] != sig_code or int(sidx[sig_pos + 1]) != sig_s + 1:
            return None
        if codes[sig_pos + horizon] != sig_code or int(sidx[sig_pos + horizon]) != sig_s + horizon:
            return None
        eo = opens[sig_pos + 1]
        if not (math.isfinite(eo) and eo > 0.0):
            return None
        upper = eo * (1.0 + fixed_pt)
        lower = eo * (1.0 + fixed_sl)
        last_c = float("nan")
        for k in range(1, horizon + 1):
            p = sig_pos + k
            if codes[p] != sig_code or int(sidx[p]) != sig_s + k:
                return None
            o_k, h_k, l_k, c_k, v_k = opens[p], highs[p], lows[p], closes[p], vols[p]
            rsn = _bar_reason(o_k, h_k, l_k, c_k, v_k)
            if rsn not in ("valid", "close_outside_hl_le_1pct"):
                return None
            # Truly clamp close into [low, high] WITHOUT expanding high/low!
            c_eff = min(h_k, max(l_k, c_k)) if rsn == "close_outside_hl_le_1pct" else c_k
            last_c = c_eff
            if k > 1 and o_k >= upper:
                return float(o_k / eo - 1.0)
            if k > 1 and o_k <= lower:
                return float(o_k / eo - 1.0)
            if h_k >= upper and l_k <= lower:
                return float(fixed_sl)
            if h_k >= upper:
                return float(fixed_pt)
            if l_k <= lower:
                return float(fixed_sl)
        return float(last_c / eo - 1.0) if math.isfinite(last_c) else None

    bad_sig_mask = rule_g_dedup & ((tb_st == STATUS_BAD_FUTURE) | (ch_lab_st == CH_BAD_FUTURE))
    date_hit_counter: Counter[str] = Counter()
    date_unique_bars: dict[str, set[tuple[str, str]]] = {}
    detail_map: dict[tuple[str, str, str], dict] = {}
    rows: list[dict] = []

    for sp_name, sp_mask in split_masks:
        for tier_name, lo_t, hi_t in (("all", 1_000_000.0, math.inf), *LIQ_TIERS_DISJOINT):
            sub_idx = np.flatnonzero(bad_sig_mask & sp_mask & _tier_mask(amt, lo_t, hi_t))
            bar_counts: Counter[str] = Counter()
            unique_bars_by_rsn: dict[str, set[tuple[str, str]]] = {}
            sig_counts: Counter[str] = Counter()
            sig_only_counts: Counter[str] = Counter()
            clamped_rets: list[float] = []
            for pos in sub_idx.tolist():
                seen_reasons: set[str] = set()
                sig_code = codes[pos]
                sig_s = int(sidx[pos])
                is_tb_bad = bool(tb_st[pos] == STATUS_BAD_FUTURE)
                is_ch_bad = bool(ch_lab_st[pos] == CH_BAD_FUTURE)
                end_p = min(n, pos + horizon + 1)
                for p in range(pos + 1, end_p):
                    if codes[p] != sig_code or (int(sidx[p]) - sig_s) > horizon:
                        break
                    rsn = _bar_reason(opens[p], highs[p], lows[p], closes[p], vols[p])
                    if rsn != "valid":
                        dt_s = str(dates[p])
                        bar_counts[rsn] += 1
                        unique_bars_by_rsn.setdefault(rsn, set()).add((sig_code, dt_s))
                        seen_reasons.add(rsn)
                        if tier_name == "all":
                            dkey = (sig_code, dt_s, rsn)
                            rec = detail_map.get(dkey)
                            if rec is None:
                                rec = {
                                    "stock_code": sig_code,
                                    "trade_date": dt_s,
                                    "bad_bar_reason": rsn,
                                    "splits": {sp_name},
                                    "raw_open": raw_opens[p],
                                    "raw_high": raw_highs[p],
                                    "raw_low": raw_lows[p],
                                    "raw_close": raw_closes[p],
                                    "tr_open": opens[p],
                                    "tr_high": highs[p],
                                    "tr_low": lows[p],
                                    "tr_close": closes[p],
                                    "volume": vols[p],
                                    "amount": amt[p],
                                    "provider_used": str(prov_arr[p]),
                                    "rule_g_window_hits": 0,
                                    "n_tb_bad_future_windows": 0,
                                    "n_ch_bad_future_windows": 0,
                                }
                                detail_map[dkey] = rec
                            else:
                                rec["splits"].add(sp_name)
                            rec["rule_g_window_hits"] += 1
                            if is_tb_bad:
                                rec["n_tb_bad_future_windows"] += 1
                            if is_ch_bad:
                                rec["n_ch_bad_future_windows"] += 1
                            if rsn != "zero_volume":
                                k_dr = f"{dt_s}:{rsn}"
                                date_hit_counter[k_dr] += 1
                                date_unique_bars.setdefault(k_dr, set()).add((sig_code, dt_s))
                for rsn in seen_reasons:
                    sig_counts[rsn] += 1
                if len(seen_reasons) == 1:
                    only_r = next(iter(seen_reasons))
                    sig_only_counts[only_r] += 1
                if seen_reasons == {"close_outside_hl_le_1pct"} and is_tb_bad:
                    rc = _sim_tb_clamped(pos)
                    if rc is not None and math.isfinite(rc):
                        clamped_rets.append(rc)

            total_bad = int(len(sub_idx))
            for rsn in (
                "zero_volume",
                "close_outside_hl_le_1pct",
                "close_outside_hl_gt_1pct",
                "open_outside_hl",
                "high_lt_low",
                "nan_or_non_positive",
            ):
                if sig_counts[rsn] == 0 and total_bad == 0:
                    continue
                rows.append({
                    "split": sp_name,
                    "liquidity_tier": tier_name,
                    "bad_bar_reason": rsn,
                    "total_bad_signals_in_slice": total_bad,
                    "signals_affected": int(sig_counts[rsn]),
                    "signals_affected_only_this_reason": int(sig_only_counts[rsn]),
                    "unique_bad_bars": int(len(unique_bars_by_rsn.get(rsn, set()))),
                    "bad_bars_encountered": int(bar_counts[rsn]),
                    "close_clamp_1pct_only_recoverable_n": int(len(clamped_rets)) if rsn == "close_outside_hl_le_1pct" else 0,
                    "close_clamp_1pct_only_tb_mean": (
                        float(np.mean(clamped_rets))
                        if (rsn == "close_outside_hl_le_1pct" and clamped_rets)
                        else float("nan")
                    ),
                })

    detail_rows: list[dict] = []
    for rec in detail_map.values():
        detail_rows.append({
            "stock_code": rec["stock_code"],
            "trade_date": rec["trade_date"],
            "bad_bar_reason": rec["bad_bar_reason"],
            "splits": ",".join(sorted(rec["splits"])),
            "raw_open": rec["raw_open"],
            "raw_high": rec["raw_high"],
            "raw_low": rec["raw_low"],
            "raw_close": rec["raw_close"],
            "tr_open": rec["tr_open"],
            "tr_high": rec["tr_high"],
            "tr_low": rec["tr_low"],
            "tr_close": rec["tr_close"],
            "volume": rec["volume"],
            "amount": rec["amount"],
            "provider_used": rec["provider_used"],
            "rule_g_window_hits": int(rec["rule_g_window_hits"]),
            "n_tb_bad_future_windows": int(rec["n_tb_bad_future_windows"]),
            "n_ch_bad_future_windows": int(rec["n_ch_bad_future_windows"]),
        })
    detail_cols = [
        "stock_code", "trade_date", "bad_bar_reason", "splits",
        "raw_open", "raw_high", "raw_low", "raw_close",
        "tr_open", "tr_high", "tr_low", "tr_close",
        "volume", "amount", "provider_used",
        "rule_g_window_hits", "n_tb_bad_future_windows", "n_ch_bad_future_windows",
    ]
    bad_bar_rows_df = (
        pd.DataFrame(detail_rows, columns=detail_cols)
        .sort_values(["rule_g_window_hits", "trade_date", "stock_code"], ascending=[False, False, True])
        .reset_index(drop=True)
        if detail_rows
        else pd.DataFrame(columns=detail_cols)
    )

    worst_dates = [
        {
            "date_and_reason": k,
            "unique_bad_bars": int(len(date_unique_bars.get(k, set()))),
            "bad_bar_hits_in_rule_g": int(v),
        }
        for k, v in date_hit_counter.most_common(15)
    ]
    return pd.DataFrame(rows), bad_bar_rows_df, worst_dates


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _prepend_provenance(df: pd.DataFrame, run_id: str, dataset_version: str, policy_version: str, code_commit: str) -> pd.DataFrame:
    out = df.copy()
    prov = {
        "run_id": run_id,
        "dataset_version": dataset_version,
        "policy_version": policy_version,
        "code_commit": code_commit,
    }
    for k, v in reversed(list(prov.items())):
        if k in out.columns:
            out.drop(columns=[k], inplace=True)
        out.insert(0, k, v)
    return out


def _current_git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=5).decode("utf-8", errors="ignore").strip() or "unknown"
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="ignore").strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def _promote_staging_dir(stage_dir: Path, out_dir: Path) -> None:
    """Promote completed staging directory into ``out_dir`` without leaving mixed old/new files."""
    if not out_dir.exists():
        os.replace(stage_dir, out_dir)
        return
    bak_dir = out_dir.parent / f".{out_dir.name}.bak.{os.getpid()}"
    if bak_dir.exists():
        shutil.rmtree(bak_dir)
    os.replace(out_dir, bak_dir)
    try:
        os.replace(stage_dir, out_dir)
    except Exception:
        if not out_dir.exists() and bak_dir.exists():
            os.replace(bak_dir, out_dir)
        raise
    shutil.rmtree(bak_dir, ignore_errors=True)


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
    n_boot: int = 10_000,
    n_random_seeds: int = 200,
    seed: int = 42,
    allow_non_ordinary: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    _panel_override: pd.DataFrame | None = None,
    _sidx_to_date_override: dict[int, date] | None = None,
    _regime_override: pd.DataFrame | None = None,
) -> dict:
    """Stage A v2.2.0 Rule G attribution, label-status audit, ADV20 matrix, and template study.

    Key statistical invariants (preserves v2.1.1 fixes plus v2.2.0 audit upgrades):
    - Pure calendar-horizon Discovery purge (``sidx + horizon < holdout_sidx``), eliminating the
      asymmetric ``full_window_end_date=None`` drop bias on pre-Holdout bad/gap bars.
    - Full mutually exclusive label-status reconciliation (``n_unclassified == 0`` asserted for
      every slice across BOTH Fixed-TB and Chandelier), dual bad-bar counting (unique bad bars
      vs window exposure hits), and row-level ``rule_g_bad_bar_rows.csv`` attribution.
    - Circular moving-block bootstrap with shared draw batch, split ``p_min_centered`` vs
      ``p_min_equal_tailed`` resolution fields, separate ``n_boot_valid_tb`` / ``n_boot_valid_ch``
      diagnostics, and zero hardcoded ``p=1.0`` placeholders.
    - Cooldown-constrained random baseline reported alongside legacy unconstrained baseline,
      with ``overlap_share`` and ``fill_rate`` surfaced directly in Markdown report tables.
    - Structural pre-signal ``amount_median_20`` (ADV20) x signal-day ``amount`` matrix.
    - Clean multiple-testing families: ``H8_RULE_G_REF`` excluded from candidate selection/F4;
      ``leave_one_out`` and ``single_condition`` BH q-values computed separately and both shown
      in Markdown alongside disjoint-tier F3 Discovery gap results.
    - Atomic staging-directory promotion with ``0o644`` file perms, ``-dirty`` git marker
      (ignoring untracked files), and fail-closed bundle SHA256 verification.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    out_dir = Path(output_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging.", dir=out_dir.parent))
    os.chmod(stage_dir, 0o755)
    total_steps = 8

    def _prog(step: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(step, total_steps, msg)

    try:
        ordinary_only_flag: bool | None = None
        input_manifest_sha256 = ""
        verified_bundle_sha256 = False
        if _panel_override is not None and _sidx_to_date_override is not None:
            dataset_version = Path(bundle_dir).name or "synthetic"
            policy_version = "synthetic"
            panel = _panel_override.copy()
            sidx_to_date = dict(_sidx_to_date_override)
            regime_daily = _regime_override.copy() if _regime_override is not None else pd.DataFrame()
        else:
            bdir, manifest = validate_bundle_dir(
                bundle_dir,
                verify_sha256=True,
                require_ordinary_only=not allow_non_ordinary,
            )
            verified_bundle_sha256 = True
            input_manifest_sha256 = _sha256_file(bdir / "manifest.json")
            dataset_version = bdir.name
            policy_version = str(manifest.get("policy_version") or "unknown")
            ordinary_only_flag = bool(manifest.get("ordinary_only", False))
            cal_df = pd.read_parquet(bdir / "trading_calendar.parquet")
            cal_df = cal_df[cal_df["exchange"] == "XHKG"].sort_values("session_index")
            cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
            sidx_to_date = dict(zip(cal_df["session_index"].astype(int), cal_df["trade_date"]))
            _prog(1, f"加载并校验数据包 SHA256，构建严格 XHKG 特征 ({dataset_version}, ordinary_only={ordinary_only_flag})...")
            panel = build_unified_surge_features(bdir, ca_proximity_sessions=5)
            if panel.empty:
                raise ValueError(f"Feature panel is empty for bundle {bdir}")
            panel = panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
            panel["trade_date"] = pd.to_datetime(panel["trade_date"]).dt.date
            regime_daily = compute_causal_market_regime(panel, clip_ret_1d=True)

        _prog(2, "补充因果市场状态、±50%截断敏感性与流动性/资金流特征...")
        panel["trade_date"] = pd.to_datetime(panel["trade_date"]).dt.date
        panel = panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
        if regime_daily.empty and {"active_days_20", "amount_median_20", "raw_close", "ret_1d", "ret_20d"}.issubset(panel.columns):
            regime_daily = compute_causal_market_regime(panel, clip_ret_1d=True)
        regime_unclipped = (
            compute_causal_market_regime(panel, clip_ret_1d=False)
            if {"active_days_20", "amount_median_20", "raw_close", "ret_1d", "ret_20d"}.issubset(panel.columns)
            else pd.DataFrame()
        )
        if not regime_daily.empty and "trade_date" in regime_daily.columns:
            regime_daily = regime_daily.copy()
            regime_daily["trade_date"] = pd.to_datetime(regime_daily["trade_date"]).dt.date
        panel, _, _ = _enrich_ml_features(panel, regime_daily, strict_feature_schema=False)
        if not regime_daily.empty and "regime_on_dual" in regime_daily.columns:
            rmap = regime_daily.set_index("trade_date")
            panel["regime_on_dual"] = panel["trade_date"].map(rmap["regime_on_dual"]).fillna(False).astype(bool)
        elif "regime_on_dual" not in panel.columns:
            panel["regime_on_dual"] = False
        code_commit = _current_git_commit()
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{code_commit}"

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
        tb_st = np.asarray(tb_res.get("label_status", np.full(len(panel), "")), dtype=object)
        ch_lab_st = np.asarray(ch_res.get("label_status", np.full(len(panel), "")), dtype=object)
        ch_fw_st = np.asarray(ch_res.get("full_window_status", np.full(len(panel), "")), dtype=object)
        tb_right_cens = tb_st == STATUS_IMMATURE
        ch_right_cens = (~np.isfinite(ch_ret)) & np.isin(ch_fw_st, (STATUS_IMMATURE, STATUS_INCOMPLETE, "open_partial"))
        ch_partial_after_exit = np.isfinite(ch_ret) & (ch_fw_st == "partial_after_exit")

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

        # P0 fix: pure XHKG calendar-horizon purge (NEVER drop pre-Holdout bad/gap rows via full_window_end_date=None!).
        dates = panel["trade_date"].to_numpy()
        sidx_arr = panel["session_index"].to_numpy(dtype="int64")
        codes_arr = panel["stock_code"].astype(str).to_numpy()
        code_id_arr = pd.factorize(codes_arr, sort=False)[0].astype("int64")

        uniq_dates = sorted(set(dates))
        split_pos = max(1, min(len(uniq_dates) - 1, int(round(len(uniq_dates) * float(discovery_frac)))))
        holdout_start = uniq_dates[split_pos]
        date_to_sidx = {d: int(s) for s, d in sidx_to_date.items()}
        holdout_sidx = int(date_to_sidx.get(holdout_start, int(np.min(sidx_arr[dates >= holdout_start]))))

        disc_mask_raw = (dates < holdout_start) & ((sidx_arr + int(horizon)) < holdout_sidx)
        hold_mask_raw = dates >= holdout_start
        min_sidx_obs = int(np.min(sidx_arr))
        max_sidx_obs = int(np.max(sidx_arr))
        full_xhkg_pairs = sorted(
            (int(s), d) for s, d in sidx_to_date.items() if min_sidx_obs <= int(s) <= max_sidx_obs
        )
        if not full_xhkg_pairs:
            raise ValueError("Trading calendar sidx_to_date has no overlap with panel session_index range")
        cal_by_split: dict[str, list[date]] = {
            "discovery": [d for s, d in full_xhkg_pairs if d < holdout_start and (s + int(horizon)) < holdout_sidx],
            "holdout": [d for _, d in full_xhkg_pairs if d >= holdout_start],
            "all": [d for _, d in full_xhkg_pairs],
        }
        split_masks: list[tuple[str, np.ndarray]] = [
            ("discovery", disc_mask_raw),
            ("holdout", hold_mask_raw),
        ]

        amt = _safe_num_col(panel, "amount")
        adv20 = _safe_num_col(panel, "amount_median_20")
        raw_c = _safe_num_col(panel, "raw_close")
        act20 = _safe_num_col(panel, "active_days_20")
        vr5 = _safe_num_col(panel, "vr5_mean")
        vr10_m = _safe_num_col(panel, "vr10_med")
        vr20 = _safe_num_col(panel, "vr20_mean")
        has_adj_vr20 = "adj_vr20_mean" in panel.columns
        adj_vr20 = _safe_num_col(panel, "adj_vr20_mean")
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
            m_bool = np.asarray(m, dtype=bool)
            if cooldown_sessions <= 0 or not m_bool.any():
                return m_bool.copy()
            out = deduplicate_causal_mask(code_id_arr, sidx_arr, m_bool, int(cooldown_sessions))
            if not np.all((~out) | m_bool):
                raise AssertionError("P0 invariant violated: deduplicated mask contains non-signal rows")
            return out

        rule_g_dedup = _dedup(rule_g_raw)
        if not np.array_equal(rule_g_dedup, _dedup(rule_g_raw)):
            raise AssertionError("rule_g_dedup is not deterministic")
        if not np.all((~rule_g_dedup) | rule_g_raw):
            raise AssertionError("rule_g_dedup must be a strict subset of rule_g_raw")

        # Quantify how many pre-Holdout signals the old v2.0.0 full_window_end_date filter silently dropped!
        def _legacy_end_before(end_arr: np.ndarray, cutoff: date) -> np.ndarray:
            ok = np.zeros(len(end_arr), dtype=bool)
            for i, ed in enumerate(end_arr):
                if ed is not None and not (isinstance(ed, float) and np.isnan(ed)):
                    try:
                        ok[i] = (ed if isinstance(ed, date) else pd.Timestamp(ed).date()) < cutoff
                    except Exception:
                        ok[i] = False
            return ok

        pre_ho_g = rule_g_dedup & (dates < holdout_start)
        disc_purged_boundary_n = int((pre_ho_g & ~disc_mask_raw).sum())
        legacy_dropped_pre_ho_n = int((pre_ho_g & disc_mask_raw & ~(_legacy_end_before(ch_end_dates, holdout_start) & _legacy_end_before(tb_end_dates, holdout_start))).sum())

        # Diagnostic split-volume check: vr20 >= 2 vs adj_vr20 < 2.
        split_vol_mismatch_n = (
            int((rule_g_dedup & np.isfinite(adj_vr20) & (adj_vr20 < 2.0)).sum()) if has_adj_vr20 else 0
        )
        rule_g_adj_vr20_raw = np.ones(len(panel), dtype=bool)
        for cname_k, cm_v in cond_map.items():
            if cname_k == "vr20_ge_2" and has_adj_vr20:
                rule_g_adj_vr20_raw &= np.isfinite(adj_vr20) & (adj_vr20 >= 2.0)
            else:
                rule_g_adj_vr20_raw &= cm_v
        rule_g_adj_vr20_dedup = _dedup(rule_g_adj_vr20_raw)

        # 1. Open-gap bucket diagnostics (strictly observational, no hard skip).
        _prog(5, f"执行开盘跳空分档统计 (circular MBB, n_boot={n_boot:,})...")
        gap_rows: list[dict] = []
        for pop_name, pop_mask in (("Rule_G", rule_g_dedup), ("Base_Liquid_Pool", base_liq_pool)):
            for sp_name, sp_mask in split_masks:
                cal_d = cal_by_split[sp_name]
                for tier_name, lo, hi in (("all", 1_000_000.0, math.inf), *LIQ_TIERS_DISJOINT):
                    sub_m = pop_mask & sp_mask & _tier_mask(amt, lo, hi)
                    flat_m = sub_m & (entry_gap_bucket == "flat_-2_to_+2pct")
                    for b_name in GAP_BUCKET_ORDER:
                        bm = sub_m & (entry_gap_bucket == b_name)
                        stats = _summarize_event_slice(
                            bm, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full,
                            tb_lower, tb_right_cens, ch_right_cens, ch_partial_after_exit,
                        )
                        if b_name == "flat_-2_to_+2pct":
                            # Reference bucket: emit NaN p-values (NEVER hardcoded 1.0 placeholders!).
                            d_tb = {
                                "diff_mean": 0.0, "event_diff_mean": 0.0,
                                "ci95_lo": float("nan"), "ci95_hi": float("nan"),
                                "p_two_sided": float("nan"), "p_centered": float("nan"),
                                "n_days": 0, "n_calendar_days": len(cal_d),
                                "n_boot_valid": 0, "p_min_equal_tailed_actual": float("nan"),
                            }
                            d_ch = dict(d_tb)
                        else:
                            d_tb = _daily_paired_mbb_diff(dates[bm], tb_ret[bm], dates[flat_m], tb_ret[flat_m], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                            d_ch = _daily_paired_mbb_diff(dates[bm], ch_ret[bm], dates[flat_m], ch_ret[flat_m], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                        gap_rows.append({
                            "population": pop_name,
                            "split": sp_name,
                            "liquidity_tier": tier_name,
                            "entry_gap_bucket": b_name,
                            "n_signals": int(bm.sum()),
                            "n_common_days_tb": int(d_tb["n_days"]),
                            "n_calendar_days": int(d_tb["n_calendar_days"]),
                            "n_boot_valid_tb": int(d_tb["n_boot_valid"]),
                            "n_boot_valid_ch": int(d_ch["n_boot_valid"]),
                            **stats,
                            "diff_vs_flat_tb_mean": d_tb["diff_mean"],
                            "diff_vs_flat_tb_event_mean": d_tb["event_diff_mean"],
                            "diff_vs_flat_tb_ci95_lo": d_tb["ci95_lo"],
                            "diff_vs_flat_tb_ci95_hi": d_tb["ci95_hi"],
                            "diff_vs_flat_tb_p": d_tb["p_two_sided"],
                            "diff_vs_flat_tb_p_centered": d_tb["p_centered"],
                            "diff_vs_flat_ch_mean": d_ch["diff_mean"],
                            "diff_vs_flat_ch_event_mean": d_ch["event_diff_mean"],
                            "diff_vs_flat_ch_ci95_lo": d_ch["ci95_lo"],
                            "diff_vs_flat_ch_ci95_hi": d_ch["ci95_hi"],
                            "diff_vs_flat_ch_p": d_ch["p_two_sided"],
                            "diff_vs_flat_ch_p_centered": d_ch["p_centered"],
                        })
        gap_df = pd.DataFrame(gap_rows)

        # 2. Proper counterfactual single-condition & leave-one-out ablation (separate BH families!).
        _prog(6, "执行 Rule G 反事实单条件与留一法归因拆解 (独立 BH 家族)...")
        ablation_rows: list[dict] = []
        ablation_specs: list[tuple[str, str, np.ndarray, np.ndarray, str]] = [
            ("baseline", "RULE_G_FULL", rule_g_dedup, base_liq_pool, "base_liq_pool"),
        ]
        if has_adj_vr20:
            ablation_specs.append(
                ("sensitivity", "RULE_G_WITH_ADJ_VR20", rule_g_adj_vr20_dedup, rule_g_dedup, "adj_vr20_vs_raw_vr20")
            )
        base_names = ("amt_ge_1m", "raw_ge_010", "act20_ge_10")
        for cname, cmask in cond_map.items():
            if cname in base_names:
                other_base = np.ones(len(panel), dtype=bool)
                for bn in base_names:
                    if bn != cname:
                        other_base &= cond_map[bn]
                ref_with = other_base & cmask
                ref_without = other_base & (~cmask)
                ref_desc = f"other_base_without_{cname}"
            else:
                ref_with = base_liq_pool & cmask
                ref_without = base_liq_pool & (~cmask)
                ref_desc = f"base_liq_pool_without_{cname}"
            ablation_specs.append(("single_condition", cname, ref_with, ref_without, ref_desc))

            p_minus_i = np.ones(len(panel), dtype=bool)
            for other_n, other_m in cond_map.items():
                if other_n != cname:
                    p_minus_i &= other_m
            ablation_specs.append(("leave_one_out", f"minus_{cname}", _dedup(p_minus_i), rule_g_dedup, f"rule_g_full_vs_minus_{cname}"))

        for sp_name, sp_mask in (*split_masks, ("all", np.ones(len(panel), dtype=bool))):
            cal_d = cal_by_split[sp_name]
            full_g_sub = rule_g_dedup & sp_mask
            full_g_stats = _summarize_event_slice(
                full_g_sub, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full,
                tb_lower, tb_right_cens, ch_right_cens, ch_partial_after_exit,
            )
            for mode, label, eval_raw, ref_p, ref_desc in ablation_specs:
                eval_m = eval_raw & sp_mask
                ref_sub = ref_p & sp_mask
                stats = _summarize_event_slice(
                    eval_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full,
                    tb_lower, tb_right_cens, ch_right_cens, ch_partial_after_exit,
                )
                loo_gain_tb = float("nan")
                loo_gain_ch = float("nan")
                sc_delta_tb = float("nan")
                sc_delta_ch = float("nan")
                if mode == "leave_one_out":
                    d_tb = _daily_paired_mbb_diff(dates[ref_sub], tb_ret[ref_sub], dates[eval_m], tb_ret[eval_m], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                    d_ch = _daily_paired_mbb_diff(dates[ref_sub], ch_ret[ref_sub], dates[eval_m], ch_ret[eval_m], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                    loo_gain_tb = full_g_stats["fixed_tb_gross_mean"] - stats["fixed_tb_gross_mean"]
                    loo_gain_ch = full_g_stats["chandelier_gross_mean"] - stats["chandelier_gross_mean"]
                else:
                    d_tb = _daily_paired_mbb_diff(dates[eval_m], tb_ret[eval_m], dates[ref_sub], tb_ret[ref_sub], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                    d_ch = _daily_paired_mbb_diff(dates[eval_m], ch_ret[eval_m], dates[ref_sub], ch_ret[ref_sub], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                    if mode == "single_condition":
                        sc_delta_tb = stats["fixed_tb_gross_mean"] - full_g_stats["fixed_tb_gross_mean"]
                        sc_delta_ch = stats["chandelier_gross_mean"] - full_g_stats["chandelier_gross_mean"]

                ablation_rows.append({
                    "split": sp_name,
                    "mode": mode,
                    "condition": label,
                    "counterfactual_ref": ref_desc,
                    "n_signals": int(eval_m.sum()),
                    "n_ref_signals": int(ref_sub.sum()),
                    "n_common_days_tb": int(d_tb["n_days"]),
                    "n_calendar_days": int(d_tb["n_calendar_days"]),
                    "n_boot_valid_tb": int(d_tb["n_boot_valid"]),
                    "n_boot_valid_ch": int(d_ch["n_boot_valid"]),
                    **stats,
                    "loo_keep_gain_tb": loo_gain_tb,
                    "loo_keep_gain_ch": loo_gain_ch,
                    "single_vs_full_delta_tb": sc_delta_tb,
                    "single_vs_full_delta_ch": sc_delta_ch,
                    "excess_tb_vs_ref": d_tb["diff_mean"],
                    "excess_tb_event_diff": d_tb["event_diff_mean"],
                    "excess_tb_ci95_lo": d_tb["ci95_lo"],
                    "excess_tb_ci95_hi": d_tb["ci95_hi"],
                    "excess_tb_p": d_tb["p_two_sided"],
                    "excess_tb_p_centered": d_tb["p_centered"],
                    "excess_ch_vs_ref": d_ch["diff_mean"],
                    "excess_ch_event_diff": d_ch["event_diff_mean"],
                    "excess_ch_ci95_lo": d_ch["ci95_lo"],
                    "excess_ch_ci95_hi": d_ch["ci95_hi"],
                    "excess_ch_p": d_ch["p_two_sided"],
                    "excess_ch_p_centered": d_ch["p_centered"],
                })
        ablation_df = pd.DataFrame(ablation_rows)
        if not ablation_df.empty:
            ablation_df["bh_q_value_loo_tb"] = np.nan
            ablation_df["bh_q_value_single_tb"] = np.nan
            for sp_name in ablation_df["split"].unique():
                loo_idx = ablation_df.index[(ablation_df["split"] == sp_name) & (ablation_df["mode"] == "leave_one_out")].tolist()
                if loo_idx:
                    ablation_df.loc[loo_idx, "bh_q_value_loo_tb"] = _benjamini_hochberg(ablation_df.loc[loo_idx, "excess_tb_p"].tolist())
                sc_idx = ablation_df.index[(ablation_df["split"] == sp_name) & (ablation_df["mode"] == "single_condition")].tolist()
                if sc_idx:
                    ablation_df.loc[sc_idx, "bh_q_value_single_tb"] = _benjamini_hochberg(ablation_df.loc[sc_idx, "excess_tb_p"].tolist())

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
                    stats = _summarize_event_slice(
                        sub_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full,
                        tb_lower, tb_right_cens, ch_right_cens, ch_partial_after_exit,
                    )
                    inter_rows.append({
                        "split": sp_name,
                        "interaction": inter_name,
                        "cell": cell_name,
                        "n_signals": int(sub_m.sum()),
                        **stats,
                        "excess_tb_vs_base_pool": stats["fixed_tb_gross_mean"] - base_tb_mean if np.isfinite(base_tb_mean) else float("nan"),
                    })
        inter_df = pd.DataFrame(inter_rows)

        # 4. Disjoint & cumulative liquidity tier decomposition (+ cooldown-constrained random baseline + ADV20 matrix).
        _prog(7, "分解流动性分层、ADV20 矩阵、坏K诊断与冷却匹配随机对照...")
        liq_rows: list[dict] = []
        for sp_name, sp_mask in split_masks:
            cal_d = cal_by_split[sp_name]
            for band_type, defs in (("disjoint", LIQ_TIERS_DISJOINT), ("cumulative", LIQ_TIERS_CUMULATIVE)):
                for tier_name, lo, hi in defs:
                    tm = _tier_mask(amt, lo, hi) & sp_mask
                    pool_m = base_liq_pool & tm
                    g_m = rule_g_dedup & tm
                    p_stats = _summarize_event_slice(
                        pool_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full,
                        tb_lower, tb_right_cens, ch_right_cens, ch_partial_after_exit,
                    )
                    g_stats = _summarize_event_slice(
                        g_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full,
                        tb_lower, tb_right_cens, ch_right_cens, ch_partial_after_exit,
                    )
                    rm_tb = _matched_random_mean_dist(g_m, pool_m, dates, tb_ret, n_seeds=n_random_seeds, seed=seed + len(liq_rows))
                    rm_ch = _matched_random_mean_dist(g_m, pool_m, dates, ch_ret, n_seeds=n_random_seeds, seed=seed + 1000 + len(liq_rows))
                    cr_tb = _constrained_random_mean_dist(
                        g_m, pool_m, dates, sidx_arr, code_id_arr, tb_ret,
                        cooldown_sessions=cooldown_sessions, horizon=horizon,
                        n_seeds=n_random_seeds, seed=seed + 3000 + len(liq_rows),
                    )
                    d_tb = _daily_paired_mbb_diff(dates[g_m], tb_ret[g_m], dates[pool_m], tb_ret[pool_m], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                    liq_rows.append({
                        "split": sp_name,
                        "band_type": band_type,
                        "liquidity_tier": tier_name,
                        "pool_n": int(pool_m.sum()),
                        "rule_g_n": int(g_m.sum()),
                        "n_tb": int(g_stats["n_tb"]),
                        "n_ch": int(g_stats["n_ch"]),
                        "n_mfe_full": int(g_stats["n_mfe_full"]),
                        "tb_coverage_rate": g_stats["tb_coverage_rate"],
                        "ch_coverage_rate": g_stats["ch_coverage_rate"],
                        "rule_g_share_of_pool": float(g_m.sum() / pool_m.sum()) if pool_m.sum() > 0 else float("nan"),
                        "n_common_days_tb": int(d_tb["n_days"]),
                        "n_calendar_days": int(d_tb["n_calendar_days"]),
                        "n_right_censored_tb": int(g_stats["n_right_censored_tb"]),
                        "n_right_censored_ch": int(g_stats["n_right_censored_ch"]),
                        "n_ch_partial_after_exit": int(g_stats["n_ch_partial_after_exit"]),
                        "pool_tb_mean": p_stats["fixed_tb_gross_mean"],
                        "pool_ch_mean": p_stats["chandelier_gross_mean"],
                        "rule_g_tb_mean": g_stats["fixed_tb_gross_mean"],
                        "rule_g_tb_top1_trimmed": g_stats["fixed_tb_top1_trimmed_mean"],
                        "rule_g_ch_mean": g_stats["chandelier_gross_mean"],
                        "rule_g_touch_30": g_stats["touch_30_rate"],
                        "rule_g_touch_50": g_stats["touch_50_rate"],
                        "matched_rand_tb_mean": rm_tb["mean"],
                        "matched_rand_tb_p95": rm_tb["p95"],
                        "rule_g_vs_rand_tb_pct": rm_tb["empirical_pct"],
                        "matched_rand_ch_mean": rm_ch["mean"],
                        "rule_g_vs_rand_ch_pct": rm_ch["empirical_pct"],
                        "constrained_rand_tb_mean": cr_tb["mean"],
                        "constrained_rand_tb_p95": cr_tb["p95"],
                        "rule_g_vs_constrained_rand_tb_pct": cr_tb["empirical_pct"],
                        "constrained_rand_mean_valid_n": cr_tb["mean_valid_n"],
                        "constrained_rand_target_valid_n": int(cr_tb["target_valid_n"]),
                        "constrained_rand_fill_rate": cr_tb["fill_rate"],
                        "constrained_rand_overlap_share": cr_tb["overlap_share"],
                        "rule_g_overlap_share": cr_tb["obs_overlap_share"],
                        "n_boot_valid_tb": int(d_tb["n_boot_valid"]),
                        "daily_excess_tb_mean": d_tb["diff_mean"],
                        "daily_excess_tb_event_mean": d_tb["event_diff_mean"],
                        "daily_excess_tb_ci95_lo": d_tb["ci95_lo"],
                        "daily_excess_tb_ci95_hi": d_tb["ci95_hi"],
                        "daily_excess_tb_p": d_tb["p_two_sided"],
                        "daily_excess_tb_p_centered": d_tb["p_centered"],
                        "median_raw_close": float(np.nanmedian(raw_c[g_m])) if g_m.any() and np.isfinite(raw_c[g_m]).any() else float("nan"),
                        "median_rv20": float(np.nanmedian(rv20[g_m])) if g_m.any() and np.isfinite(rv20[g_m]).any() else float("nan"),
                        "median_range20": float(np.nanmedian(rng20[g_m])) if g_m.any() and np.isfinite(rng20[g_m]).any() else float("nan"),
                        "gem_share": float(np.mean(is_gem[g_m])) if g_m.any() else float("nan"),
                        "ca_prev_5s_share": float(np.mean(ca_prev[g_m])) if g_m.any() else float("nan"),
                        "post_resume_share": float(np.mean(post_res[g_m])) if g_m.any() else float("nan"),
                    })
        liq_df = pd.DataFrame(liq_rows)

        # Structural pre-signal ADV20 (amount_median_20) x signal-day amount matrix for Rule G.
        adv_rows: list[dict] = []
        for sp_name, sp_mask in split_masks:
            for adv_name, a_lo, a_hi in ADV20_TIERS_DISJOINT:
                am = _tier_mask(adv20, a_lo, a_hi)
                for sig_tier, s_lo, s_hi in LIQ_TIERS_DISJOINT:
                    sm = _tier_mask(amt, s_lo, s_hi)
                    cell_m = rule_g_dedup & sp_mask & am & sm
                    st = _summarize_event_slice(
                        cell_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full,
                        tb_lower, tb_right_cens, ch_right_cens, ch_partial_after_exit,
                    )
                    adv_rows.append({
                        "split": sp_name,
                        "adv20_tier": adv_name,
                        "signal_day_amt_tier": sig_tier,
                        "n_signals": int(cell_m.sum()),
                        "n_tb": int(st["n_tb"]),
                        "n_ch": int(st["n_ch"]),
                        "n_mfe_full": int(st["n_mfe_full"]),
                        "tb_coverage_rate": st["tb_coverage_rate"],
                        "fixed_tb_gross_mean": st["fixed_tb_gross_mean"],
                        "chandelier_gross_mean": st["chandelier_gross_mean"],
                        "touch_30_rate": st["touch_30_rate"],
                    })
        adv20_df = pd.DataFrame(adv_rows)

        # Bad-bar root-cause diagnostics (strictly observational, does NOT mutate frozen exits.py!).
        bad_bar_df, bad_bar_rows_df, worst_bad_bar_dates = _diagnose_bad_bars(
            panel, rule_g_dedup, tb_st, ch_lab_st, split_masks, amt,
            horizon=int(horizon), fixed_pt=float(fixed_pt), fixed_sl=float(fixed_sl),
        )

        # Hard P0 reconciliation assertion: disjoint tiers MUST sum exactly to RULE_G_FULL per split!
        reconciliation_ok = True
        reconciliation_checks: dict[str, dict[str, int]] = {}
        for sp_name, sp_mask in split_masks:
            disj_sum = int(liq_df.loc[(liq_df["split"] == sp_name) & (liq_df["band_type"] == "disjoint"), "rule_g_n"].sum())
            abl_full = int(ablation_df.loc[(ablation_df["split"] == sp_name) & (ablation_df["condition"] == "RULE_G_FULL"), "n_signals"].iloc[0])
            direct_cnt = int(rule_g_dedup[sp_mask].sum())
            reconciliation_checks[sp_name] = {"disjoint_sum": disj_sum, "ablation_rule_g_full": abl_full, "direct_rule_g_dedup": direct_cnt}
            if not (disj_sum == abl_full == direct_cnt):
                reconciliation_ok = False
                raise AssertionError(
                    f"Rule G count reconciliation failed on {sp_name}: disjoint={disj_sum}, ablation={abl_full}, direct={direct_cnt}"
                )

        # 5. Distinct structural ignition archetypes (H1-H7 primary mid/high-liq, H8 comparator ONLY).
        _prog(8, "检验异构启动模板 (H1-H7 中高流动主族 -> 历史 Holdout 复核（非盲测）, H8 仅作对照)...")
        archetypes: list[tuple[str, str, np.ndarray, bool]] = [
            ("H1_VOL_SQUEEZE_BRK20", "波动率压缩突破(20日振幅<=20%, RV20<4%, 突破20日高)", (
                np.isfinite(rng20) & (rng20 <= 0.20) & np.isfinite(rv20) & (rv20 < 0.04)
                & brk20 & np.isfinite(vr20) & (vr20 >= 1.8) & np.isfinite(ret5) & (ret5 <= 0.15)
                & np.isfinite(cpos) & (cpos >= 0.65)
            ), False),
            ("H2_ACCUM_CMF_PERSIST", "资金持续吸筹(CMF10>=0.15, 上涨成交占比>=60%, 放量>=3天)", (
                np.isfinite(cmf10) & (cmf10 >= 0.15) & np.isfinite(up_amt10) & (up_amt10 >= 0.60)
                & np.isfinite(pers5) & (pers5 >= 3) & above_ma20 & np.isfinite(ret5) & (ret5 <= 0.15)
            ), False),
            ("H3_PULLBACK_UPTREND", "趋势内缩量回调(站上MA20, 20日涨>=8%, 5日回调-8%~+2%, VR5<=1)", (
                above_ma20 & np.isfinite(ret20) & (ret20 >= 0.08)
                & np.isfinite(ret5) & (ret5 >= -0.08) & (ret5 <= 0.02)
                & np.isfinite(vr5) & (vr5 <= 1.0) & np.isfinite(rv20) & (rv20 < 0.05)
            ), False),
            ("H4_RS_LEADER_CALM", "低波相对强弱领涨(RS20>=+5%, RV20<4.5%, 突破20日高, AR20>=1.5)", (
                np.isfinite(rs20) & (rs20 >= 0.05) & np.isfinite(rv20) & (rv20 < 0.045)
                & brk20 & np.isfinite(ar20_m) & (ar20_m >= 1.5) & np.isfinite(cpos) & (cpos >= 0.60)
            ), False),
            ("H5_DUAL_REGIME_G_CALM", "市场双重开关 + 冷静RuleG(RV20<6%)", (
                rule_g_raw & np.isfinite(rv20) & (rv20 < 0.06) & regime_on
            ), False),
            ("H6_BIG_FLOW_BREAKOUT", "大资金放量上涨突破(AR20>=3, VR20>=2.5, 40日高, 放量阳>=3天)", (
                np.isfinite(ar20_m) & (ar20_m >= 3.0) & np.isfinite(vr20) & (vr20 >= 2.5)
                & brk40 & np.isfinite(pers_up5) & (pers_up5 >= 3) & np.isfinite(ret5) & (ret5 <= 0.20)
            ), False),
            ("H7_BASE_BREAK_LONG_COIL", "近120日高平台蓄势(距高>=-10%, 振幅<=18%, VR10>=1.5)", (
                np.isfinite(dist120) & (dist120 >= -0.10) & np.isfinite(rng20) & (rng20 <= 0.18)
                & np.isfinite(vr10_m) & (vr10_m >= 1.5) & np.isfinite(cpos) & (cpos >= 0.70)
                & np.isfinite(ret5) & (ret5 <= 0.12)
            ), False),
            ("H8_RULE_G_REF", "原生 Rule G 参考对照", rule_g_raw, True),
        ]

        # Complete mutually exclusive label-status audit across ALL populations & tiers!
        status_audit_rows: list[dict] = []
        for pop_n, pop_m in (("Rule_G", rule_g_dedup), ("Base_Liquid_Pool", base_liq_pool)):
            for sp_name, sp_mask in split_masks:
                for tier_name, lo_t, hi_t in (("all", 1_000_000.0, math.inf), *LIQ_TIERS_DISJOINT):
                    status_audit_rows.append(
                        _classify_label_status_row(
                            pop_n, sp_name, tier_name, pop_m & sp_mask & _tier_mask(amt, lo_t, hi_t),
                            tb_st, tb_ret, ch_lab_st, ch_fw_st, ch_ret,
                        )
                    )

        hl_rows: list[dict] = []
        cost_rows: list[dict] = []
        for arch_id, arch_desc, arch_raw, is_comp in archetypes:
            arch_d = _dedup(base_liq_pool & arch_raw)
            for tier_name, lo, hi in LIQ_TIERS_DISJOINT:
                tm = _tier_mask(amt, lo, hi)
                for sp_name, sp_mask in split_masks:
                    pool_m = base_liq_pool & tm & sp_mask
                    sig_m = arch_d & tm & sp_mask
                    status_audit_rows.append(
                        _classify_label_status_row(
                            arch_id, sp_name, tier_name, sig_m,
                            tb_st, tb_ret, ch_lab_st, ch_fw_st, ch_ret,
                        )
                    )
                    cal_d = cal_by_split[sp_name]
                    stats = _summarize_event_slice(
                        sig_m, tb_ret, ch_ret, mfe_exit, mae_exit, mfe_full, mae_full,
                        tb_lower, tb_right_cens, ch_right_cens, ch_partial_after_exit,
                    )
                    rm_tb = _matched_random_mean_dist(sig_m, pool_m, dates, tb_ret, n_seeds=n_random_seeds, seed=seed + 2000 + len(hl_rows))
                    cr_tb = _constrained_random_mean_dist(
                        sig_m, pool_m, dates, sidx_arr, code_id_arr, tb_ret,
                        cooldown_sessions=cooldown_sessions, horizon=horizon,
                        n_seeds=n_random_seeds, seed=seed + 4000 + len(hl_rows),
                    )
                    d_tb = _daily_paired_mbb_diff(dates[sig_m], tb_ret[sig_m], dates[pool_m], tb_ret[pool_m], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                    d_ch = _daily_paired_mbb_diff(dates[sig_m], ch_ret[sig_m], dates[pool_m], ch_ret[pool_m], calendar_dates=cal_d, block_len=block_len, n_boot=n_boot, rng=rng)
                    hl_rows.append({
                        "archetype": arch_id,
                        "is_comparator": bool(is_comp),
                        "description": arch_desc,
                        "liquidity_tier": tier_name,
                        "in_primary_f2": bool((not is_comp) and (tier_name in MID_HIGH_TIERS)),
                        "split": sp_name,
                        "n_signals": int(sig_m.sum()),
                        "n_common_days_tb": int(d_tb["n_days"]),
                        "n_calendar_days": int(d_tb["n_calendar_days"]),
                        "n_boot_valid_tb": int(d_tb["n_boot_valid"]),
                        "n_boot_valid_ch": int(d_ch["n_boot_valid"]),
                        **stats,
                        "matched_rand_tb_mean": rm_tb["mean"],
                        "emp_pct_vs_rand_tb": rm_tb["empirical_pct"],
                        "constrained_rand_tb_mean": cr_tb["mean"],
                        "emp_pct_vs_constrained_rand_tb": cr_tb["empirical_pct"],
                        "constrained_rand_mean_valid_n": cr_tb["mean_valid_n"],
                        "constrained_rand_target_valid_n": int(cr_tb["target_valid_n"]),
                        "constrained_rand_fill_rate": cr_tb["fill_rate"],
                        "constrained_rand_overlap_share": cr_tb["overlap_share"],
                        "arch_overlap_share": cr_tb["obs_overlap_share"],
                        "excess_tb_daily_mean": d_tb["diff_mean"],
                        "excess_tb_event_diff": d_tb["event_diff_mean"],
                        "excess_tb_ci95_lo": d_tb["ci95_lo"],
                        "excess_tb_ci95_hi": d_tb["ci95_hi"],
                        "excess_tb_p": d_tb["p_two_sided"],
                        "excess_tb_p_centered": d_tb["p_centered"],
                        "excess_ch_daily_mean": d_ch["diff_mean"],
                        "excess_ch_event_diff": d_ch["event_diff_mean"],
                        "excess_ch_ci95_lo": d_ch["ci95_lo"],
                        "excess_ch_ci95_hi": d_ch["ci95_hi"],
                        "excess_ch_p": d_ch["p_two_sided"],
                        "excess_ch_p_centered": d_ch["p_centered"],
                    })
                    if tier_name in MID_HIGH_TIERS:
                        for bps in COST_BPS_SCENARIOS:
                            c_dec = float(bps) / 10_000.0
                            cost_rows.append({
                                "cost_mode": "reference_roundtrip_bps_sensitivity",
                                "cost_basis": "strategy_only_vs_zero_cost_pool_conservative",
                                "archetype": arch_id,
                                "liquidity_tier": tier_name,
                                "split": sp_name,
                                "roundtrip_cost_bps": int(bps),
                                "n_tb": int(stats["n_tb"]),
                                "fixed_tb_gross_mean": stats["fixed_tb_gross_mean"],
                                "fixed_tb_net_ref_mean": stats["fixed_tb_gross_mean"] - c_dec if np.isfinite(stats["fixed_tb_gross_mean"]) else float("nan"),
                                "chandelier_net_ref_mean": stats["chandelier_gross_mean"] - c_dec if np.isfinite(stats["chandelier_gross_mean"]) else float("nan"),
                                "excess_tb_daily_net_ref_mean": d_tb["diff_mean"] - c_dec if np.isfinite(d_tb["diff_mean"]) else float("nan"),
                            })

        status_audit_df = pd.DataFrame(status_audit_rows)
        label_status_reconciliation_ok = bool(
            (status_audit_df["n_tb_unclassified"] == 0).all()
            and (status_audit_df["n_ch_unclassified"] == 0).all()
        )
        hl_df = pd.DataFrame(hl_rows)
        cost_df = pd.DataFrame(cost_rows)
        if not hl_df.empty:
            hl_df["bh_q_value_disc_mid_high_tb"] = np.nan
            hl_df["bh_q_value_disc_all_tiers_tb"] = np.nan
            f2_idx = hl_df.index[(hl_df["split"] == "discovery") & hl_df["in_primary_f2"]].tolist()
            if f2_idx:
                hl_df.loc[f2_idx, "bh_q_value_disc_mid_high_tb"] = _benjamini_hochberg(hl_df.loc[f2_idx, "excess_tb_p"].tolist())
            all_cand_idx = hl_df.index[(hl_df["split"] == "discovery") & (~hl_df["is_comparator"])].tolist()
            if all_cand_idx:
                hl_df.loc[all_cand_idx, "bh_q_value_disc_all_tiers_tb"] = _benjamini_hochberg(hl_df.loc[all_cand_idx, "excess_tb_p"].tolist())
            sel_mask = (
                (hl_df["split"] == "discovery")
                & hl_df["in_primary_f2"]
                & (hl_df["excess_tb_daily_mean"] > 0)
                & (hl_df["bh_q_value_disc_mid_high_tb"] <= 0.10)
            )
            promoted_keys = set(zip(hl_df.loc[sel_mask, "archetype"], hl_df.loc[sel_mask, "liquidity_tier"]))
            hl_df["selected_on_discovery"] = [(a, t) in promoted_keys for a, t in zip(hl_df["archetype"], hl_df["liquidity_tier"])]
            hl_df["bh_q_value_holdout_confirm_tb"] = np.nan
            ho_conf_idx = hl_df.index[(hl_df["split"] == "holdout") & hl_df["selected_on_discovery"]].tolist()
            if ho_conf_idx:
                hl_df.loc[ho_conf_idx, "bh_q_value_holdout_confirm_tb"] = _benjamini_hochberg(hl_df.loc[ho_conf_idx, "excess_tb_p"].tolist())

        # 6. Regime clip sensitivity (±50% clip vs unclipped ret_1d).
        reg_sens_rows: list[dict] = []
        if not regime_daily.empty and not regime_unclipped.empty:
            rc1 = regime_daily.copy()
            rc2 = regime_unclipped.copy()
            rc1["trade_date"] = pd.to_datetime(rc1["trade_date"]).dt.date
            rc2["trade_date"] = pd.to_datetime(rc2["trade_date"]).dt.date
            merged_r = rc1[["trade_date", "mkt_ew_ret_1d", "regime_ew_ma60", "regime_on_dual"]].merge(
                rc2[["trade_date", "mkt_ew_ret_1d", "regime_ew_ma60", "regime_on_dual"]],
                on="trade_date",
                suffixes=("_clipped", "_unclipped"),
            )
            for sp_name, sp_cond in (
                ("discovery", merged_r["trade_date"] < holdout_start),
                ("holdout", merged_r["trade_date"] >= holdout_start),
                ("all", np.ones(len(merged_r), dtype=bool)),
            ):
                sub_r = merged_r[sp_cond]
                if sub_r.empty:
                    continue
                r_diff = (sub_r["mkt_ew_ret_1d_unclipped"] - sub_r["mkt_ew_ret_1d_clipped"]).abs()
                reg_sens_rows.append({
                    "split": sp_name,
                    "n_sessions": int(len(sub_r)),
                    "regime_on_dual_clipped_rate": float(sub_r["regime_on_dual_clipped"].mean()),
                    "regime_on_dual_unclipped_rate": float(sub_r["regime_on_dual_unclipped"].mean()),
                    "regime_on_dual_disagree_days": int((sub_r["regime_on_dual_clipped"] != sub_r["regime_on_dual_unclipped"]).sum()),
                    "regime_ew_ma60_disagree_days": int((sub_r["regime_ew_ma60_clipped"] != sub_r["regime_ew_ma60_unclipped"]).sum()),
                    "max_abs_daily_ew_ret_diff": float(r_diff.max()) if np.isfinite(r_diff).any() else float("nan"),
                    "mean_abs_daily_ew_ret_diff": float(r_diff.mean()) if np.isfinite(r_diff).any() else float("nan"),
                })
        reg_sens_df = pd.DataFrame(reg_sens_rows)

        # Prepend provenance to every CSV and write into staging directory.
        csv_targets: dict[str, pd.DataFrame] = {
            "rule_g_label_status_audit.csv": status_audit_df,
            "rule_g_bad_bar_diagnostics.csv": bad_bar_df,
            "rule_g_bad_bar_rows.csv": bad_bar_rows_df,
            "rule_g_gap_buckets.csv": gap_df,
            "rule_g_condition_ablation.csv": ablation_df,
            "rule_g_interactions.csv": inter_df,
            "rule_g_liquidity_tiers.csv": liq_df,
            "rule_g_adv20_matrix.csv": adv20_df,
            "rule_g_high_liq_candidates.csv": hl_df,
            "rule_g_regime_sensitivity.csv": reg_sens_df,
            "rule_g_cost_sensitivity.csv": cost_df,
        }
        for fname, df_out in csv_targets.items():
            _atomic_write_csv(_prepend_provenance(df_out, run_id, dataset_version, policy_version, code_commit), stage_dir / fname)

        # Multiple-testing families counting ONLY actual finite non-NaN hypothesis test p-values!
        p_min_centered = float(1.0 / (int(n_boot) + 1.0))
        p_min_equal_tailed = float(2.0 / (int(n_boot) + 1.0))

        def _min_pos_boot(dfs: tuple[pd.DataFrame, ...], col: str, split_filter: str | None = None) -> int:
            parts = []
            for df_p in dfs:
                if df_p.empty or col not in df_p.columns:
                    continue
                sub = df_p[df_p["split"] == split_filter] if (split_filter is not None and "split" in df_p.columns) else df_p
                if not sub.empty:
                    parts.append(sub[col])
            if not parts:
                return 0
            vals = pd.to_numeric(pd.concat(parts, ignore_index=True), errors="coerce")
            pos = vals[np.isfinite(vals) & (vals > 0)]
            return int(pos.min()) if not pos.empty else 0

        min_n_boot_valid = _min_pos_boot((gap_df, ablation_df, liq_df, hl_df), "n_boot_valid_tb")
        min_n_boot_valid_tb_disc = _min_pos_boot((gap_df, ablation_df, liq_df, hl_df), "n_boot_valid_tb", "discovery")
        min_n_boot_valid_tb_ho = _min_pos_boot((gap_df, ablation_df, liq_df, hl_df), "n_boot_valid_tb", "holdout")
        min_n_boot_valid_ch_disc = _min_pos_boot((gap_df, ablation_df, hl_df), "n_boot_valid_ch", "discovery")
        p_min_equal_tailed_worst_case = (
            float(2.0 / (min_n_boot_valid + 1.0)) if min_n_boot_valid > 0 else float("nan")
        )
        f1_loo_n = int(ablation_df.loc[(ablation_df["split"] == "discovery") & (ablation_df["mode"] == "leave_one_out"), "excess_tb_p"].notna().sum())
        f1_single_n = int(ablation_df.loc[(ablation_df["split"] == "discovery") & (ablation_df["mode"] == "single_condition"), "excess_tb_p"].notna().sum())
        f2_n = int(hl_df.loc[(hl_df["split"] == "discovery") & hl_df["in_primary_f2"], "excess_tb_p"].notna().sum()) if not hl_df.empty else 0
        f3_n = int(gap_df.loc[(gap_df["split"] == "discovery") & (gap_df["entry_gap_bucket"] != "flat_-2_to_+2pct"), "diff_vs_flat_tb_p"].notna().sum())
        f4_n = int(hl_df.loc[(hl_df["split"] == "holdout") & hl_df["selected_on_discovery"], "excess_tb_p"].notna().sum()) if not hl_df.empty else 0
        f_sec_ch_n = int(
            ablation_df.loc[(ablation_df["split"] == "discovery") & ablation_df["mode"].isin(("leave_one_out", "single_condition")), "excess_ch_p"].notna().sum()
            + (hl_df.loc[(hl_df["split"] == "discovery") & hl_df["in_primary_f2"], "excess_ch_p"].notna().sum() if not hl_df.empty else 0)
            + gap_df.loc[(gap_df["split"] == "discovery") & (gap_df["entry_gap_bucket"] != "flat_-2_to_+2pct"), "diff_vs_flat_ch_p"].notna().sum()
        )
        primary_disc_n = f1_loo_n + f1_single_n + f2_n + f3_n
        total_pval_cells = int(
            gap_df[["diff_vs_flat_tb_p", "diff_vs_flat_ch_p"]].notna().sum().sum()
            + ablation_df[["excess_tb_p", "excess_ch_p"]].notna().sum().sum()
            + liq_df[["daily_excess_tb_p"]].notna().sum().sum()
            + hl_df[["excess_tb_p", "excess_ch_p"]].notna().sum().sum()
        )
        bonf_primary_disc = float(0.05 / max(1, primary_disc_n))
        bonf_f2 = float(0.05 / max(1, f2_n))
        bonf_all_cells = float(0.05 / max(1, total_pval_cells))
        bootstrap_resolves_primary_bonf = bool(p_min_equal_tailed <= bonf_primary_disc)
        bootstrap_resolves_primary_bonf_actual = bool(
            math.isfinite(p_min_equal_tailed_worst_case) and p_min_equal_tailed_worst_case <= bonf_primary_disc
        )
        bootstrap_resolves_all_cells = bool(p_min_equal_tailed <= bonf_all_cells)
        disc_selected_n = int(hl_df.loc[(hl_df["split"] == "discovery") & hl_df["selected_on_discovery"]].shape[0]) if not hl_df.empty else 0

        elapsed = round(time.perf_counter() - t0, 2)

        def _pct(v: object, signed: bool = False) -> str:
            if v is None or pd.isna(v) or not np.isfinite(float(v)):
                return "—"
            return f"{float(v)*100:+.2f}%" if signed else f"{float(v)*100:.2f}%"

        worst_p_str = f"{p_min_equal_tailed_worst_case:.6f}" if math.isfinite(p_min_equal_tailed_worst_case) else "—"
        md = [
            f"# Stage A：Rule G 过滤池条件归因、标签完整性与流动性衰减研究报告（v{RULE_G_STUDY_SCHEMA_VERSION}）",
            "",
            f"- Run ID：`{run_id}` | 数据包：`{dataset_version}` (`{policy_version}` / `{code_commit}`, `ordinary_only={ordinary_only_flag}`, `sha256_verified={verified_bundle_sha256}`) | 耗时：**{elapsed:.2f}s**",
            "- 口径：**主表纯毛收益（忽略交易成本），严格 T+1 开盘入场**；`top1_trimmed_mean` 为**单侧仅剔顶部 1%**（保留底部尾部）；`touch_30_rate` / `touch_50_rate` 分母为 `n_mfe_full`；`cooldown_sessions` 语义为 `s - last_sidx >= cooldown`（`10` 表示跳过 9 个交易日）。",
            f"- 对账核验：`reconciliation_ok={reconciliation_ok}` | `label_status_reconciliation_ok={label_status_reconciliation_ok}` | Discovery `{reconciliation_checks['discovery']}` | Holdout `{reconciliation_checks['holdout']}`",
            f"- Purged 切分：Discovery 严格按固定交易日历 `sidx + {horizon} < holdout_sidx`（`holdout_start={holdout_start}`）；实际边界 purge `{disc_purged_boundary_n}` 条（旧版 `full_window_end_date=None` 会误丢 `{legacy_dropped_pre_ho_n}` 条 pre-Holdout 坏K/缺口样本，现已消除！）。",
            f"- **样本局限警告**：`current_survivors_backfill`（无退市股，存在幸存者偏差）；当前切分点 `{holdout_start}` 在多轮审计中已被多次查看，不再属于盲测 Holdout（本报告称作「历史 Holdout 复核（非盲测）」，后续 Stage A3 应使用多折 Purged Walk-Forward 或前向台账验证）。",
            f"- Bootstrap 精度：Circular MBB `block_len={block_len}`, `n_boot={n_boot:,}`（单批共享抽样）| 理论 `p_min_equal_tailed={p_min_equal_tailed:.6f}` | 实测最差 TB `min_n_boot_valid={min_n_boot_valid}`（Disc `{min_n_boot_valid_tb_disc}` / HO `{min_n_boot_valid_tb_ho}`，`p_min_worst={worst_p_str}`，实际能否分辨主族 Bonferroni：`{bootstrap_resolves_primary_bonf_actual}`）| CH Disc 最差 `{min_n_boot_valid_ch_disc}` | `p_min_centered={p_min_centered:.6f}` | 理论能否分辨主族 Bonferroni：`{bootstrap_resolves_primary_bonf}` | 理论能否分辨全表 Bonferroni：`{bootstrap_resolves_all_cells}`",
            f"- 多重检验分族（仅计非空实际检验，不含 NaN 与参考占位行）：主筛选族 `{primary_disc_n}`（F1_LOO `{f1_loo_n}` / F1b_Single `{f1_single_n}` / F2_MidHigh_H1-H7 `{f2_n}` / F3_Gap（含 `Rule_G` 与 `Base_Liquid_Pool` 的 `all` 与互斥三层）`{f3_n}`，`0.05/N={bonf_primary_disc:.6f}`）| F4 历史 Holdout 复核（非盲测） `{f4_n}` | 次要 Chandelier `{f_sec_ch_n}` | 全表非空 p 值单元格 `{total_pval_cells}`",
            f"- 拆股成交量检查：`vr20 >= 2` 但 `adj_vr20 < 2` 冲突信号 `{split_vol_mismatch_n}` 条（见消融表 `RULE_G_WITH_ADJ_VR20` 对照）。",
            f"- 说明：本报告为纯研究诊断，**未修改任何实盘/冻结规则**；高开 `>+5%` 亦未硬拦截；`exits.py` 严格 OHLCV 校验未放宽（坏 K 双口径汇总见 `rule_g_bad_bar_diagnostics.csv`，逐棒明细共 `{len(bad_bar_rows_df)}` 根见 `rule_g_bad_bar_rows.csv`）；`rule_g_cost_sensitivity.csv` 采用保守口径（仅对策略扣双边成本，基准池按零成本计）。",
            "",
            "## 1. 开盘跳空分档（Rule G 与 Base_Liquid_Pool，全流动性 `amt>=1m`）",
            "",
            "| 样本池 | 切分 | 跳空区间 | 有效TB/信号 | 右删失 | 共同日 | 30%触达 | TB毛均 | CH毛均 | 相对平开TB日均差(95%CI) | p(eq-tail) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
        g_sub = gap_df[gap_df["liquidity_tier"] == "all"]
        for _, r in g_sub.iterrows():
            ci = f"{_pct(r['diff_vs_flat_tb_mean'], True)} [{_pct(r['diff_vs_flat_tb_ci95_lo'], True)}, {_pct(r['diff_vs_flat_tb_ci95_hi'], True)}]"
            pv = "—" if pd.isna(r["diff_vs_flat_tb_p"]) else f"{float(r['diff_vs_flat_tb_p']):.4f}"
            md.append(
                f"| `{r['population']}` | `{r['split']}` | `{r['entry_gap_bucket']}` | {int(r['n_tb'])}/{int(r['n_signals'])} | {int(r['n_right_censored_tb'])} | {int(r['n_common_days_tb'])} "
                f"| {_pct(r['touch_30_rate'])} | {_pct(r['fixed_tb_gross_mean'], True)} "
                f"| {_pct(r['chandelier_gross_mean'], True)} | {ci} | {pv} |"
            )

        md.extend([
            "",
            "### 1b. 开盘跳空分档 — Discovery 互斥成交额层（补齐 F3 全部声明检验；Holdout 分层见 `rule_g_gap_buckets.csv`）",
            "",
            "| 样本池 | 分层 | 跳空区间 | 有效TB/信号 | 共同日 | TB毛均 | 相对平开TB日均差(95%CI) | p(eq-tail) |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | ---: |",
        ])
        g_disj = gap_df[(gap_df["split"] == "discovery") & (gap_df["liquidity_tier"] != "all")]
        for _, r in g_disj.iterrows():
            ci = f"{_pct(r['diff_vs_flat_tb_mean'], True)} [{_pct(r['diff_vs_flat_tb_ci95_lo'], True)}, {_pct(r['diff_vs_flat_tb_ci95_hi'], True)}]"
            pv = "—" if pd.isna(r["diff_vs_flat_tb_p"]) else f"{float(r['diff_vs_flat_tb_p']):.4f}"
            md.append(
                f"| `{r['population']}` | `{r['liquidity_tier']}` | `{r['entry_gap_bucket']}` | {int(r['n_tb'])}/{int(r['n_signals'])} | {int(r['n_common_days_tb'])} "
                f"| {_pct(r['fixed_tb_gross_mean'], True)} | {ci} | {pv} |"
            )

        md.extend([
            "",
            "## 2. Rule G 反事实留一法归因（保留完整 G 减移除该条件，独立 LOO BH 家族）",
            "",
            "| 切分 | 条件 | 有效TB/信号 | 移除后TB毛均 | 保留增益(LOO) | 共同日 | 日均配对差(G-去除) | p(eq-tail) | BH q(LOO) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        ab_sub = ablation_df[ablation_df["mode"].isin(("baseline", "sensitivity", "leave_one_out")) & ablation_df["split"].isin(("discovery", "holdout"))]
        for _, r in ab_sub.iterrows():
            qv = "—" if pd.isna(r.get("bh_q_value_loo_tb")) else f"{float(r['bh_q_value_loo_tb']):.4f}"
            pv = "—" if pd.isna(r.get("excess_tb_p")) else f"{float(r['excess_tb_p']):.4f}"
            md.append(
                f"| `{r['split']}` | `{r['condition']}` | {int(r['n_tb'])}/{int(r['n_signals'])} | {_pct(r['fixed_tb_gross_mean'], True)} "
                f"| {_pct(r['loo_keep_gain_tb'], True)} | {int(r['n_common_days_tb'])} "
                f"| {_pct(r['excess_tb_vs_ref'], True)} | {pv} | {qv} |"
            )

        md.extend([
            "",
            "### 2b. 单条件反事实归因（完整呈现 F1b 独立 BH 家族：满足该条件减对照池不满足该条件）",
            "",
            "| 切分 | 条件 | 有效TB/信号 | 条件组TB毛均 | 单条件相对完整G | 共同日 | 日均配对差(有-无) | p(eq-tail) | BH q(F1b) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        ab_sc = ablation_df[(ablation_df["mode"] == "single_condition") & ablation_df["split"].isin(("discovery", "holdout"))]
        for _, r in ab_sc.iterrows():
            qv = "—" if pd.isna(r.get("bh_q_value_single_tb")) else f"{float(r['bh_q_value_single_tb']):.4f}"
            pv = "—" if pd.isna(r.get("excess_tb_p")) else f"{float(r['excess_tb_p']):.4f}"
            md.append(
                f"| `{r['split']}` | `{r['condition']}` | {int(r['n_tb'])}/{int(r['n_signals'])} | {_pct(r['fixed_tb_gross_mean'], True)} "
                f"| {_pct(r['single_vs_full_delta_tb'], True)} | {int(r['n_common_days_tb'])} "
                f"| {_pct(r['excess_tb_vs_ref'], True)} | {pv} | {qv} |"
            )

        md.extend([
            "",
            "## 3. 流动性互斥分层（信号日成交额）与双随机对照（含覆盖率、重叠率与填充率）",
            "",
            "| 切分 | 成交额分层 | 池n | 有效TB/RuleG (覆盖) | 右删失TB/CH | RuleG TB毛均 | 无约束随机 | 冷却匹配随机 | 重叠率(G/随机) | 填充率 | CH毛均 | GEM占比 | 波动中位 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        lq_sub = liq_df[liq_df["band_type"] == "disjoint"]
        for _, r in lq_sub.iterrows():
            ov_s = f"{_pct(r['rule_g_overlap_share'])}/{_pct(r['constrained_rand_overlap_share'])}"
            md.append(
                f"| `{r['split']}` | `{r['liquidity_tier']}` | {int(r['pool_n'])} | {int(r['n_tb'])}/{int(r['rule_g_n'])} ({_pct(r['tb_coverage_rate'])}) "
                f"| {int(r['n_right_censored_tb'])}/{int(r['n_right_censored_ch'])} "
                f"| {_pct(r['rule_g_tb_mean'], True)} | {_pct(r['matched_rand_tb_mean'], True)} | {_pct(r['constrained_rand_tb_mean'], True)} "
                f"| {ov_s} | {_pct(r['constrained_rand_fill_rate'])} "
                f"| {_pct(r['rule_g_ch_mean'], True)} | {_pct(r['gem_share'])} | {_pct(r['median_rv20'])} |"
            )

        md.extend([
            "",
            "## 4. 异构启动模板（主族 F2：H1-H7 × `amt_3m_10m` / `amt_>=10m` -> 历史 Holdout 复核（非盲测）；含 `amt_1m_3m`、`H8` 与重叠率）",
            "",
            "| 模板 | 分层 | 切分 | 有效TB/信号 (覆盖) | TB毛均 | CH毛均 | 相对同池TB超额(95%CI) | 重叠率(模板/随机) | 填充率 | p(eq-tail) | 主族入选 | q(Disc F2) | q(Disc全3层) | q(HO复核F4) |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        ])
        for _, r in hl_df.iterrows():
            q_f2 = "—" if pd.isna(r.get("bh_q_value_disc_mid_high_tb")) else f"{float(r['bh_q_value_disc_mid_high_tb']):.4f}"
            q_all = "—" if pd.isna(r.get("bh_q_value_disc_all_tiers_tb")) else f"{float(r['bh_q_value_disc_all_tiers_tb']):.4f}"
            q_ho = "—" if pd.isna(r.get("bh_q_value_holdout_confirm_tb")) else f"{float(r['bh_q_value_holdout_confirm_tb']):.4f}"
            pv = "—" if pd.isna(r.get("excess_tb_p")) else f"{float(r['excess_tb_p']):.4f}"
            sel = "COMP" if bool(r.get("is_comparator", False)) else ("YES" if bool(r.get("selected_on_discovery", False)) else "no")
            ci = f"{_pct(r['excess_tb_daily_mean'], True)} [{_pct(r['excess_tb_ci95_lo'], True)}, {_pct(r['excess_tb_ci95_hi'], True)}]"
            ov_s = f"{_pct(r['arch_overlap_share'])}/{_pct(r['constrained_rand_overlap_share'])}"
            md.append(
                f"| `{r['archetype']}` | `{r['liquidity_tier']}` | `{r['split']}` | {int(r['n_tb'])}/{int(r['n_signals'])} ({_pct(r['tb_coverage_rate'])}) "
                f"| {_pct(r['fixed_tb_gross_mean'], True)} | {_pct(r['chandelier_gross_mean'], True)} | {ci} | {ov_s} | {_pct(r['constrained_rand_fill_rate'])} | {pv} | {sel} | {q_f2} | {q_all} | {q_ho} |"
            )

        if worst_bad_bar_dates:
            md.extend([
                "",
                "## 5. Rule G 未来窗口坏 K 集中异常日（Top 10，不含 zero_volume；双口径，逐棒明细见 `rule_g_bad_bar_rows.csv`）",
                "",
                "| 日期:原因 | 唯一异常K | 窗口命中数 |",
                "| --- | ---: | ---: |",
            ])
            for item in worst_bad_bar_dates[:10]:
                md.append(f"| `{item['date_and_reason']}` | {item['unique_bad_bars']} | {item['bad_bar_hits_in_rule_g']} |")

        report_stage_path = stage_dir / "rule_g_study_report.md"
        _atomic_write_text(report_stage_path, "\n".join(md) + "\n")

        output_sha256 = {fname: _sha256_file(stage_dir / fname) for fname in csv_targets}
        output_sha256["rule_g_study_report.md"] = _sha256_file(report_stage_path)

        summary = {
            "schema_version": RULE_G_STUDY_SCHEMA_VERSION,
            "run_id": run_id,
            "dataset_version": dataset_version,
            "policy_version": policy_version,
            "code_commit": code_commit,
            "seed": int(seed),
            "ordinary_only_manifest": ordinary_only_flag,
            "sha256_verified": verified_bundle_sha256,
            "input_manifest_sha256": input_manifest_sha256,
            "elapsed_seconds": elapsed,
            "cost_mode": "gross_no_cost",
            "cost_sensitivity_basis": "strategy_only_vs_zero_cost_pool_conservative",
            "entry_mode": "strict_t_plus_1_open",
            "min_session_gap_semantics": "s_minus_last_ge_cooldown (cooldown=10 skips 9 sessions)",
            "horizon": int(horizon),
            "fixed_pt": float(fixed_pt),
            "fixed_sl": float(fixed_sl),
            "cooldown_sessions": int(cooldown_sessions),
            "discovery_frac": float(discovery_frac),
            "holdout_start": str(holdout_start),
            "discovery_end_exclusive": str(holdout_start),
            "disc_purged_boundary_n": disc_purged_boundary_n,
            "legacy_fw_incomplete_pre_holdout_n": legacy_dropped_pre_ho_n,
            "holdout_reuse_warning": f"Historical Holdout review ({holdout_start}) is non-blind: repeatedly inspected across audit rounds; use multi-fold Purged WF or live paper-track for blind confirmation.",
            "block_len": int(block_len),
            "n_boot": int(n_boot),
            "min_n_boot_valid": int(min_n_boot_valid),
            "min_n_boot_valid_tb_disc": int(min_n_boot_valid_tb_disc),
            "min_n_boot_valid_tb_ho": int(min_n_boot_valid_tb_ho),
            "min_n_boot_valid_ch_disc": int(min_n_boot_valid_ch_disc),
            "p_min_centered": p_min_centered,
            "p_min_equal_tailed": p_min_equal_tailed,
            "p_min_equal_tailed_worst_case": p_min_equal_tailed_worst_case if math.isfinite(p_min_equal_tailed_worst_case) else None,
            "p_min_resolution": p_min_equal_tailed,
            "n_random_seeds": int(n_random_seeds),
            "panel_rows": int(len(panel)),
            "rule_g_dedup_signals": int(rule_g_dedup.sum()),
            "split_vol_mismatch_n": split_vol_mismatch_n,
            "bad_bar_unique_rows_n": int(len(bad_bar_rows_df)),
            "reconciliation_ok": reconciliation_ok,
            "label_status_reconciliation_ok": label_status_reconciliation_ok,
            "reconciliation_checks": reconciliation_checks,
            "worst_bad_bar_dates": worst_bad_bar_dates,
            "hypothesis_families": {
                "F1_disc_ablation_loo_tb": f1_loo_n,
                "F1b_disc_ablation_single_tb": f1_single_n,
                "F2_disc_mid_high_liq_tb": f2_n,
                "F3_disc_gap_tb": f3_n,
                "F3_disc_gap_tb_scope": "Rule_G + Base_Liquid_Pool across all + 3 disjoint liquidity tiers",
                "F4_holdout_confirm_tb": f4_n,
                "F_secondary_chandelier": f_sec_ch_n,
            },
            "tested_hypotheses_n": primary_disc_n,
            "total_pvalue_cells_emitted": total_pval_cells,
            "bonferroni_alpha_005": bonf_primary_disc,
            "bonferroni_f2_high_liq_005": bonf_f2,
            "bonferroni_all_cells_005": bonf_all_cells,
            "bootstrap_resolves_primary_bonf": bootstrap_resolves_primary_bonf,
            "bootstrap_resolves_primary_bonf_actual": bootstrap_resolves_primary_bonf_actual,
            "bootstrap_resolves_all_cells": bootstrap_resolves_all_cells,
            "discovery_selected_archetype_tiers": disc_selected_n,
            "output_sha256": output_sha256,
        }
        _atomic_write_text(stage_dir / "rule_g_study_summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        _promote_staging_dir(stage_dir, out_dir)
        return {"summary": summary, "output_dir": str(out_dir), "report_md": str(out_dir / "rule_g_study_report.md")}
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
