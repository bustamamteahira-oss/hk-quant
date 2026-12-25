from __future__ import annotations

import json
import logging
import math
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..progress import ProgressBar
from .monte_carlo import (
    ANCHOR_CONFIGS,
    SIGNAL_PARAM_SPACE,
    _bonferroni_z_bar,
    _current_git_commit,
    _dedup_sorted_subset,
    _eval_signal_mask,
    _extract_feature_cache,
    _make_chronological_splits,
    _paired_moving_block_bootstrap_diff,
    _purge_before,
    sample_signal_configs,
)
from .surge_study import (
    build_unified_surge_features,
    compute_causal_market_regime,
    deduplicate_causal_mask,
    validate_bundle_dir,
)

LOG = logging.getLogger(__name__)

DEFAULT_TOUCH_HORIZONS: tuple[int, ...] = (3, 5, 10, 15, 20, 25)
DEFAULT_TOUCH_TARGETS: tuple[float, ...] = (0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)

# Extra anchor matching the 2M HKD liquid MC rule tracked in daily_monitor.py.
MC_2M_ANCHOR: dict[str, Any] = {
    "anchor_name": "ANCHOR_MC_2M_BRK10_P4",
    "lookback": 10, "vr_mode": "median", "vr_min": 2.5, "ar_min": 1.5,
    "z_hkd": 2_000_000, "active_days_min": 12, "breakout_mode": "brk_10",
    "close_pos_min": None, "range_20_max": None, "persist_5d_min": 4,
    "ret_5d_max": 0.25, "ret_20d_min": None, "rv20_max": None,
    "regime_filter": "dual_b45_ma60", "clean_only": False,
}


def _select_stage1_baseline_and_se(
    hits: np.ndarray,
    rates: np.ndarray,
    n_h_v: int,
    b_matched: np.ndarray,
    nb_matched: int,
    b_wide: np.ndarray,
    nb_wide: int,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, str]:
    """Select an atomic Stage 1 baseline population (mean AND n strictly from the same pool).

    Never mixes elements of ``b_matched`` with ``b_wide`` or pairs matched means with wide ``n``.
    Returns ``(b_row, nb_v, exc, z_row, scope)``.
    """
    n_y = len(hits)
    nan_y = np.full(n_y, np.nan, dtype="float64")
    if nb_matched > n_h_v + 1 and np.isfinite(b_matched).all():
        b_row = b_matched.astype("float64", copy=False)
        nb_v = int(nb_matched)
        scope = "matched_raw"
    elif nb_wide > n_h_v + 1 and np.isfinite(b_wide).all():
        b_row = b_wide.astype("float64", copy=False)
        nb_v = int(nb_wide)
        scope = "wide_fallback"
    else:
        return nan_y, 0, nan_y, nan_y, "unavailable"

    exc = rates - b_row
    if n_h_v < 2 or nb_v <= n_h_v + 1:
        return b_row, nb_v, exc, nan_y, scope

    n_c = float(nb_v - n_h_v)
    scale = 1.0 - (float(n_h_v) / float(nb_v))
    sum_c = b_row * float(nb_v) - hits
    # Regularized Agresti-Coull variance prevents Wald SE collapse to 0 at p=0 or p=1.
    p_s_reg = (hits + 0.5) / (float(n_h_v) + 1.0)
    p_c_reg = (np.clip(sum_c, 0.0, n_c) + 0.5) / (n_c + 1.0)
    var_s = np.clip(p_s_reg * (1.0 - p_s_reg), 0.0, 0.25)
    var_c = np.clip(p_c_reg * (1.0 - p_c_reg), 0.0, 0.25)
    se_row = scale * np.sqrt(var_s / (float(n_h_v) + 1.0) + var_c / (n_c + 1.0))
    z_row = np.divide(exc, se_row, out=np.full_like(exc, np.nan), where=np.isfinite(se_row) & (se_row > 1e-12))
    return b_row, nb_v, exc, z_row, scope


def _compute_forward_mfe_matrices(
    panel: pd.DataFrame,
    sidx_to_date: dict[int, date],
    horizons: tuple[int, ...],
    elig_idx: np.ndarray,
    *,
    max_entry_session_gap: int = 5,
    price_prefix: str = "tr_",
) -> dict[str, Any]:
    """Compute exact forward MFE(high), MFE(close), MAE(low), and end return per horizon.

    Entry is strictly next-bar open (``i + 1``) with positive raw volume and gap
    ``<= max_entry_session_gap``. Only windows with full XHKG session coverage and
    valid positive, positive-volume OHLC bars across ``[i + 1, i + h]`` are marked complete.
    """
    n = len(panel)
    n_elig = len(elig_idx)
    n_h = len(horizons)
    max_h = max(horizons)

    code_id = pd.factorize(panel["stock_code"].astype(str), sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    opens = pd.to_numeric(panel[f"{price_prefix}open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(panel[f"{price_prefix}high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(panel[f"{price_prefix}low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(panel[f"{price_prefix}close"], errors="coerce").to_numpy(dtype="float64")
    vols = pd.to_numeric(panel["volume"], errors="coerce").to_numpy(dtype="float64")

    bar_valid = (
        np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes) & np.isfinite(vols)
        & (opens > 0) & (highs > 0) & (lows > 0) & (closes > 0) & (vols > 0)
        & (highs >= lows)
        & (highs >= np.maximum(opens, closes))
        & (lows <= np.minimum(opens, closes))
    )

    mfe_high = np.full((n_elig, n_h), np.nan, dtype="float32")
    mfe_close = np.full((n_elig, n_h), np.nan, dtype="float32")
    mae_low = np.full((n_elig, n_h), np.nan, dtype="float32")
    end_ret = np.full((n_elig, n_h), np.nan, dtype="float32")
    is_valid = np.zeros((n_elig, n_h), dtype=bool)
    win_end_dates = np.full((n_elig, n_h), None, dtype=object)

    # Precompute entry validity for eligible positions.
    e_pos = elig_idx + 1
    in_bounds = e_pos < n
    safe_e = np.where(in_bounds, e_pos, 0)
    same_code_e = in_bounds & (code_id[safe_e] == code_id[elig_idx])
    e_sidx = np.where(same_code_e, sidx[safe_e], -1)
    e_open = np.where(same_code_e, opens[safe_e], np.nan)
    e_vol = np.where(same_code_e, vols[safe_e], np.nan)
    entry_gap = np.where(same_code_e, e_sidx - sidx[elig_idx], -1)
    delayed_resume_mask = (
        same_code_e
        & (entry_gap > 1)
        & (entry_gap <= max_entry_session_gap)
        & np.isfinite(e_open) & (e_open > 0)
        & np.isfinite(e_vol) & (e_vol > 0)
    )
    entry_ok = (
        same_code_e
        & (entry_gap >= 1)
        & (entry_gap <= max_entry_session_gap)
        & np.isfinite(e_open) & (e_open > 0)
        & np.isfinite(e_vol) & (e_vol > 0)
    )

    # Prefix cumulative count of invalid bars lets us validate [i+1, i+k] in O(1).
    bad_prefix = np.zeros(n + 1, dtype="int32")
    bad_prefix[1:] = np.cumsum((~bar_valid).astype("int32"))

    h_to_col = {h: idx for idx, h in enumerate(horizons)}
    run_max_h = np.full(n_elig, -np.inf, dtype="float64")
    run_max_c = np.full(n_elig, -np.inf, dtype="float64")
    run_min_l = np.full(n_elig, np.inf, dtype="float64")
    alive = entry_ok.copy()

    # Single O(n_elig * max_h) forward pass handles all horizons simultaneously.
    for k in range(1, max_h + 1):
        pos_k = elig_idx + k
        in_b = pos_k < n
        safe_k = np.where(in_b, pos_k, 0)
        # Strict XHKG session adjacency: pos_k must be same stock AND exact session index e_sidx + k - 1.
        ok_step = (
            alive & in_b
            & (code_id[safe_k] == code_id[elig_idx])
            & (sidx[safe_k] == (e_sidx + k - 1))
            & bar_valid[safe_k]
        )
        alive = ok_step
        hk = np.where(ok_step, highs[safe_k], -np.inf)
        ck = np.where(ok_step, closes[safe_k], -np.inf)
        lk = np.where(ok_step, lows[safe_k], np.inf)
        run_max_h = np.maximum(run_max_h, hk)
        run_max_c = np.maximum(run_max_c, ck)
        run_min_l = np.minimum(run_min_l, lk)

        col_idx = h_to_col.get(k)
        if col_idx is not None:
            # Double-check zero invalid bars inside [i+1, i+k] (already guaranteed by alive).
            final_ok = alive & (bad_prefix[safe_k + 1] - bad_prefix[safe_e] == 0)
            is_valid[:, col_idx] = final_ok
            if final_ok.any():
                eo = e_open[final_ok]
                mfe_high[final_ok, col_idx] = (run_max_h[final_ok] / eo - 1.0).astype("float32")
                mfe_close[final_ok, col_idx] = (run_max_c[final_ok] / eo - 1.0).astype("float32")
                mae_low[final_ok, col_idx] = (run_min_l[final_ok] / eo - 1.0).astype("float32")
                end_ret[final_ok, col_idx] = (closes[safe_k[final_ok]] / eo - 1.0).astype("float32")
                end_sidxs = (e_sidx[final_ok] + k - 1).tolist()
                win_end_dates[final_ok, col_idx] = [sidx_to_date.get(int(s)) for s in end_sidxs]

    return {
        "mfe_high": mfe_high,
        "mfe_close": mfe_close,
        "mae_low": mae_low,
        "end_ret": end_ret,
        "is_valid": is_valid,
        "win_end_dates": win_end_dates,
        "entry_open": e_open,
        "entry_ok": entry_ok,
        "entry_gap": entry_gap,
        "delayed_resume_mask": delayed_resume_mask,
    }


def _eval_path_quality(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    sel_full_idx: np.ndarray,
    horizon: int,
    target_y: float,
    *,
    clean_stop: float = -0.15,
) -> dict[str, float]:
    """Compute exact days-to-hit and clean-hit (reached +y before dipping below clean_stop)."""
    n_sel = len(sel_full_idx)
    if n_sel == 0:
        return {"days_to_hit_med": np.nan, "clean_hit_rate": np.nan}
    hit_days: list[int] = []
    clean_hits = 0
    for idx in sel_full_idx.tolist():
        eo = float(opens[idx + 1])
        if not (np.isfinite(eo) and eo > 0):
            continue
        upper = eo * (1.0 + target_y)
        lower = eo * (1.0 + clean_stop)
        stopped_before = False
        for k in range(1, horizon + 1):
            pk = idx + k
            o_k = float(opens[pk])
            h_k = float(highs[pk])
            l_k = float(lows[pk])
            # Chronological opening-gap check first (strictly before intraday high/low).
            if k > 1 and o_k >= upper:
                hit_days.append(k)
                if not stopped_before:
                    clean_hits += 1
                break
            if k > 1 and o_k <= lower:
                stopped_before = True
            hit_up = h_k >= upper
            hit_dn = l_k <= lower
            if hit_up:
                hit_days.append(k)
                if not stopped_before and not hit_dn:
                    clean_hits += 1
                break
            if hit_dn:
                stopped_before = True
    return {
        "days_to_hit_med": float(np.median(hit_days)) if hit_days else np.nan,
        "clean_hit_rate": float(clean_hits / n_sel),
    }


def _split_touch_metrics(
    elig_mask: np.ndarray,
    mfe_h: np.ndarray,
    mfe_c: np.ndarray,
    mae_l: np.ndarray,
    end_r: np.ndarray,
    y: float,
    base_rate: float,
) -> dict[str, Any]:
    mh = mfe_h[elig_mask]
    n_v = len(mh)
    if n_v == 0:
        return {
            "n": 0, "hit_rate": np.nan, "close_hit_rate": np.nan,
            "base_rate": base_rate, "excess_pp": np.nan, "lift": np.nan,
            "z_stat": np.nan, "mae_med": np.nan, "mae_p10": np.nan,
            "end_ret_mean": np.nan,
        }
    hit = mh >= y
    hit_rate = float(hit.mean())
    close_hit_rate = float((mfe_c[elig_mask] >= y).mean())
    excess = hit_rate - base_rate if np.isfinite(base_rate) else np.nan
    lift = (hit_rate / base_rate) if (np.isfinite(base_rate) and base_rate > 0) else np.nan
    denom = math.sqrt(base_rate * (1.0 - base_rate) / n_v) if (np.isfinite(base_rate) and 0 < base_rate < 1) else np.nan
    z_stat = float((hit_rate - base_rate) / denom) if (np.isfinite(denom) and denom > 0) else np.nan
    mae_arr = mae_l[elig_mask].astype("float64")
    end_arr = end_r[elig_mask].astype("float64")
    return {
        "n": int(n_v),
        "hit_rate": hit_rate,
        "close_hit_rate": close_hit_rate,
        "base_rate": base_rate,
        "excess_pp": excess,
        "lift": lift,
        "z_stat": z_stat,
        "mae_med": float(np.median(mae_arr)),
        "mae_p10": float(np.percentile(mae_arr, 10)),
        "end_ret_mean": float(end_arr.mean()),
    }


def _describe_cfg(cfg: dict[str, Any]) -> str:
    parts = [f"lb={cfg['lookback']}/{cfg['vr_mode']}"]
    if cfg["vr_min"] is not None:
        parts.append(f"vr≥{cfg['vr_min']}")
    if cfg["ar_min"] is not None:
        parts.append(f"ar≥{cfg['ar_min']}")
    parts.append(f"z≥{int(cfg['z_hkd']) // 10000}w")
    if cfg["active_days_min"] > 8:
        parts.append(f"act≥{cfg['active_days_min']}")
    if cfg["breakout_mode"] != "none":
        parts.append(str(cfg["breakout_mode"]))
    if cfg["close_pos_min"] is not None:
        parts.append(f"cp≥{cfg['close_pos_min']}")
    if cfg["persist_5d_min"] > 0:
        parts.append(f"p5≥{cfg['persist_5d_min']}")
    if cfg["range_20_max"] is not None:
        parts.append(f"rng≤{int(round(cfg['range_20_max'] * 100))}%")
    if cfg["ret_5d_max"] is not None:
        parts.append(f"r5≤{int(round(cfg['ret_5d_max'] * 100))}%")
    if cfg["ret_20d_min"] is not None:
        parts.append(f"r20≥{int(round(cfg['ret_20d_min'] * 100))}%")
    if cfg["rv20_max"] is not None:
        parts.append(f"rv≤{cfg['rv20_max']*100:.1f}%")
    if cfg["regime_filter"] != "none":
        parts.append(f"reg={cfg['regime_filter']}")
    if cfg["clean_only"]:
        parts.append("clean")
    return " ".join(parts)


def run_touch_study(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path = "reports/touch_study_latest",
    n_signals: int = 5000,
    horizons: tuple[int, ...] = DEFAULT_TOUCH_HORIZONS,
    targets: tuple[float, ...] = DEFAULT_TOUCH_TARGETS,
    seed: int = 42,
    min_train_signals: int = 500,
    per_xy_top: int = 5,
    cooldown_sessions: int = 10,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    ca_proximity_sessions: int = 5,
    max_entry_session_gap: int = 5,
    strict_t1_only: bool = True,
    n_boot: int = 2000,
    clean_stop: float = -0.15,
    _panel_override: pd.DataFrame | None = None,
    _sidx_to_date_override: dict[int, date] | None = None,
) -> dict[str, Any]:
    """Run a fast leak-free Monte Carlo study for upside touch probability ``MFE_x >= y``.

    Answers: *within ``x`` XHKG trading days (``x < 30``), how often does intraday high
    (and close) touch ``+y%`` (``y > 10%``) above strict T+1 open, how much better is that
    than a ``(z_hkd, active_days_min)`` cooldown-deduplicated matched baseline, and what
    drawdown (MAE) does it cost?*
    """
    t0 = time.perf_counter()
    horizons = tuple(sorted({int(h) for h in horizons}))
    targets = tuple(sorted({round(float(y), 4) for y in targets}))
    if not horizons or horizons[0] <= 0:
        raise ValueError("horizons must contain positive integers")
    if not targets or targets[0] <= 0:
        raise ValueError("targets must contain positive decimals (e.g. 0.15 for +15%)")
    if n_signals <= 0:
        raise ValueError("n_signals must be positive")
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
    regime_daily = compute_causal_market_regime(panel)
    fc_full = _extract_feature_cache(panel, regime_daily)
    code_id = pd.factorize(panel["stock_code"].astype(str), sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    trade_dates = panel["trade_date"].to_numpy(dtype=object)
    years_full = np.array([d.year for d in trade_dates], dtype="int32")

    opens_full = pd.to_numeric(panel["tr_open"], errors="coerce").to_numpy(dtype="float64")
    highs_full = pd.to_numeric(panel["tr_high"], errors="coerce").to_numpy(dtype="float64")
    lows_full = pd.to_numeric(panel["tr_low"], errors="coerce").to_numpy(dtype="float64")
    closes_full = pd.to_numeric(panel["tr_close"], errors="coerce").to_numpy(dtype="float64")

    elig_mask = (
        np.isfinite(fc_full["active_days_20"]) & (fc_full["active_days_20"] >= 8.0)
        & np.isfinite(fc_full["amount"]) & (fc_full["amount"] >= 300_000.0)
        & np.isfinite(fc_full["raw_close"]) & (fc_full["raw_close"] >= 0.10)
    )
    elig_idx = np.flatnonzero(elig_mask)
    n_elig = len(elig_idx)
    if n_elig == 0:
        raise ValueError("No eligible rows (active_days_20>=8, amount>=300k, raw_close>=0.10)")

    train_end, val_start, val_end, test_start, raw_tr, raw_va, raw_te = _make_chronological_splits(
        trade_dates, train_frac=train_frac, val_frac=val_frac,
    )
    fc_elig = {k: v[elig_idx] for k, v in fc_full.items()}
    code_elig = code_id[elig_idx]
    sidx_elig = sidx[elig_idx]
    amt_elig = fc_elig["amount"]
    act_elig = fc_elig["active_days_20"]

    z_thresholds = tuple(sorted({int(z) for z in SIGNAL_PARAM_SPACE["z_hkd"]}))
    z_to_idx = {z: i for i, z in enumerate(z_thresholds)}
    n_z = len(z_thresholds)
    act_thresholds = tuple(sorted({int(a) for a in SIGNAL_PARAM_SPACE["active_days_min"]}))
    act_to_idx = {a: i for i, a in enumerate(act_thresholds)}
    n_act = len(act_thresholds)

    # Contiguous chronological Test day ids for exact-length paired circular moving-block bootstrap.
    te_dates_uniq = sorted({d for d in trade_dates[raw_te].tolist() if d is not None})
    te_date_map = {d: i for i, d in enumerate(te_dates_uniq)}
    n_te_days = len(te_dates_uniq)
    te_day_id_elig = np.array([te_date_map.get(d, -1) for d in trade_dates[elig_idx]], dtype="int32")

    elig_tr_raw = raw_tr[elig_idx]
    elig_va_raw = raw_va[elig_idx]
    elig_te_raw = raw_te[elig_idx]
    years_elig = years_full[elig_idx]

    # Track delayed-resume rows (1 < gap <= max_entry_session_gap) in O(n_elig) without rebuilding matrices.
    n_panel = len(panel)
    e_pos_chk = elig_idx + 1
    in_b_chk = e_pos_chk < n_panel
    safe_e_chk = np.where(in_b_chk, e_pos_chk, 0)
    same_c_chk = in_b_chk & (code_id[safe_e_chk] == code_id[elig_idx])
    gap_chk = np.where(same_c_chk, sidx[safe_e_chk] - sidx[elig_idx], -1)
    vols_full = pd.to_numeric(panel["volume"], errors="coerce").to_numpy(dtype="float64")
    e_open_chk = np.where(same_c_chk, opens_full[safe_e_chk], np.nan)
    e_vol_chk = np.where(same_c_chk, vols_full[safe_e_chk], np.nan)
    delayed_resume_cnt = int(
        (
            same_c_chk
            & (gap_chk > 1)
            & (gap_chk <= max_entry_session_gap)
            & np.isfinite(e_open_chk) & (e_open_chk > 0)
            & np.isfinite(e_vol_chk) & (e_vol_chk > 0)
        ).sum()
    )
    fwd = _compute_forward_mfe_matrices(
        panel,
        sidx_to_date,
        horizons,
        elig_idx,
        max_entry_session_gap=1 if strict_t1_only else max_entry_session_gap,
    )
    mfe_h = fwd["mfe_high"]
    mfe_c = fwd["mfe_close"]
    mae_l = fwd["mae_low"]
    end_r = fwd["end_ret"]
    is_valid = fwd["is_valid"]
    wend = fwd["win_end_dates"]

    n_h = len(horizons)
    n_y = len(targets)
    y_arr = np.asarray(targets, dtype="float32")

    # Purged split validity masks per horizon:
    # - Stage 1 uses un-deduped exact (z_hkd, active_days_min) pool (strict subset S <= B for overlap-adjusted SE).
    # - Stage 2 uses cooldown-deduplicated (z_hkd, active_days_min) matched baseline (Welch SE + paired MBB CI).
    tr_ok = np.zeros((n_elig, n_h), dtype=bool)
    va_ok = np.zeros((n_elig, n_h), dtype=bool)
    te_ok = np.zeros((n_elig, n_h), dtype=bool)
    base_tr = np.full((n_h, n_y), np.nan, dtype="float64")
    base_va = np.full((n_h, n_y), np.nan, dtype="float64")
    base_te = np.full((n_h, n_y), np.nan, dtype="float64")
    mbase_raw_tr = np.full((n_z, n_act, n_h, n_y), np.nan, dtype="float64")
    mbase_raw_tr_n = np.zeros((n_z, n_act, n_h), dtype="int64")
    mbase_tr = np.full((n_z, n_act, n_h, n_y), np.nan, dtype="float64")
    mbase_va = np.full((n_z, n_act, n_h, n_y), np.nan, dtype="float64")
    mbase_te = np.full((n_z, n_act, n_h, n_y), np.nan, dtype="float64")
    mbase_tr_n = np.zeros((n_z, n_act, n_h), dtype="int64")
    mbase_va_n = np.zeros((n_z, n_act, n_h), dtype="int64")
    mbase_te_n = np.zeros((n_z, n_act, n_h), dtype="int64")
    base_tr_n = np.zeros(n_h, dtype="int64")
    base_va_n = np.zeros(n_h, dtype="int64")
    base_te_n = np.zeros(n_h, dtype="int64")
    te_mbase_by_day_cnt: dict[tuple[int, int, int], np.ndarray] = {}
    te_mbase_by_day_sum: dict[tuple[int, int, int, int], np.ndarray] = {}

    for h_i in range(n_h):
        iv = is_valid[:, h_i]
        tr_ok[:, h_i] = iv & _purge_before(elig_tr_raw, wend[:, h_i], val_start)
        va_ok[:, h_i] = iv & _purge_before(elig_va_raw, wend[:, h_i], test_start)
        te_ok[:, h_i] = iv & elig_te_raw
        base_tr_n[h_i] = int(tr_ok[:, h_i].sum())
        base_va_n[h_i] = int(va_ok[:, h_i].sum())
        base_te_n[h_i] = int(te_ok[:, h_i].sum())
        if base_tr_n[h_i] > 0:
            v = mfe_h[tr_ok[:, h_i], h_i]
            base_tr[h_i] = (v[:, None] >= y_arr[None, :]).mean(axis=0)
        if base_va_n[h_i] > 0:
            v = mfe_h[va_ok[:, h_i], h_i]
            base_va[h_i] = (v[:, None] >= y_arr[None, :]).mean(axis=0)
        if base_te_n[h_i] > 0:
            v = mfe_h[te_ok[:, h_i], h_i]
            base_te[h_i] = (v[:, None] >= y_arr[None, :]).mean(axis=0)

    # Precompute cooldown-deduplicated masks for every (z_hkd, active_days_min) cell (~28 pairs total).
    for z_i, z_val in enumerate(z_thresholds):
        z_mask = np.isfinite(amt_elig) & (amt_elig >= float(z_val))
        for a_i, a_val in enumerate(act_thresholds):
            za_mask = z_mask & np.isfinite(act_elig) & (act_elig >= float(a_val))
            za_dedup = np.zeros(n_elig, dtype=bool)
            za_idx = _dedup_sorted_subset(code_elig, sidx_elig, np.flatnonzero(za_mask), cooldown_sessions)
            za_dedup[za_idx] = True
            for h_i in range(n_h):
                rm_tr = tr_ok[:, h_i] & za_mask
                mbase_raw_tr_n[z_i, a_i, h_i] = int(rm_tr.sum())
                if rm_tr.any():
                    mbase_raw_tr[z_i, a_i, h_i] = (mfe_h[rm_tr, h_i][:, None] >= y_arr[None, :]).mean(axis=0)

                zm_tr = tr_ok[:, h_i] & za_dedup
                zm_va = va_ok[:, h_i] & za_dedup
                zm_te = te_ok[:, h_i] & za_dedup
                mbase_tr_n[z_i, a_i, h_i] = int(zm_tr.sum())
                mbase_va_n[z_i, a_i, h_i] = int(zm_va.sum())
                mbase_te_n[z_i, a_i, h_i] = int(zm_te.sum())
                if zm_tr.any():
                    mbase_tr[z_i, a_i, h_i] = (mfe_h[zm_tr, h_i][:, None] >= y_arr[None, :]).mean(axis=0)
                if zm_va.any():
                    mbase_va[z_i, a_i, h_i] = (mfe_h[zm_va, h_i][:, None] >= y_arr[None, :]).mean(axis=0)
                if zm_te.any():
                    mbase_te[z_i, a_i, h_i] = (mfe_h[zm_te, h_i][:, None] >= y_arr[None, :]).mean(axis=0)
                    if n_te_days >= 5:
                        bm = zm_te & (te_day_id_elig >= 0)
                        bd = te_day_id_elig[bm]
                        bv = mfe_h[bm, h_i]
                        te_mbase_by_day_cnt[(z_i, a_i, h_i)] = np.bincount(bd, minlength=n_te_days).astype("float64")
                        for y_i in range(n_y):
                            bh = (bv >= y_arr[y_i]).astype("float64")
                            te_mbase_by_day_sum[(z_i, a_i, h_i, y_i)] = np.bincount(bd, weights=bh, minlength=n_te_days)

    def _z_idx_for_cfg(scfg: dict[str, Any]) -> int:
        z = int(scfg["z_hkd"])
        if z in z_to_idx:
            return z_to_idx[z]
        return max(0, sum(1 for t in z_thresholds if t <= z) - 1)

    def _act_idx_for_cfg(scfg: dict[str, Any]) -> int:
        a = int(scfg["active_days_min"])
        if a in act_to_idx:
            return act_to_idx[a]
        return max(0, sum(1 for t in act_thresholds if t <= a) - 1)

    # Stage 1: Fast vectorized Train-only screening WITH exact causal cooldown deduplication (matches Stage 2!).
    sig_configs = sample_signal_configs(n_signals, seed=seed)
    n_trials_total = len(sig_configs) * n_h * n_y
    n_trials_eval = 0

    cell_cnt = np.zeros((n_h, n_y), dtype="int64")
    cell_sum_hit = np.zeros((n_h, n_y), dtype="float64")
    cell_sum_exc = np.zeros((n_h, n_y), dtype="float64")
    cell_best_hit = np.full((n_h, n_y), -np.inf, dtype="float64")
    cell_best_exc = np.full((n_h, n_y), -np.inf, dtype="float64")
    cell_best_lift = np.full((n_h, n_y), -np.inf, dtype="float64")

    # Track per-(h, y) top candidates in both ALL and liquid (z >= 1M HKD) buckets (Train-only!).
    top_all_by_cell: dict[tuple[int, int], list[tuple[float, float, int, int, float, str]]] = {}
    top_liq_by_cell: dict[tuple[int, int], list[tuple[float, float, int, int, float, str]]] = {}
    stage1_scope_counts: dict[str, int] = {"matched_raw": 0, "wide_fallback": 0, "unavailable": 0}
    param_stats: dict[tuple[str, str], list[float]] = {}  # [trials, sum_excess, pos_excess_cnt]

    keep_pool = max(per_xy_top * 3, 12)
    pbar_t = ProgressBar(max(1, len(sig_configs)), "触达矩阵 Stage 1 筛选信号", min_interval=1.5)
    pbar_t.start()
    for s_i, scfg in enumerate(sig_configs):
        if s_i == len(sig_configs) - 1 or (s_i + 1) % 50 == 0:
            pbar_t.set(s_i + 1, f"触达矩阵 Stage 1 筛选信号 ({n_trials_eval:,} 有效组合)")
        m_tr = _eval_signal_mask(fc_elig, scfg, elig_tr_raw)
        idx_raw = np.flatnonzero(m_tr)
        if len(idx_raw) < min_train_signals:
            continue
        idx = _dedup_sorted_subset(code_elig, sidx_elig, idx_raw, cooldown_sessions)
        if len(idx) < min_train_signals:
            continue
        is_liq = int(scfg["z_hkd"]) >= 1_000_000
        ok_sub = tr_ok[idx]  # (m, n_h)
        nv = ok_sub.sum(axis=0)
        mh_sub = mfe_h[idx]
        z_i = _z_idx_for_cfg(scfg)
        a_i = _act_idx_for_cfg(scfg)

        s_exc_acc = 0.0
        s_pos_acc = 0
        s_cells = 0
        for h_i in range(n_h):
            n_h_v = int(nv[h_i])
            if n_h_v < min_train_signals:
                continue
            v_h = mh_sub[ok_sub[:, h_i], h_i]
            hits = (v_h[:, None] >= y_arr[None, :]).sum(axis=0).astype("float64")
            rates = hits / n_h_v
            # Atomic baseline population selection: NEVER mix matched mean with wide n!
            b_row, nb_v, exc, z_row, s1_scope = _select_stage1_baseline_and_se(
                hits, rates, n_h_v,
                mbase_raw_tr[z_i, a_i, h_i], int(mbase_raw_tr_n[z_i, a_i, h_i]),
                base_tr[h_i], int(base_tr_n[h_i]),
            )
            stage1_scope_counts[s1_scope] = stage1_scope_counts.get(s1_scope, 0) + 1
            lifts = np.divide(rates, b_row, out=np.full_like(rates, np.nan), where=np.isfinite(b_row) & (b_row > 0))

            for y_i in range(n_y):
                if not np.isfinite(exc[y_i]):
                    continue
                n_trials_eval += 1
                hr = float(rates[y_i])
                ex = float(exc[y_i])
                lf = float(lifts[y_i]) if np.isfinite(lifts[y_i]) else 0.0
                zs = float(z_row[y_i]) if np.isfinite(z_row[y_i]) else 0.0
                cell_cnt[h_i, y_i] += 1
                cell_sum_hit[h_i, y_i] += hr
                cell_sum_exc[h_i, y_i] += ex
                if hr > cell_best_hit[h_i, y_i]:
                    cell_best_hit[h_i, y_i] = hr
                if ex > cell_best_exc[h_i, y_i]:
                    cell_best_exc[h_i, y_i] = ex
                if lf > cell_best_lift[h_i, y_i]:
                    cell_best_lift[h_i, y_i] = lf
                s_exc_acc += ex
                if ex > 0:
                    s_pos_acc += 1
                s_cells += 1

                cand = (ex, zs, s_i, n_h_v, hr, s1_scope)
                key = (h_i, y_i)
                lst = top_all_by_cell.setdefault(key, [])
                if len(lst) < keep_pool or cand[0] > lst[-1][0]:
                    lst.append(cand)
                    lst.sort(key=lambda t: (t[0], t[1]), reverse=True)
                    if len(lst) > keep_pool:
                        lst.pop()
                if is_liq:
                    llst = top_liq_by_cell.setdefault(key, [])
                    if len(llst) < keep_pool or cand[0] > llst[-1][0]:
                        llst.append(cand)
                        llst.sort(key=lambda t: (t[0], t[1]), reverse=True)
                        if len(llst) > keep_pool:
                            llst.pop()

        if s_cells > 0:
            mean_ex = s_exc_acc / s_cells
            pos_frac = s_pos_acc / s_cells
            for pk in SIGNAL_PARAM_SPACE:
                pv = "None" if scfg[pk] is None else str(scfg[pk])
                st = param_stats.setdefault((pk, pv), [0.0, 0.0, 0.0])
                st[0] += 1.0
                st[1] += mean_ex
                st[2] += pos_frac

    # Heuristic two-sided Bonferroni critical z at alpha = 0.05 (correlation-aware CI uses exact-length paired MBB).
    z_bar = _bonferroni_z_bar(max(n_trials_eval, 2), alpha=0.05)

    # Stage 2: Exact causal cooldown deduplication vs (z_hkd, active_days_min) cooldown-deduplicated baseline.
    dedup_cache: dict[str, np.ndarray] = {}

    def _get_dedup_elig(scfg: dict[str, Any]) -> np.ndarray:
        ck = json.dumps({k: scfg[k] for k in sorted(SIGNAL_PARAM_SPACE)}, sort_keys=True)
        cached = dedup_cache.get(ck)
        if cached is not None:
            return cached
        full_m = _eval_signal_mask(fc_full, scfg, elig_mask)
        dedup_full = deduplicate_causal_mask(code_id, sidx, full_m, cooldown_sessions=cooldown_sessions)
        res = dedup_full[elig_idx]
        dedup_cache[ck] = res
        return res

    def _eval_stage2(
        source_tag: str,
        scfg: dict[str, Any],
        h_i: int,
        y_i: int,
        *,
        stage1_baseline_scope: str = "anchor_stage2_only",
    ) -> dict[str, Any]:
        h = horizons[h_i]
        y = float(targets[y_i])
        z_i = _z_idx_for_cfg(scfg)
        a_i = _act_idx_for_cfg(scfg)
        de = _get_dedup_elig(scfg)
        mh_col = mfe_h[:, h_i]
        mc_col = mfe_c[:, h_i]
        ml_col = mae_l[:, h_i]
        er_col = end_r[:, h_i]

        tr_m = de & tr_ok[:, h_i]
        va_m = de & va_ok[:, h_i]
        te_m = de & te_ok[:, h_i]
        tr_s = _split_touch_metrics(tr_m, mh_col, mc_col, ml_col, er_col, y, float(base_tr[h_i, y_i]))
        va_s = _split_touch_metrics(va_m, mh_col, mc_col, ml_col, er_col, y, float(base_va[h_i, y_i]))
        te_s = _split_touch_metrics(te_m, mh_col, mc_col, ml_col, er_col, y, float(base_te[h_i, y_i]))

        # STRICT atomic matched (z_hkd, active_days_min) cooldown-deduplicated baselines per split.
        # NEVER silently fall back to wide baseline while keeping matched column names or matched n!
        nb_tr = int(mbase_tr_n[z_i, a_i, h_i])
        nb_va = int(mbase_va_n[z_i, a_i, h_i])
        nb_te = int(mbase_te_n[z_i, a_i, h_i])
        raw_mb_tr = float(mbase_tr[z_i, a_i, h_i, y_i])
        raw_mb_va = float(mbase_va[z_i, a_i, h_i, y_i])
        raw_mb_te = float(mbase_te[z_i, a_i, h_i, y_i])

        if np.isfinite(raw_mb_tr) and nb_tr >= 2:
            mb_tr, scope_tr = raw_mb_tr, "matched"
        else:
            mb_tr, scope_tr = np.nan, "unavailable"
        if np.isfinite(raw_mb_va) and nb_va >= 2:
            mb_va, scope_va = raw_mb_va, "matched"
        else:
            mb_va, scope_va = np.nan, "unavailable"
        if np.isfinite(raw_mb_te) and nb_te >= 2:
            mb_te, scope_te = raw_mb_te, "matched"
        else:
            mb_te, scope_te = np.nan, "unavailable"

        tr_mexc = (tr_s["hit_rate"] - mb_tr) if (scope_tr == "matched" and np.isfinite(tr_s["hit_rate"])) else np.nan
        va_mexc = (va_s["hit_rate"] - mb_va) if (scope_va == "matched" and np.isfinite(va_s["hit_rate"])) else np.nan
        te_mexc = (te_s["hit_rate"] - mb_te) if (scope_te == "matched" and np.isfinite(te_s["hit_rate"])) else np.nan
        te_mlift = (te_s["hit_rate"] / mb_te) if (scope_te == "matched" and np.isfinite(te_s["hit_rate"]) and mb_te > 0) else np.nan

        # Exact-length paired circular moving-block bootstrap (requires >= 2 full blocks of declared block_len).
        bkey = (z_i, a_i, h_i)
        skey = (z_i, a_i, h_i, y_i)
        bl_h = max(5, int(h))
        if scope_te != "matched":
            boot_se = boot_z = ci_lo = ci_hi = np.nan
            test_ci_status = "unavailable_matched_baseline"
        elif n_te_days < 2 * bl_h:
            boot_se = boot_z = ci_lo = ci_hi = np.nan
            test_ci_status = "insufficient_test_span"
        elif bkey in te_mbase_by_day_cnt and skey in te_mbase_by_day_sum:
            sm = te_m & (te_day_id_elig >= 0)
            sd = te_day_id_elig[sm]
            sh = (mh_col[sm] >= y).astype("float64")
            boot_se, boot_z, ci_lo, ci_hi = _paired_moving_block_bootstrap_diff(
                np.bincount(sd, weights=sh, minlength=n_te_days),
                np.bincount(sd, minlength=n_te_days).astype("float64"),
                te_mbase_by_day_sum[skey],
                te_mbase_by_day_cnt[bkey],
                block_len=bl_h,
                n_boot=n_boot,
                seed=seed,
            )
            test_ci_status = "ok" if (np.isfinite(ci_lo) and np.isfinite(ci_hi)) else "insufficient_signals"
        else:
            boot_se = boot_z = ci_lo = ci_hi = np.nan
            test_ci_status = "insufficient_signals"

        pq_te = _eval_path_quality(
            opens_full, highs_full, lows_full, closes_full,
            elig_idx[te_m], h, y, clean_stop=clean_stop,
        )

        # Yearly consistency reported strictly on Train+Val (so selection never peeks at Test).
        tv_ok = tr_m | va_m
        tv_yr_pos = 0
        tv_yr_tot = 0
        for yr in sorted(set(years_elig[tv_ok].tolist())):
            ym = tv_ok & (years_elig == yr)
            yb = (tr_ok[:, h_i] | va_ok[:, h_i]) & (years_elig == yr)
            if ym.sum() >= 5 and yb.sum() >= 20:
                tv_yr_tot += 1
                if float((mh_col[ym] >= y).mean()) > float((mh_col[yb] >= y).mean()):
                    tv_yr_pos += 1

        all_ok = tr_m | va_m | te_m
        yr_pos = 0
        yr_tot = 0
        for yr in sorted(set(years_elig[all_ok].tolist())):
            ym = all_ok & (years_elig == yr)
            yb = is_valid[:, h_i] & (years_elig == yr)
            if ym.sum() >= 5 and yb.sum() >= 20:
                yr_tot += 1
                if float((mh_col[ym] >= y).mean()) > float((mh_col[yb] >= y).mean()):
                    yr_pos += 1

        # STRICTLY Train+Val matched-baseline selection flags (ZERO Test leakage, ZERO silent wide fallback!).
        ns_tr = int(tr_s["n"])
        if scope_tr == "matched" and ns_tr >= 2 and nb_tr >= 2 and np.isfinite(tr_s["hit_rate"]):
            var_s = max(0.0, min(0.25, tr_s["hit_rate"] * (1.0 - tr_s["hit_rate"])))
            var_b = max(0.0, min(0.25, mb_tr * (1.0 - mb_tr)))
            tr_mz_denom = math.sqrt(var_s / float(ns_tr) + var_b / float(nb_tr))
        else:
            tr_mz_denom = np.nan
        tr_mz = float(tr_mexc / tr_mz_denom) if (np.isfinite(tr_mexc) and np.isfinite(tr_mz_denom) and tr_mz_denom > 1e-12) else np.nan
        train_val_matched_ok = (scope_tr == "matched" and scope_va == "matched")
        train_val_pos_exc = bool(
            train_val_matched_ok
            and np.isfinite(tr_mexc) and tr_mexc > 0
            and np.isfinite(va_mexc) and va_mexc > 0
        )
        all_pos_exc = bool(
            train_val_pos_exc
            and scope_te == "matched"
            and np.isfinite(te_mexc) and te_mexc > 0
        )
        passes_mt = bool(train_val_matched_ok and np.isfinite(tr_mz) and tr_mz >= z_bar)
        return {
            "source_tag": source_tag,
            "stage1_baseline_scope": stage1_baseline_scope,
            "baseline_scope_train": scope_tr,
            "baseline_scope_val": scope_va,
            "baseline_scope_test": scope_te,
            "xy_label": f"{h}d_+{int(round(y * 100))}%",
            "horizon": int(h),
            "target_y": float(y),
            "liquidity_tier": "liquid_1m+" if int(scfg["z_hkd"]) >= 1_000_000 else "micro_<1m",
            "z_hkd": int(scfg["z_hkd"]),
            "lookback": int(scfg["lookback"]),
            "vr_mode": scfg["vr_mode"],
            "vr_min": scfg["vr_min"],
            "ar_min": scfg["ar_min"],
            "active_days_min": int(scfg["active_days_min"]),
            "breakout_mode": scfg["breakout_mode"],
            "close_pos_min": scfg["close_pos_min"],
            "range_20_max": scfg["range_20_max"],
            "persist_5d_min": int(scfg["persist_5d_min"]),
            "ret_5d_max": scfg["ret_5d_max"],
            "ret_20d_min": scfg["ret_20d_min"],
            "rv20_max": scfg["rv20_max"],
            "regime_filter": scfg["regime_filter"],
            "clean_only": bool(scfg["clean_only"]),
            "rule_desc": _describe_cfg(scfg),
            "train_n": tr_s["n"],
            "train_hit_rate": tr_s["hit_rate"],
            "train_base_rate": tr_s["base_rate"],
            "train_matched_base_rate": mb_tr,
            "train_matched_base_n": nb_tr if scope_tr == "matched" else 0,
            "train_matched_base_n_raw": int(nb_tr),
            "train_excess_pp": tr_s["excess_pp"],
            "train_matched_excess_pp": tr_mexc,
            "train_lift": tr_s["lift"],
            "train_z_stat": tr_s["z_stat"],
            "train_matched_z_stat": tr_mz,
            "passes_mt_bar": passes_mt,
            "val_n": va_s["n"],
            "val_hit_rate": va_s["hit_rate"],
            "val_base_rate": va_s["base_rate"],
            "val_matched_base_rate": mb_va,
            "val_matched_base_n": nb_va if scope_va == "matched" else 0,
            "val_matched_base_n_raw": int(nb_va),
            "val_excess_pp": va_s["excess_pp"],
            "val_matched_excess_pp": va_mexc,
            "val_lift": va_s["lift"],
            "train_val_pos_excess": train_val_pos_exc,
            "tv_yearly_pos_count": tv_yr_pos,
            "tv_yearly_total_count": tv_yr_tot,
            "test_n": te_s["n"],
            "test_hit_rate": te_s["hit_rate"],
            "test_close_hit_rate": te_s["close_hit_rate"],
            "test_clean_hit_rate": pq_te["clean_hit_rate"],
            "test_base_rate": te_s["base_rate"],
            "test_matched_base_rate": mb_te,
            "test_matched_base_n": nb_te if scope_te == "matched" else 0,
            "test_matched_base_n_raw": int(nb_te),
            "test_excess_pp": te_s["excess_pp"],
            "test_matched_excess_pp": te_mexc,
            "test_lift": te_s["lift"],
            "test_matched_lift": te_mlift,
            "test_boot_se": boot_se,
            "test_boot_z": boot_z,
            "test_ci_lo": ci_lo,
            "test_ci_hi": ci_hi,
            "test_ci_status": test_ci_status,
            "test_days_to_hit_med": pq_te["days_to_hit_med"],
            "test_mae_med": te_s["mae_med"],
            "test_mae_p10": te_s["mae_p10"],
            "test_end_ret_mean": te_s["end_ret_mean"],
            "all_pos_excess_splits": all_pos_exc,
            "yearly_pos_count": yr_pos,
            "yearly_total_count": yr_tot,
            "params_json": json.dumps({k: scfg[k] for k in sorted(SIGNAL_PARAM_SPACE)}, sort_keys=True),
        }

    stage2_rows: list[dict[str, Any]] = []
    anchor_list = [*ANCHOR_CONFIGS, MC_2M_ANCHOR]
    g_dual_by_xy: dict[tuple[int, int], dict[str, Any]] = {}
    for acfg in anchor_list:
        for h_i in range(n_h):
            for y_i in range(n_y):
                row = _eval_stage2(str(acfg["anchor_name"]), acfg, h_i, y_i, stage1_baseline_scope="anchor_stage2_only")
                stage2_rows.append(row)
                if acfg["anchor_name"] == "ANCHOR_G_DUAL_REGIME_RV6":
                    g_dual_by_xy[(h_i, y_i)] = row

    def _tv_rank_key(r: dict[str, Any]) -> tuple[float, float, float]:
        ve = r["val_matched_excess_pp"]
        te = r["train_matched_excess_pp"]
        vh = r["val_hit_rate"]
        return (
            ve if np.isfinite(ve) else -9.0,
            te if np.isfinite(te) else -9.0,
            vh if np.isfinite(vh) else -9.0,
        )

    best_liq_by_xy: list[dict[str, Any]] = []
    best_all_by_xy: list[dict[str, Any]] = []
    for h_i in range(n_h):
        for y_i in range(n_y):
            key = (h_i, y_i)
            chosen_sigs: list[tuple[int, str]] = []
            seen_s: set[int] = set()
            for bucket in (top_liq_by_cell.get(key, []), top_all_by_cell.get(key, [])):
                added = 0
                for _, _, s_i, _, _, s1_scope in bucket:
                    if s_i in seen_s:
                        continue
                    seen_s.add(s_i)
                    chosen_sigs.append((s_i, s1_scope))
                    added += 1
                    if added >= per_xy_top:
                        break
            cell_rows = [
                _eval_stage2("mc_discovered", sig_configs[s_i], h_i, y_i, stage1_baseline_scope=s1_scope)
                for s_i, s1_scope in chosen_sigs
            ]
            stage2_rows.extend(cell_rows)

            valid_liq = [
                r for r in cell_rows
                if (
                    r["liquidity_tier"] == "liquid_1m+"
                    and r["baseline_scope_train"] == "matched"
                    and r["baseline_scope_val"] == "matched"
                    and r["train_val_pos_excess"]
                    and r["passes_mt_bar"]
                    and r["val_n"] >= 20
                )
            ]
            if not valid_liq:
                valid_liq = [
                    r for r in cell_rows
                    if (
                        r["liquidity_tier"] == "liquid_1m+"
                        and r["baseline_scope_train"] == "matched"
                        and r["baseline_scope_val"] == "matched"
                        and r["val_n"] >= 10
                    )
                ]
            if valid_liq:
                valid_liq.sort(key=_tv_rank_key, reverse=True)
                best_liq_by_xy.append(valid_liq[0])

            valid_all = [
                r for r in cell_rows
                if (
                    r["baseline_scope_train"] == "matched"
                    and r["baseline_scope_val"] == "matched"
                    and r["train_val_pos_excess"]
                    and r["passes_mt_bar"]
                    and r["val_n"] >= 20
                )
            ]
            if valid_all:
                valid_all.sort(key=_tv_rank_key, reverse=True)
                best_all_by_xy.append(valid_all[0])

    best_liq_map = {(r["horizon"], r["target_y"]): r for r in best_liq_by_xy}
    frontier_rows: list[dict[str, Any]] = []
    for h_i, h in enumerate(horizons):
        for y_i, y in enumerate(targets):
            cnt = int(cell_cnt[h_i, y_i])
            g_r = g_dual_by_xy[(h_i, y_i)]
            bl = best_liq_map.get((h, y))
            frontier_rows.append({
                "xy_label": f"{h}d_+{int(round(y * 100))}%",
                "horizon": int(h),
                "target_y": float(y),
                "base_tr_n": int(base_tr_n[h_i]),
                "base_val_n": int(base_va_n[h_i]),
                "base_test_n": int(base_te_n[h_i]),
                "base_tr_hit_rate": float(base_tr[h_i, y_i]),
                "base_val_hit_rate": float(base_va[h_i, y_i]),
                "base_test_hit_rate": float(base_te[h_i, y_i]),
                "g_dual_rv6_test_n": g_r["test_n"],
                "g_dual_rv6_test_hit": g_r["test_hit_rate"],
                "g_dual_rv6_test_close_hit": g_r["test_close_hit_rate"],
                "g_dual_rv6_test_clean_hit": g_r["test_clean_hit_rate"],
                "g_dual_rv6_test_lift": g_r["test_lift"],
                "g_dual_rv6_test_excess_pp": g_r["test_excess_pp"],
                "g_dual_rv6_test_mae_med": g_r["test_mae_med"],
                "g_dual_rv6_days_to_hit_med": g_r["test_days_to_hit_med"],
                "mc_screened_count": cnt,
                "mc_mean_train_hit": float(cell_sum_hit[h_i, y_i] / cnt) if cnt else np.nan,
                "mc_mean_train_excess_pp": float(cell_sum_exc[h_i, y_i] / cnt) if cnt else np.nan,
                "mc_best_train_hit": float(cell_best_hit[h_i, y_i]) if cnt else np.nan,
                "mc_best_train_excess_pp": float(cell_best_exc[h_i, y_i]) if cnt else np.nan,
                "mc_best_train_lift": float(cell_best_lift[h_i, y_i]) if cnt else np.nan,
                "best_liq1m_test_n": bl["test_n"] if bl else 0,
                "best_liq1m_test_hit": bl["test_hit_rate"] if bl else np.nan,
                "best_liq1m_test_lift": bl["test_lift"] if bl else np.nan,
                "best_liq1m_test_excess_pp": bl["test_excess_pp"] if bl else np.nan,
                "best_liq1m_test_matched_excess_pp": bl["test_matched_excess_pp"] if bl else np.nan,
                "best_liq1m_test_mae_med": bl["test_mae_med"] if bl else np.nan,
                "best_liq1m_rule_desc": bl["rule_desc"] if bl else "",
            })

    fi_rows: list[dict[str, Any]] = []
    grouped_fi: dict[str, list[dict[str, Any]]] = {}
    for (pk, pv), (cnt_f, sum_ex, sum_pf) in param_stats.items():
        if cnt_f <= 0:
            continue
        grouped_fi.setdefault(pk, []).append({
            "param": pk,
            "value": pv,
            "signal_count": int(cnt_f),
            "mean_excess_pp": float(sum_ex / cnt_f),
            "positive_cell_rate": float(sum_pf / cnt_f),
        })
    for pk, rows in sorted(
        grouped_fi.items(),
        key=lambda kv: (
            max(r["mean_excess_pp"] for r in kv[1]) - min(r["mean_excess_pp"] for r in kv[1])
            if len(kv[1]) >= 2 else 0.0
        ),
        reverse=True,
    ):
        sp = max(r["mean_excess_pp"] for r in rows) - min(r["mean_excess_pp"] for r in rows) if len(rows) >= 2 else 0.0
        for r in sorted(rows, key=lambda x: x["mean_excess_pp"], reverse=True):
            fi_rows.append({"param": r["param"], "spread_pp": sp, **{k: v for k, v in r.items() if k != "param"}})

    top_df = pd.DataFrame(stage2_rows).sort_values(
        ["train_val_pos_excess", "passes_mt_bar", "val_matched_excess_pp", "train_matched_excess_pp"],
        ascending=[False, False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    frontier_df = pd.DataFrame(frontier_rows)
    best_liq_df = pd.DataFrame(best_liq_by_xy).sort_values(
        ["horizon", "target_y"]
    ).reset_index(drop=True) if best_liq_by_xy else pd.DataFrame()
    fi_df = pd.DataFrame(fi_rows)

    frontier_df.to_csv(out_dir / "touch_xy_frontier.csv", index=False)
    best_liq_df.to_csv(out_dir / "touch_best_by_xy.csv", index=False)
    top_df.to_csv(out_dir / "touch_top_strategies.csv", index=False)
    fi_df.to_csv(out_dir / "touch_feature_importance.csv", index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    robust_liq_rows = [
        r for r in stage2_rows
        if r["source_tag"] == "mc_discovered" and r["liquidity_tier"] == "liquid_1m+"
        and r["train_val_pos_excess"] and r["passes_mt_bar"]
    ]
    robust_liq_cnt = len(robust_liq_rows)
    test_confirmed_cnt = sum(
        1 for r in robust_liq_rows
        if r["baseline_scope_test"] == "matched" and np.isfinite(r["test_matched_excess_pp"]) and r["test_matched_excess_pp"] > 0
    )
    stage2_scope_counts = {
        sp: {
            "matched": sum(1 for r in stage2_rows if r[f"baseline_scope_{sp}"] == "matched"),
            "unavailable": sum(1 for r in stage2_rows if r[f"baseline_scope_{sp}"] == "unavailable"),
        }
        for sp in ("train", "val", "test")
    }
    summary = {
        "dataset_version": bname,
        "policy_version": policy_ver,
        "code_commit": _current_git_commit(),
        "seed": int(seed),
        "n_rows_panel": int(len(panel)),
        "n_eligible_rows": int(n_elig),
        "n_signals": int(len(sig_configs)),
        "horizons": list(horizons),
        "targets": list(targets),
        "n_trials_total": int(n_trials_total),
        "n_trials_evaluated": int(n_trials_eval),
        "bonferroni_z_bar": round(z_bar, 4),
        "bonferroni_method": "heuristic_two_sided_bonferroni_alpha_0.05",
        "baseline_scope": "exact_z_hkd_active_days_cooldown_deduped_no_silent_fallback",
        "stage1_baseline_scope_counts": stage1_scope_counts,
        "stage2_baseline_scope_counts": stage2_scope_counts,
        "t_stat_method": "stage1_overlap_complement_stage2_welch_heuristic",
        "ci_method": "paired_moving_block_bootstrap_exact_length",
        "n_boot": int(n_boot),
        "selection_scope": "train_val_only_holdout_clean",
        "stage1_deduped": True,
        "strict_t1_only": bool(strict_t1_only),
        "delayed_resume_excluded_count": int(delayed_resume_cnt) if strict_t1_only else 0,
        "min_train_signals": int(min_train_signals),
        "cooldown_sessions": int(cooldown_sessions),
        "clean_stop": float(clean_stop),
        "train_end_date": str(train_end),
        "val_start_date": str(val_start),
        "val_end_date": str(val_end),
        "test_start_date": str(test_start),
        "robust_liquid_discovered_count": int(robust_liq_cnt),
        "robust_liquid_test_positive_count": int(test_confirmed_cnt),
        "elapsed_seconds": elapsed,
    }
    (out_dir / "touch_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def _fp(v: Any) -> str:
        return f"{float(v) * 100:.1f}%" if v is not None and np.isfinite(float(v)) else "—"

    def _fpp(v: Any) -> str:
        return f"{float(v) * 100:+.1f}pp" if v is not None and np.isfinite(float(v)) else "—"

    def _fl(v: Any) -> str:
        return f"{float(v):.2f}x" if v is not None and np.isfinite(float(v)) else "—"

    hdr = "| x天 \\ 目标y | " + " | ".join(f"+{int(round(y * 100))}%" for y in targets) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in targets) + " |"

    base_mat_lines = [hdr, sep]
    g_mat_lines = [hdr, sep]
    bl_mat_lines = [hdr, sep]
    for h_i, h in enumerate(horizons):
        b_cells, g_cells, bl_cells = [], [], []
        for y_i, y in enumerate(targets):
            b_cells.append(_fp(base_te[h_i, y_i]))
            gr = g_dual_by_xy[(h_i, y_i)]
            g_cells.append(f"{_fp(gr['test_hit_rate'])} ({_fl(gr['test_matched_lift'])})")
            bl = best_liq_map.get((h, y))
            bl_cells.append(f"{_fp(bl['test_hit_rate'])} ({_fl(bl['test_matched_lift'])})" if bl else "—")
        base_mat_lines.append(f"| **{h}日** | " + " | ".join(b_cells) + " |")
        g_mat_lines.append(f"| **{h}日** | " + " | ".join(g_cells) + " |")
        bl_mat_lines.append(f"| **{h}日** | " + " | ".join(bl_cells) + " |")

    md = [
        "# 短中线暴涨触达概率研究报告（无泄漏版：`x天内曾涨过 +y%`）",
        "",
        f"- 数据包：`{bname}` (`{policy_ver}` / `{summary['code_commit']}`) | 耗时：**{elapsed}s** | 种子：`{seed}`",
        f"- 规模：**{len(sig_configs):,}** 组信号 × **{n_h}** 个周期 `x` × **{n_y}** 个目标 `y` = **{n_trials_total:,}** 组（**第一阶段已去重**，训练集 ≥`{min_train_signals}` 实际评估：**{n_trials_eval:,}**）",
        f"- 基准来源统计（禁止静默混拼或逐切分回退）：Stage 1 `(signal, horizon)` = `matched_raw:{stage1_scope_counts.get('matched_raw', 0)}` / `wide_fallback:{stage1_scope_counts.get('wide_fallback', 0)}` / `unavailable:{stage1_scope_counts.get('unavailable', 0)}`；Stage 2 `matched` 覆盖 `train:{stage2_scope_counts['train']['matched']}` / `val:{stage2_scope_counts['val']['matched']}` / `test:{stage2_scope_counts['test']['matched']}`",
        f"- 入场口径：`strict_t1_only={bool(strict_t1_only)}`（排除延迟复牌入场：`{summary['delayed_resume_excluded_count']:,}` 行）",
        f"- 时间切分（严格净化 Purge + **仅用 Train/Val 选优，Test 只跑一次**）：训练截止 `{train_end}` | 验证 `{val_start} ~ {val_end}` | **留出测试 `{test_start}+`**",
        f"- 统计口径：Stage 2 严格要求同 `(z_hkd, active_days_min)` 且同冷却去重匹配基准（缺失即 `unavailable`，不再静默回退宽基准）；Welch SE 仅作启发式初筛，双侧 Bonferroni (`α=0.05`) `z_bar = {z_bar:.2f}`（**非形式化 FWER=5% 保证**）+ 测试段**精确截断配对移动区块 Bootstrap 95% CI**（`n_boot={n_boot}`）",
        f"- Train/Val 选出的高流动性策略数：**{robust_liq_cnt}**（其中留出测试段匹配超额 > 0：**{test_confirmed_cnt}**）",
        "- **重要提醒**：`曾摸到 +y%` **不是**保证能按 `+y%` 卖出的利润！结果不含佣金/印花税/滑点且存在退市幸存者偏差；请同时盯 **`匹配超额`**、**`日期分块 Bootstrap 95% CI`**、**`收盘触达`** 与 **`MAE 中位数/P10`**。",
        "",
        "## 1. 测试段随机基准命中率（闭眼买 `x天内盘中最高曾≥+y%`）",
        "",
        *base_mat_lines,
        "",
        "## 2. 锚点策略 `ANCHOR_G_DUAL_REGIME_RV6` 测试段命中率（匹配Lift）",
        "",
        *g_mat_lines,
        "",
        "## 3. Train/Val 选出的每格 `(x, y)` 最佳可交易策略（`成交额 ≥ 100万 HKD`）留出测试段表现（匹配Lift）",
        "",
        *bl_mat_lines,
        "",
        "## 4. 每格 `(x, y)` Train/Val 最优 `z≥100万` 策略留出测试详情",
        "",
        "| 组合 | 测n | 命中率 | 匹配基准 | 匹配超额 | 95%CI(分块) | 收盘触达 | clean命中 | 中位几天到 | MAE中位 | MAE P10 | 到期毛均 | 规则 |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    if not best_liq_df.empty:
        for _, r in best_liq_df.iterrows():
            d_med = f"{float(r['test_days_to_hit_med']):.1f}d" if pd.notna(r["test_days_to_hit_med"]) else "—"
            ci_s = f"[{_fpp(r['test_ci_lo'])}, {_fpp(r['test_ci_hi'])}]" if pd.notna(r["test_ci_lo"]) and pd.notna(r["test_ci_hi"]) else "—"
            md.append(
                f"| `{r['xy_label']}` | {int(r['test_n'])} | {_fp(r['test_hit_rate'])} | {_fp(r['test_matched_base_rate'])} "
                f"| {_fpp(r['test_matched_excess_pp'])} | {ci_s} | {_fp(r['test_close_hit_rate'])} "
                f"| {_fp(r['test_clean_hit_rate'])} | {d_med} | {_fp(r['test_mae_med'])} | {_fp(r['test_mae_p10'])} "
                f"| {_fp(r['test_end_ret_mean'])} | `{r['rule_desc']}` |"
            )

    md.extend(["", "## 5. 参数边际贡献 Top 10（仅训练集，按组内差幅降序）", "", "| 参数 | 差幅 | 取值 | 信号数 | 平均匹配超额 | 正超额格占比 |", "| --- | ---: | --- | ---: | ---: | ---: |"])
    if not fi_df.empty:
        top_params = fi_df["param"].drop_duplicates().tolist()[:10]
        for pk in top_params:
            sub = fi_df[fi_df["param"] == pk].head(2)
            for _, r in sub.iterrows():
                md.append(
                    f"| `{pk}` | {_fpp(r['spread_pp'])} | `{r['value']}` | {int(r['signal_count'])} "
                    f"| {_fpp(r['mean_excess_pp'])} | {_fp(r['positive_cell_rate'])} |"
                )

    (out_dir / "touch_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pbar_t.finish(f"触达概率矩阵完成！耗时 {round(time.perf_counter() - t0, 2)}s · 有效评估 {n_trials_eval:,} 组")
    return {
        "output_dir": str(out_dir),
        "summary": summary,
        "report_md": str(out_dir / "touch_report.md"),
        "frontier_csv": str(out_dir / "touch_xy_frontier.csv"),
        "best_by_xy_csv": str(out_dir / "touch_best_by_xy.csv"),
    }
