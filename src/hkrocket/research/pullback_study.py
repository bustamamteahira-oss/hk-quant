from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..progress import ProgressBar
from .monte_carlo import _current_git_commit, _make_chronological_splits
from .surge_study import (
    OUTCOME_AMBIGUOUS,
    OUTCOME_LOWER_HIT,
    OUTCOME_TIMEOUT,
    OUTCOME_UPPER_HIT,
    build_unified_surge_features,
    compute_causal_market_regime,
    deduplicate_causal_mask,
    validate_bundle_dir,
)

LOG = logging.getLogger(__name__)

PULLBACK_SCHEMA_VERSION = "pullback_study_v2_4_causal_limit_audited"
MAX_WAIT_COHORT = 8
ATR_WINDOW = 14
ATR_MIN_PERIODS = 10
VOL20_WINDOW = 20
VOL20_MIN_PERIODS = 15

_CANCEL_STATUSES = (
    "cancelled_support_break",
    "cancelled_chase_gap",
    "cancelled_gap_below_support",
    "cancelled_lost_reclaim_open",
    "cancelled_struct_stop_too_tight",
    "cancelled_invalid_struct_stop",
)
_INSUFFICIENT_STATUSES = (
    "insufficient_structure_reference",
    "insufficient_volume_reference",
    "insufficient_amount_data",
)


@dataclass(frozen=True)
class EntryModeSpec:
    name: str
    label_zh: str
    kind: str
    # "chase_open" | "limit_retest" | "dryup_reclaim" | "dryup_no_confirm" | "failed_retest"
    max_wait: int = MAX_WAIT_COHORT
    fill_scenario: str = "base"  # "conservative" | "base" | "optimistic" (for limit_retest assumed_fill)
    structural_stop: bool = False
    vol_vs_sig_max: float = 0.60
    vol_vs_pre20_max: float = 1.20
    max_confirm_gap: float = 0.03
    min_pullback_depth: float = 0.02
    support_atr_mult: float = 0.50
    min_retest_amount: float = 300_000.0
    min_struct_sl_pct: float = 0.01


DEFAULT_ENTRY_MODES: tuple[EntryModeSpec, ...] = (
    EntryModeSpec("A_chase_t1_open", "A·次日开盘追入(基准)", "chase_open", max_wait=1),
    EntryModeSpec("B_retest_limit_cons", "B·回踩锚位限价(保守·假设成交区间)", "limit_retest", fill_scenario="conservative"),
    EntryModeSpec("B_retest_limit_base", "B·回踩锚位限价(基准·假设成交区间)", "limit_retest", fill_scenario="base"),
    EntryModeSpec("B_retest_limit_opt", "B·回踩锚位限价(乐观·接近限价代理成交，钳制在日内区间)", "limit_retest", fill_scenario="optimistic"),
    EntryModeSpec("C_dryup_reclaim_fixed", "C·缩量回踩+收复确认+次日开盘(固定止损)", "dryup_reclaim", structural_stop=False),
    EntryModeSpec("C_dryup_reclaim_struct", "C·缩量回踩+收复确认+次日开盘(结构止损)", "dryup_reclaim", structural_stop=True),
    EntryModeSpec("D_dryup_no_confirm", "D·缩量回踩未确认+次日开盘(消融对照)", "dryup_no_confirm"),
    EntryModeSpec("E_failed_retest_ctrl", "E·跌破支撑失效+次日开盘(反例对照)", "failed_retest"),
)

PULLBACK_RULE_SPECS: tuple[dict[str, Any], ...] = (
    {"rule": "TOUCH_10D_P15_VR5_P3", "label_zh": "10天冲+15%", "horizon": 10, "profit_take": 0.15, "stop_loss": -0.15, "level_col": "high_max_40_prev"},
    {"rule": "TOUCH_15D_P15_VR4_P4", "label_zh": "15天冲+15%", "horizon": 15, "profit_take": 0.15, "stop_loss": -0.15, "level_col": "signal_mid"},
    {"rule": "TOUCH_15D_P30_VR5_P4", "label_zh": "15天冲+30%", "horizon": 15, "profit_take": 0.30, "stop_loss": -0.15, "level_col": "high_max_40_prev"},
    {"rule": "G_HYBRID_FRESH_IGNITION", "label_zh": "20天混合启动(G)", "horizon": 20, "profit_take": 0.30, "stop_loss": -0.15, "level_col": "high_max_40_prev"},
    {"rule": "G_DUAL_RV6_H30_P50_S20", "label_zh": "30天冷静启动(G+环境+低波)", "horizon": 30, "profit_take": 0.50, "stop_loss": -0.20, "level_col": "high_max_40_prev"},
    {"rule": "MC_2M_BRK10_P4_H30_P50_S20", "label_zh": "30天200万活跃10日突破", "horizon": 30, "profit_take": 0.50, "stop_loss": -0.20, "level_col": "high_max_10_prev"},
)


def _bar_valid_tradable(o: float, h: float, low: float, c: float, v: float) -> bool:
    return (
        np.isfinite(o) and np.isfinite(h) and np.isfinite(low) and np.isfinite(c) and np.isfinite(v)
        and o > 0.0 and h > 0.0 and low > 0.0 and c > 0.0 and v > 0.0
        and h >= low and h >= max(o, c) and low <= min(o, c)
    )


def _ohlc_valid_positive(o: float, h: float, low: float, c: float) -> bool:
    return (
        np.isfinite(o) and np.isfinite(h) and np.isfinite(low) and np.isfinite(c)
        and o > 0.0 and h > 0.0 and low > 0.0 and c > 0.0
        and h >= low and h >= max(o, c) and low <= min(o, c)
    )


def _compute_causal_structural_arrays(
    code_id: np.ndarray,
    sidx: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
    opens: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized strictly causal ``atr_14`` (min 10/14 positive-vol valid OHLC TRs) and ``vol_mean_20_prev``."""
    n = len(code_id)
    if n == 0:
        return np.array([], dtype="float64"), np.array([], dtype="float64")

    pos_vol = np.isfinite(vols) & (vols > 0.0)
    if opens is not None:
        ok_cur = (
            np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes)
            & (opens > 0.0) & (highs > 0.0) & (lows > 0.0) & (closes > 0.0)
            & (highs >= lows) & (highs >= np.maximum(opens, closes)) & (lows <= np.minimum(opens, closes))
            & pos_vol
        )
    else:
        ok_cur = (
            np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes)
            & (lows > 0.0) & (highs >= lows) & (lows <= closes) & (closes <= highs)
            & pos_vol
        )

    same_prev = np.zeros(n, dtype=bool)
    prev_ok = np.zeros(n, dtype=bool)
    if n > 1:
        same_prev[1:] = (code_id[1:] == code_id[:-1]) & (sidx[1:] == sidx[:-1] + 1)
        prev_ok[1:] = same_prev[1:] & ok_cur[:-1]

    hl = highs - lows
    tr = np.where(ok_cur, hl, np.nan)
    if n > 1:
        pc = closes[:-1]
        tr_adj = np.maximum(hl[1:], np.maximum(np.abs(highs[1:] - pc), np.abs(lows[1:] - pc)))
        use_adj = ok_cur[1:] & prev_ok[1:]
        tr[1:] = np.where(use_adj, tr_adj, tr[1:])

    clean_vols = np.where(pos_vol, vols, np.nan)
    df = pd.DataFrame({"c": code_id, "s": sidx, "tr": tr, "v": clean_vols})
    g = df.groupby("c", sort=False)

    atr_vals = g["tr"].rolling(ATR_WINDOW, min_periods=ATR_MIN_PERIODS).mean().reset_index(level=0, drop=True).to_numpy(dtype="float64")
    s_shift_atr = g["s"].shift(ATR_WINDOW - 1).to_numpy(dtype="float64")
    atr_ok = (sidx.astype("float64") - s_shift_atr) == float(ATR_WINDOW - 1)
    atr14 = np.where(atr_ok, atr_vals, np.nan)

    v_prev = g["v"].shift(1)
    v_roll = v_prev.groupby(df["c"], sort=False).rolling(VOL20_WINDOW, min_periods=VOL20_MIN_PERIODS).mean().reset_index(level=0, drop=True).to_numpy(dtype="float64")
    s_shift_v = g["s"].shift(VOL20_WINDOW).to_numpy(dtype="float64")
    v_ok = (sidx.astype("float64") - s_shift_v) == float(VOL20_WINDOW)
    vol_ma20_prev = np.where(v_ok, v_roll, np.nan)
    return atr14, vol_ma20_prev


def _eval_rule_masks(panel: pd.DataFrame, regime_daily: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build exact rule masks matching ``daily_monitor.py``."""
    n = len(panel)
    if not regime_daily.empty:
        rmap = regime_daily.set_index("trade_date")
        breadth = pd.to_numeric(panel["trade_date"].map(rmap["mkt_breadth_above_ma20"]), errors="coerce").to_numpy(dtype="float64")
        reg_dual = panel["trade_date"].map(rmap["regime_on_dual"]).fillna(False).to_numpy(dtype=bool)
    else:
        breadth = np.full(n, np.nan, dtype="float64")
        reg_dual = np.zeros(n, dtype=bool)

    amt = pd.to_numeric(panel["amount"], errors="coerce").to_numpy(dtype="float64")
    act20 = pd.to_numeric(panel["active_days_20"], errors="coerce").to_numpy(dtype="float64")
    raw_c = pd.to_numeric(panel["raw_close"], errors="coerce").to_numpy(dtype="float64")
    cpos = pd.to_numeric(panel["close_pos"], errors="coerce").to_numpy(dtype="float64")
    rng20 = pd.to_numeric(panel["range_20_prev"], errors="coerce").to_numpy(dtype="float64")
    rv20 = pd.to_numeric(panel["rv_20_prev"], errors="coerce").to_numpy(dtype="float64")
    ret5 = pd.to_numeric(panel["ret_5d"], errors="coerce").to_numpy(dtype="float64")
    ret20 = pd.to_numeric(panel["ret_20d"], errors="coerce").to_numpy(dtype="float64") if "ret_20d" in panel.columns else np.full(n, np.nan)
    pers5 = pd.to_numeric(panel["persist_amt_5d"], errors="coerce").to_numpy(dtype="float64")
    brk10 = panel["breakout_10"].fillna(False).to_numpy(dtype=bool)
    brk40 = panel["breakout_40"].fillna(False).to_numpy(dtype=bool)
    vr5_m = pd.to_numeric(panel["vr5_mean"], errors="coerce").to_numpy(dtype="float64") if "vr5_mean" in panel.columns else np.full(n, np.nan)
    ar5_m = pd.to_numeric(panel["ar5_med"], errors="coerce").to_numpy(dtype="float64") if "ar5_med" in panel.columns else np.full(n, np.nan)
    vr10_med = pd.to_numeric(panel["vr10_med"], errors="coerce").to_numpy(dtype="float64") if "vr10_med" in panel.columns else np.full(n, np.nan)
    ar10_med = pd.to_numeric(panel["ar10_med"], errors="coerce").to_numpy(dtype="float64") if "ar10_med" in panel.columns else np.full(n, np.nan)
    vr20_m = pd.to_numeric(panel["vr20_mean"], errors="coerce").to_numpy(dtype="float64")
    ca_prev = panel["ca_prev_5s"].fillna(False).to_numpy(dtype=bool) if "ca_prev_5s" in panel.columns else np.zeros(n, dtype=bool)
    post_res = panel["is_post_resume"].fillna(False).to_numpy(dtype=bool) if "is_post_resume" in panel.columns else np.zeros(n, dtype=bool)
    is_clean = (~ca_prev) & (~post_res)

    raw_ge_010 = np.isfinite(raw_c) & (raw_c >= 0.10)
    liq_10 = np.isfinite(act20) & (act20 >= 10)
    liq_z = liq_10 & np.isfinite(amt) & (amt >= 1_000_000.0)
    f_pvb40 = liq_z & raw_ge_010 & np.isfinite(vr20_m) & (vr20_m >= 2.0) & brk40 & np.isfinite(cpos) & (cpos >= 0.70)
    g_hybrid = f_pvb40 & np.isfinite(pers5) & (pers5 >= 3) & np.isfinite(rng20) & (rng20 <= 0.40) & np.isfinite(ret5) & (ret5 <= 0.35)

    return {
        "TOUCH_10D_P15_VR5_P3": (
            raw_ge_010 & np.isfinite(act20) & (act20 >= 15) & np.isfinite(amt) & (amt >= 2_000_000.0)
            & np.isfinite(vr5_m) & (vr5_m >= 5.0) & np.isfinite(ar5_m) & (ar5_m >= 3.0)
            & brk40 & np.isfinite(cpos) & (cpos >= 0.80) & np.isfinite(pers5) & (pers5 >= 3)
            & np.isfinite(breadth) & (breadth >= 0.40) & is_clean
        ),
        "TOUCH_15D_P15_VR4_P4": (
            raw_ge_010 & np.isfinite(act20) & (act20 >= 12) & np.isfinite(amt) & (amt >= 1_000_000.0)
            & np.isfinite(vr5_m) & (vr5_m >= 4.0) & np.isfinite(cpos) & (cpos >= 0.70)
            & np.isfinite(pers5) & (pers5 >= 4) & np.isfinite(ret20) & (ret20 >= 0.05)
        ),
        "TOUCH_15D_P30_VR5_P4": (
            raw_ge_010 & np.isfinite(act20) & (act20 >= 15) & np.isfinite(amt) & (amt >= 3_000_000.0)
            & np.isfinite(vr20_m) & (vr20_m >= 5.0) & brk40 & np.isfinite(pers5) & (pers5 >= 4) & is_clean
        ),
        "G_HYBRID_FRESH_IGNITION": g_hybrid,
        "G_DUAL_RV6_H30_P50_S20": g_hybrid & np.isfinite(rv20) & (rv20 < 0.06) & reg_dual,
        "MC_2M_BRK10_P4_H30_P50_S20": (
            raw_ge_010 & np.isfinite(act20) & (act20 >= 12) & np.isfinite(amt) & (amt >= 2_000_000.0)
            & np.isfinite(vr10_med) & (vr10_med >= 2.5) & np.isfinite(ar10_med) & (ar10_med >= 1.5)
            & brk10 & np.isfinite(pers5) & (pers5 >= 4) & np.isfinite(ret5) & (ret5 <= 0.25) & reg_dual
        ),
    }


def _simulate_single_entry(
    code_id: np.ndarray,
    sidx: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
    amts: np.ndarray,
    brk_levels: np.ndarray,
    atr14_arr: np.ndarray,
    vol_ma20_prev_arr: np.ndarray,
    sig_pos: int,
    spec: EntryModeSpec,
    *,
    horizon: int,
    profit_take: float,
    stop_loss: float,
    return_diag: bool = False,
) -> tuple[Any, ...]:
    """Simulate one causal entry + forward triple barrier with STRICT exit-truncated MAE/MFE.

    When ``return_diag=True``, returns ``(status, fill_result_or_none, diag_dict)`` so cohort-level
    diagnostics like ``retest_seen`` and ``hv_down_after_retest`` cover unfilled/cancelled signals too.
    """
    diag: dict[str, Any] = {"retest_seen": False, "hv_down_after_retest": False}

    def _ret(status: str, payload: dict[str, Any] | None = None) -> tuple[Any, ...]:
        return (status, payload, diag) if return_diag else (status, payload)

    n_tot = len(code_id)
    sig_c = int(code_id[sig_pos])
    sig_s = int(sidx[sig_pos])
    sig_close = float(closes[sig_pos])
    sig_vol = float(vols[sig_pos])
    if not (np.isfinite(sig_close) and sig_close > 0.0 and np.isfinite(sig_vol) and sig_vol > 0.0):
        return _ret("gap_or_bad")

    raw_brk = float(brk_levels[sig_pos]) if np.isfinite(brk_levels[sig_pos]) else np.nan
    raw_atr = float(atr14_arr[sig_pos]) if np.isfinite(atr14_arr[sig_pos]) else np.nan
    if spec.kind != "chase_open":
        if not (np.isfinite(raw_brk) and raw_brk > 0.0 and np.isfinite(raw_atr) and raw_atr > 0.0):
            return _ret("insufficient_structure_reference")
    brk_lvl = raw_brk
    atr = raw_atr

    pre_vol20 = float(vol_ma20_prev_arr[sig_pos]) if np.isfinite(vol_ma20_prev_arr[sig_pos]) and vol_ma20_prev_arr[sig_pos] > 0 else np.nan
    if spec.kind in ("dryup_reclaim", "dryup_no_confirm") and not (np.isfinite(pre_vol20) and pre_vol20 > 0.0):
        return _ret("insufficient_volume_reference")

    tol = spec.support_atr_mult * atr if np.isfinite(atr) else np.nan
    support_floor = (brk_lvl - tol) if (np.isfinite(brk_lvl) and np.isfinite(tol)) else np.nan
    support_zone_top = (brk_lvl + tol) if (np.isfinite(brk_lvl) and np.isfinite(tol)) else np.nan

    fill_pos = -1
    fill_px = np.nan
    wait_s = 0
    pb_low = np.inf
    pb_depth = np.nan
    pb_vol_vs_sig = np.nan
    pb_vol_vs_pre20 = np.nan
    entry_gap_after_confirm = np.nan
    max_w = max(1, int(spec.max_wait))

    if spec.kind == "chase_open":
        p = sig_pos + 1
        if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + 1:
            return _ret("gap_or_bad")
        if not _bar_valid_tradable(opens[p], highs[p], lows[p], closes[p], vols[p]):
            return _ret("gap_or_bad")
        fill_pos = p
        fill_px = float(opens[p])
        wait_s = 1
        entry_gap_after_confirm = float(opens[p] / sig_close - 1.0)
    elif spec.kind == "limit_retest":
        # Causal assumed-fill sensitivity proxy around anchor level (NOT guaranteed real fills!).
        # Order of events on bar p: (1) open gap below support cancels BEFORE fill,
        # (2) intraday touch fills clamped inside [low, open], (3) ONLY unfilled orders
        # cancel on closing below support_floor (prevents intraday-close lookahead!).
        limit_px = brk_lvl * 1.005
        trig_mult = 0.995 if spec.fill_scenario == "conservative" else (1.005 if spec.fill_scenario == "optimistic" else 1.000)
        trig_px = limit_px * trig_mult
        for w in range(1, max_w + 1):
            p = sig_pos + w
            if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + w:
                return _ret("gap_or_bad")
            if not _bar_valid_tradable(opens[p], highs[p], lows[p], closes[p], vols[p]):
                return _ret("gap_or_bad")
            if opens[p] < support_floor:
                return _ret("cancelled_gap_below_support")
            if lows[p] <= trig_px:
                fill_px = float(min(opens[p], max(limit_px, lows[p])))
                if fill_px < support_floor:
                    return _ret("cancelled_gap_below_support")
                fill_pos = p
                wait_s = w
                pb_low = float(lows[p])
                pb_depth = float((sig_close - lows[p]) / sig_close)
                pb_vol_vs_sig = float(vols[p] / sig_vol)
                pb_vol_vs_pre20 = float(vols[p] / pre_vol20) if np.isfinite(pre_vol20) else np.nan
                break
            if closes[p] < support_floor:
                return _ret("cancelled_support_break")
        if fill_pos < 0:
            return _ret("unfilled")
    elif spec.kind in ("dryup_reclaim", "dryup_no_confirm"):
        retest_pos = -1
        retest_vol = np.nan
        for w in range(1, max_w + 1):
            p = sig_pos + w
            if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + w:
                return _ret("gap_or_bad")
            if not _bar_valid_tradable(opens[p], highs[p], lows[p], closes[p], vols[p]):
                return _ret("gap_or_bad")
            depth_p = float((sig_close - lows[p]) / sig_close)
            in_zone = (lows[p] <= support_zone_top) and (depth_p >= spec.min_pullback_depth)
            dry_vs_sig = vols[p] <= spec.vol_vs_sig_max * sig_vol
            dry_vs_pre20 = vols[p] <= spec.vol_vs_pre20_max * pre_vol20

            # Record heavy-volume down day after retest BEFORE exiting on support break so the most
            # severe breakdown cases enter both numerator and denominator of hv_down_after_retest_rate.
            if retest_pos >= 0 and (not dry_vs_sig or not dry_vs_pre20) and closes[p] < closes[p - 1]:
                diag["hv_down_after_retest"] = True
            if closes[p] < support_floor:
                return _ret("cancelled_support_break")

            if retest_pos < 0:
                if in_zone and dry_vs_sig and dry_vs_pre20:
                    if not np.isfinite(amts[p]):
                        return _ret("insufficient_amount_data")
                    if amts[p] < spec.min_retest_amount:
                        continue
                    retest_pos = p
                    diag["retest_seen"] = True
                    retest_vol = float(vols[p])
                    pb_low = float(lows[p])
                    pb_depth = depth_p
                    pb_vol_vs_sig = float(vols[p] / sig_vol)
                    pb_vol_vs_pre20 = float(vols[p] / pre_vol20)
                    if spec.kind == "dryup_no_confirm":
                        nxt = p + 1
                        if nxt >= n_tot or int(code_id[nxt]) != sig_c or int(sidx[nxt]) != int(sidx[p]) + 1:
                            return _ret("gap_or_bad")
                        if not _bar_valid_tradable(opens[nxt], highs[nxt], lows[nxt], closes[nxt], vols[nxt]):
                            return _ret("gap_or_bad")
                        gap_ret = float(opens[nxt] / closes[p] - 1.0)
                        if gap_ret > spec.max_confirm_gap:
                            return _ret("cancelled_chase_gap")
                        if opens[nxt] < support_floor:
                            return _ret("cancelled_gap_below_support")
                        fill_pos = nxt
                        fill_px = float(opens[nxt])
                        wait_s = w + 1
                        entry_gap_after_confirm = gap_ret
                        break
            else:
                if lows[p] < pb_low:
                    pb_low = float(lows[p])
                    pb_depth = max(pb_depth, depth_p)
                broke_prev_high = closes[p] > highs[p - 1]
                reclaimed_lvl = closes[p] >= brk_lvl
                mild_vol = (vols[p] >= retest_vol) and (vols[p] <= 2.0 * sig_vol)
                if broke_prev_high and reclaimed_lvl and mild_vol:
                    nxt = p + 1
                    if nxt >= n_tot or int(code_id[nxt]) != sig_c or int(sidx[nxt]) != int(sidx[p]) + 1:
                        return _ret("gap_or_bad")
                    if not _bar_valid_tradable(opens[nxt], highs[nxt], lows[nxt], closes[nxt], vols[nxt]):
                        return _ret("gap_or_bad")
                    gap_ret = float(opens[nxt] / closes[p] - 1.0)
                    if gap_ret > spec.max_confirm_gap:
                        return _ret("cancelled_chase_gap")
                    if opens[nxt] < support_floor:
                        return _ret("cancelled_gap_below_support")
                    if opens[nxt] < brk_lvl:
                        return _ret("cancelled_lost_reclaim_open")
                    fill_pos = nxt
                    fill_px = float(opens[nxt])
                    wait_s = w + 1
                    entry_gap_after_confirm = gap_ret
                    break
        if fill_pos < 0:
            return _ret("unfilled")
    elif spec.kind == "failed_retest":
        for w in range(1, max_w + 1):
            p = sig_pos + w
            if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + w:
                return _ret("gap_or_bad")
            if not _bar_valid_tradable(opens[p], highs[p], lows[p], closes[p], vols[p]):
                return _ret("gap_or_bad")
            if closes[p] < support_floor:
                nxt = p + 1
                if nxt >= n_tot or int(code_id[nxt]) != sig_c or int(sidx[nxt]) != int(sidx[p]) + 1:
                    return _ret("gap_or_bad")
                if not _bar_valid_tradable(opens[nxt], highs[nxt], lows[nxt], closes[nxt], vols[nxt]):
                    return _ret("gap_or_bad")
                fill_pos = nxt
                fill_px = float(opens[nxt])
                wait_s = w + 1
                pb_low = float(lows[p])
                pb_depth = float((sig_close - lows[p]) / sig_close)
                break
        if fill_pos < 0:
            return _ret("unfilled")
    else:
        raise ValueError(f"Unknown entry mode kind: {spec.kind}")

    if not (np.isfinite(fill_px) and fill_px > 0.0):
        return _ret("gap_or_bad")

    eff_sl = float(stop_loss)
    if spec.structural_stop:
        if not (np.isfinite(pb_low) and pb_low > 0.0 and np.isfinite(atr) and atr > 0.0):
            return _ret("cancelled_invalid_struct_stop")
        struct_px = pb_low - 0.5 * atr
        struct_sl = struct_px / fill_px - 1.0
        if not np.isfinite(struct_sl) or struct_sl >= 0.0:
            return _ret("cancelled_invalid_struct_stop")
        if struct_sl > -float(spec.min_struct_sl_pct):
            return _ret("cancelled_struct_stop_too_tight")
        eff_sl = max(float(stop_loss), float(struct_sl))

    upper = fill_px * (1.0 + profit_take)
    lower = fill_px * (1.0 + eff_sl)

    enters_at_open = spec.kind in ("chase_open", "dryup_reclaim", "dryup_no_confirm", "failed_retest")
    start_offset = 0 if enters_at_open else 1
    end_offset = start_offset + horizon - 1

    mfe_until = 0.0
    mae_until = 0.0
    mfe_full = -np.inf
    mae_full = np.inf
    u_any_until = False
    exit_ambig = False
    outcome = 0
    gret = np.nan
    fw_contiguous = True
    fw_bad_after_exit = False
    fw_gap_after_exit = False
    fw_partial_after_exit = False
    fw_obs_ok = 0
    last_valid_pos = -1

    if spec.kind == "limit_retest":
        lo_r0 = float(lows[fill_pos] / fill_px - 1.0)
        hi_r0 = float(highs[fill_pos] / fill_px - 1.0)
        mae_full = min(mae_full, lo_r0)
        mfe_full = max(mfe_full, hi_r0)
        hit_dn0 = lows[fill_pos] <= lower
        hit_up0 = highs[fill_pos] >= upper
        if hit_dn0 and hit_up0:
            outcome = OUTCOME_AMBIGUOUS
            gret = eff_sl
            mae_until = min(mae_until, eff_sl)
            exit_ambig = True
        elif hit_dn0:
            outcome = OUTCOME_LOWER_HIT
            gret = eff_sl
            mae_until = min(mae_until, eff_sl)
            exit_ambig = bool(hi_r0 > mfe_until or lo_r0 < mae_until)
        else:
            mae_until = min(mae_until, lo_r0)
            if hit_up0:
                exit_ambig = True

    for k in range(start_offset, end_offset + 1):
        pk = fill_pos + k
        if pk >= n_tot or int(code_id[pk]) != sig_c:
            if outcome == 0:
                return _ret("gap_or_bad")
            fw_partial_after_exit = True
            fw_contiguous = False
            break
        if int(sidx[pk]) != int(sidx[fill_pos]) + k:
            if outcome == 0:
                return _ret("gap_or_bad")
            fw_gap_after_exit = True
            fw_contiguous = False
            break
        if not _bar_valid_tradable(opens[pk], highs[pk], lows[pk], closes[pk], vols[pk]):
            if outcome == 0:
                return _ret("gap_or_bad")
            fw_bad_after_exit = True
            fw_contiguous = False
            continue
        last_valid_pos = pk
        hi_r = float(highs[pk] / fill_px - 1.0)
        lo_r = float(lows[pk] / fill_px - 1.0)
        op_r = float(opens[pk] / fill_px - 1.0)
        if fw_contiguous:
            if hi_r > mfe_full:
                mfe_full = hi_r
            if lo_r < mae_full:
                mae_full = lo_r
            fw_obs_ok += 1

        if outcome != 0:
            continue

        hit_up = highs[pk] >= upper
        hit_dn = lows[pk] <= lower
        check_gap = (k > 0)
        if check_gap and opens[pk] >= upper:
            mfe_until = max(mfe_until, op_r)
            mae_until = min(mae_until, op_r)
            u_any_until = True
            exit_ambig = False
            outcome = OUTCOME_UPPER_HIT
            gret = op_r
        elif check_gap and opens[pk] <= lower:
            mfe_until = max(mfe_until, op_r)
            mae_until = min(mae_until, op_r)
            exit_ambig = False
            outcome = OUTCOME_LOWER_HIT
            gret = op_r
        elif hit_up and hit_dn:
            mfe_until = max(mfe_until, eff_sl)
            mae_until = min(mae_until, eff_sl)
            exit_ambig = True
            outcome = OUTCOME_AMBIGUOUS
            gret = eff_sl
        elif hit_up:
            mfe_until = max(mfe_until, float(profit_take))
            mae_until = min(mae_until, float(profit_take))
            u_any_until = True
            exit_ambig = bool(lo_r < mae_until or hi_r > mfe_until)
            outcome = OUTCOME_UPPER_HIT
            gret = float(profit_take)
        elif hit_dn:
            mfe_until = max(mfe_until, eff_sl)
            mae_until = min(mae_until, eff_sl)
            exit_ambig = bool(hi_r > mfe_until or lo_r < mae_until)
            outcome = OUTCOME_LOWER_HIT
            gret = eff_sl
        else:
            mfe_until = max(mfe_until, hi_r)
            mae_until = min(mae_until, lo_r)

    if outcome == 0:
        if last_valid_pos < 0 or last_valid_pos != fill_pos + end_offset:
            return _ret("gap_or_bad")
        outcome = OUTCOME_TIMEOUT
        gret = float(closes[last_valid_pos] / fill_px - 1.0)

    if fw_bad_after_exit:
        fw_status = "bad_bar_after_exit"
    elif fw_gap_after_exit:
        fw_status = "gap_after_exit"
    elif fw_partial_after_exit or fw_obs_ok < horizon:
        fw_status = "partial_after_exit"
    else:
        fw_status = "complete"

    return _ret("filled", {
        "gross_return": gret,
        "outcome": float(outcome),
        "mfe_until_exit": float(mfe_until),
        "mae_until_exit": float(mae_until),
        "mfe_full_window": float(mfe_full) if np.isfinite(mfe_full) else np.nan,
        "mae_full_window": float(mae_full) if np.isfinite(mae_full) else np.nan,
        "full_window_status": fw_status,
        "upper_hit_any_until_exit": 1.0 if u_any_until else 0.0,
        "exit_day_path_ambiguous": 1.0 if exit_ambig else 0.0,
        "hv_down_after_retest": 1.0 if diag["hv_down_after_retest"] else 0.0,
        "wait_sessions": float(wait_s),
        "pullback_depth": float(pb_depth) if np.isfinite(pb_depth) else np.nan,
        "pb_vol_vs_sig": float(pb_vol_vs_sig) if np.isfinite(pb_vol_vs_sig) else np.nan,
        "pb_vol_vs_pre20": float(pb_vol_vs_pre20) if np.isfinite(pb_vol_vs_pre20) else np.nan,
        "entry_gap_after_confirm": float(entry_gap_after_confirm) if np.isfinite(entry_gap_after_confirm) else np.nan,
    })


def run_pullback_study(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path = "reports/pullback_study_latest",
    cooldown_sessions: int = 10,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    ca_proximity_sessions: int = 5,
    entry_modes: tuple[EntryModeSpec, ...] = DEFAULT_ENTRY_MODES,
    _panel_override: pd.DataFrame | None = None,
    _sidx_to_date_override: dict[int, date] | None = None,
) -> dict[str, Any]:
    """Compare chase T+1 open vs true breakout-retest-reclaim entries on an IDENTICAL signal cohort."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pbar = ProgressBar(3 + len(PULLBACK_RULE_SPECS) * 3, "初始化回踩确认对比研究 (v2.4)")
    pbar.start()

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
        pbar.set(0, f"加载数据包并构建特征 ({bname})...", force=True)
        panel = build_unified_surge_features(bdir, ca_proximity_sessions=ca_proximity_sessions)

    if panel.empty:
        raise ValueError("Feature panel is empty")
    pbar.advance(1, f"计算市场状态与规则掩码 ({len(panel):,} 行)...", force=True)

    panel = panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
    regime_daily = compute_causal_market_regime(panel)
    rule_masks = _eval_rule_masks(panel, regime_daily)

    code_id = pd.factorize(panel["stock_code"].astype(str), sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    trade_dates = panel["trade_date"].to_numpy(dtype=object)
    opens = pd.to_numeric(panel["tr_open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(panel["tr_high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(panel["tr_low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(panel["tr_close"], errors="coerce").to_numpy(dtype="float64")
    vols = pd.to_numeric(panel["volume"], errors="coerce").to_numpy(dtype="float64")
    amts = pd.to_numeric(panel["amount"], errors="coerce").to_numpy(dtype="float64")
    signal_mid = np.where(
        np.isfinite(opens) & np.isfinite(closes) & (opens > 0.0) & (closes > 0.0),
        0.5 * (opens + closes),
        np.nan,
    )

    pbar.advance(1, "计算因果 ATR14 与 20 日均量支撑数组...", force=True)
    atr14_arr, vol_ma20_prev_arr = _compute_causal_structural_arrays(code_id, sidx, highs, lows, closes, vols, opens=opens)

    train_end, val_start, val_end, test_start, raw_tr, raw_va, raw_te = _make_chronological_splits(
        trade_dates, train_frac=train_frac, val_frac=val_frac,
    )
    split_defs = (
        ("train", raw_tr, val_start),
        ("val", raw_va, test_start),
        ("test", raw_te, None),
    )
    max_wait_all = max(int(m.max_wait) for m in entry_modes)

    rows: list[dict[str, Any]] = []
    for rspec in PULLBACK_RULE_SPECS:
        rname = str(rspec["rule"])
        horizon = int(rspec["horizon"])
        lvl_col = str(rspec["level_col"])
        if lvl_col == "signal_mid":
            brk_levels = signal_mid
        elif lvl_col in panel.columns:
            brk_levels = pd.to_numeric(panel[lvl_col], errors="coerce").to_numpy(dtype="float64")
        else:
            brk_levels = np.full(len(panel), np.nan, dtype="float64")
        dedup_m = deduplicate_causal_mask(code_id, sidx, rule_masks[rname], cooldown_sessions=cooldown_sessions)
        sig_idx_all = np.flatnonzero(dedup_m)

        needed_span = max_wait_all + 1 + horizon
        for split_name, split_mask, cutoff in split_defs:
            pbar.advance(1, f"评估 {rname} · {split_name}...", force=True)
            cand_idx = sig_idx_all[split_mask[sig_idx_all]]
            cohort_idx: list[int] = []
            excluded_boundary_n = 0
            for sp in cand_idx.tolist():
                end_bound_date = sidx_to_date.get(int(sidx[sp]) + needed_span)
                if end_bound_date is None or (cutoff is not None and end_bound_date >= cutoff):
                    excluded_boundary_n += 1
                    continue
                cohort_idx.append(sp)
            cohort_n = len(cohort_idx)

            for spec in entry_modes:
                filled: list[dict[str, Any]] = []
                counts: dict[str, int] = {
                    "unfilled": 0,
                    **{s: 0 for s in _CANCEL_STATUSES},
                    **{s: 0 for s in _INSUFFICIENT_STATUSES},
                    "gap_or_bad": 0,
                }
                retest_seen_n = 0
                hv_down_all_retest_n = 0
                for sp in cohort_idx:
                    st, res, diag = _simulate_single_entry(
                        code_id, sidx, opens, highs, lows, closes, vols, amts,
                        brk_levels, atr14_arr, vol_ma20_prev_arr, sp, spec,
                        horizon=horizon,
                        profit_take=float(rspec["profit_take"]),
                        stop_loss=float(rspec["stop_loss"]),
                        return_diag=True,
                    )
                    if diag["retest_seen"] and st not in _INSUFFICIENT_STATUSES and st != "gap_or_bad":
                        retest_seen_n += 1
                        if diag["hv_down_after_retest"]:
                            hv_down_all_retest_n += 1
                    if st == "filled" and res is not None:
                        filled.append(res)
                    else:
                        counts[st] = counts.get(st, 0) + 1

                filled_n = len(filled)
                unfilled_n = counts["unfilled"]
                cancel_sup_n = counts["cancelled_support_break"]
                cancel_chase_n = counts["cancelled_chase_gap"]
                cancel_below_sup_n = counts["cancelled_gap_below_support"]
                cancel_lost_rec_n = counts["cancelled_lost_reclaim_open"]
                cancel_struct_n = counts["cancelled_struct_stop_too_tight"] + counts["cancelled_invalid_struct_stop"]
                cancelled_n = cancel_sup_n + cancel_chase_n + cancel_below_sup_n + cancel_lost_rec_n + cancel_struct_n
                insuff_n = sum(counts[s] for s in _INSUFFICIENT_STATUSES)
                gap_bad_n = counts["gap_or_bad"]

                valid_obs_n = filled_n + unfilled_n + cancelled_n
                fill_rate_valid = (filled_n / valid_obs_n) if valid_obs_n > 0 else np.nan
                data_missing_rate = ((gap_bad_n + insuff_n) / cohort_n) if cohort_n > 0 else np.nan
                hv_down_all_rate = (hv_down_all_retest_n / retest_seen_n) if retest_seen_n > 0 else np.nan

                if filled_n > 0:
                    r_arr = np.array([f["gross_return"] for f in filled], dtype="float64")
                    o_arr = np.array([int(f["outcome"]) for f in filled], dtype="int32")
                    mfe_u = np.array([f["mfe_until_exit"] for f in filled], dtype="float64")
                    mae_u = np.array([f["mae_until_exit"] for f in filled], dtype="float64")
                    mae_f = np.array([f["mae_full_window"] for f in filled], dtype="float64")
                    amb_e = np.array([f["exit_day_path_ambiguous"] for f in filled], dtype="float64")
                    hvd_e = np.array([f["hv_down_after_retest"] for f in filled], dtype="float64")
                    fw_comp_rate = float(np.mean([f["full_window_status"] == "complete" for f in filled]))
                    wt_arr = np.array([f["wait_sessions"] for f in filled], dtype="float64")
                    dp_arr = np.array([f["pullback_depth"] for f in filled], dtype="float64")
                    vp_arr = np.array([f["pb_vol_vs_pre20"] for f in filled], dtype="float64")

                    filled_mean = float(r_arr.mean())
                    opp_mean = float(r_arr.sum() / valid_obs_n) if valid_obs_n > 0 else np.nan
                    u_rate = float((o_arr == OUTCOME_UPPER_HIT).mean())
                    l_rate = float((o_arr == OUTCOME_LOWER_HIT).mean())
                    a_rate = float((o_arr == OUTCOME_AMBIGUOUS).mean())
                    t_rate = float((o_arr == OUTCOME_TIMEOUT).mean())
                    mfe_u_med = float(np.nanmedian(mfe_u)) if np.isfinite(mfe_u).any() else np.nan
                    mae_u_med = float(np.nanmedian(mae_u)) if np.isfinite(mae_u).any() else np.nan
                    mae_u_p10 = float(np.nanpercentile(mae_u[np.isfinite(mae_u)], 10)) if np.isfinite(mae_u).any() else np.nan
                    mae_f_med = float(np.nanmedian(mae_f)) if np.isfinite(mae_f).any() else np.nan
                    ambig_rate = float(amb_e.mean())
                    hv_down_filled_rate = float(hvd_e.mean())
                    avg_wait = float(wt_arr.mean())
                    avg_depth = float(np.nanmean(dp_arr)) if np.isfinite(dp_arr).any() else np.nan
                    avg_vp20 = float(np.nanmean(vp_arr)) if np.isfinite(vp_arr).any() else np.nan
                else:
                    filled_mean = u_rate = l_rate = a_rate = t_rate = np.nan
                    mfe_u_med = mae_u_med = mae_u_p10 = mae_f_med = np.nan
                    ambig_rate = hv_down_filled_rate = fw_comp_rate = avg_wait = avg_depth = avg_vp20 = np.nan
                    opp_mean = 0.0 if valid_obs_n > 0 else np.nan

                if spec.kind == "limit_retest":
                    fill_assumption = (
                        "assumed_fill_proxy_above_limit"
                        if spec.fill_scenario == "optimistic"
                        else "assumed_fill_sensitivity_range"
                    )
                else:
                    fill_assumption = "next_session_open"

                rows.append({
                    "rule": rname,
                    "rule_label_zh": rspec["label_zh"],
                    "breakout_level_col": lvl_col,
                    "horizon": horizon,
                    "profit_take": float(rspec["profit_take"]),
                    "stop_loss": float(rspec["stop_loss"]),
                    "entry_mode": spec.name,
                    "entry_label_zh": spec.label_zh,
                    "fill_assumption": fill_assumption,
                    "split": split_name,
                    "cohort_signal_n": cohort_n,
                    "valid_observation_n": valid_obs_n,
                    "signal_n": valid_obs_n,
                    "excluded_boundary_n": excluded_boundary_n,
                    "filled_n": filled_n,
                    "unfilled_n": unfilled_n,
                    "cancelled_n": cancelled_n,
                    "cancel_support_n": cancel_sup_n,
                    "cancel_chase_n": cancel_chase_n,
                    "cancel_below_support_n": cancel_below_sup_n,
                    "cancel_lost_reclaim_n": cancel_lost_rec_n,
                    "cancel_struct_stop_n": cancel_struct_n,
                    "insufficient_data_n": insuff_n,
                    "gap_or_bad_n": gap_bad_n,
                    "data_missing_rate": data_missing_rate,
                    "fill_rate_valid": fill_rate_valid,
                    "fill_rate": fill_rate_valid,
                    "filled_gross_mean": filled_mean,
                    "opportunity_adjusted_event_mean": opp_mean,
                    "opportunity_adjusted_mean": opp_mean,
                    "upper_hit_rate": u_rate,
                    "lower_hit_rate": l_rate,
                    "ambiguous_rate": a_rate,
                    "timeout_rate": t_rate,
                    "mfe_until_exit_med": mfe_u_med,
                    "mae_until_exit_med": mae_u_med,
                    "mae_until_exit_p10": mae_u_p10,
                    "mae_full_window_med": mae_f_med,
                    "full_window_complete_rate": fw_comp_rate,
                    "exit_day_ambig_rate": ambig_rate,
                    "retest_seen_n": retest_seen_n,
                    "hv_down_after_retest_rate": hv_down_all_rate,
                    "hv_down_after_retest_rate_all_retests": hv_down_all_rate,
                    "hv_down_after_retest_rate_filled": hv_down_filled_rate,
                    "avg_wait_sessions": avg_wait,
                    "avg_pullback_depth": avg_depth,
                    "avg_pb_vol_vs_pre20": avg_vp20,
                })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "pullback_comparison.csv"
    df.to_csv(csv_path, index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "schema_version": PULLBACK_SCHEMA_VERSION,
        "dataset_version": bname,
        "policy_version": policy_ver,
        "code_commit": _current_git_commit(),
        "cooldown_sessions": int(cooldown_sessions),
        "max_wait_cohort": int(MAX_WAIT_COHORT),
        "common_cohort_enforced": True,
        "denominator_scope": "valid_observation_n_excludes_gap_and_insufficient",
        "d_mode_execution": "next_session_open",
        "atr_coverage_rule": f"min_{ATR_MIN_PERIODS}_of_{ATR_WINDOW}_valid_ohlc_tr_contiguous_xhkg",
        "vol20_coverage_rule": f"min_{VOL20_MIN_PERIODS}_of_{VOL20_WINDOW}_prev_positive_vols_contiguous_xhkg",
        "hv_down_denominator": "all_valid_retests_plus_filled_conditional",
        "train_end_date": str(train_end),
        "val_start_date": str(val_start),
        "val_end_date": str(val_end),
        "test_start_date": str(test_start),
        "rules_evaluated": [r["rule"] for r in PULLBACK_RULE_SPECS],
        "entry_modes": [m.name for m in entry_modes],
        "elapsed_seconds": elapsed,
    }
    (out_dir / "pullback_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def _fp(v: Any, signed: bool = False) -> str:
        if v is None or pd.isna(v):
            return "—"
        return f"{float(v) * 100:+.2f}%" if signed else f"{float(v) * 100:.1f}%"

    md = [
        "# 放量突破 vs 缩量回踩确认入场 对照研究报告（v2.4 · 因果限价与锚位审计版）",
        "",
        f"- 数据包：`{bname}` (`{policy_ver}` / `{summary['code_commit']}`) | 耗时：**{elapsed}s** | 去重冷却：`{cooldown_sessions}` 交易日",
        f"- **严格同队列（Common Cohort）**：所有入场模式 A/B/C/D/E 使用完全相同的 `(rule, split)` 原始信号集合（统一预留 `max_wait={MAX_WAIT_COHORT} + 1 + horizon`）。",
        f"- 结构参考覆盖规则：ATR 须满足连续 `XHKG` 14 日内至少 **{ATR_MIN_PERIODS}** 根完整合法**正成交量** OHLC（`low <= O/C <= high`）；前 20 日均量须满足连续 20 日内至少 **{VOL20_MIN_PERIODS}** 根有效**正成交量**（排除零成交日）。",
        f"- 时间切分（严格 Purge，不做自动 Test 选优）：训练截止 `{train_end}` | 验证 `{val_start} ~ {val_end}` | 测试 `{test_start}+`",
        "- **口径与风险提醒**：",
        "  1. `fill_rate_valid` 与 `opportunity_adjusted_event_mean` 的分母均为 **`valid_observation_n`**（排除退出前缺口/坏 K 线/缺失基准等未知样本，不把数据缺失当 0%）；同时单列 `data_missing_rate` 与 `full_window_complete_rate`。",
        "  2. `opportunity_adjusted_event_mean` 是**每信号机会事件均值**（有效观察中未成交/取消记 `0%`），**不是**受资金容量与仓位重叠约束的真实组合收益率。",
        "  3. B 组严格按**开盘跳空取消 → 盘中限价成交（钳制在 `[low, open]`）→ 仅未成交单收盘破位取消**执行，消除日内收盘前视与乐观穿底成交。非突破规则 `TOUCH_15D_P15_VR4_P4` 改用信号日中位价 `signal_mid` 作回踩锚位。",
        "  4. C/D/E 全部在确认或失效后的**次日开盘价**执行（C 额外要求：高开 ≤ `+3%`、低开不跌破支撑且不低于突破位；D 已改为次日开盘消除收盘前视）；`C_struct` 止损过紧（`<1%`）或无效时直接取消，不退回宽固定止损。",
        "  5. `hv_down_after_retest_rate` 在支撑破位退出前记录，以**全部有效回踩样本（`retest_seen_n`，含放量跌破支撑取消与最终未收复）**为分母，另列 `hv_down_after_retest_rate_filled` 作条件比例。",
        "  6. `MAE/MFE until_exit` 仅含退出日前完整 K 线极值 + 确认退出价；已干净退出后遇缺口/截断/坏 K **保留成交记录**，并以 `full_window_status` / `full_window_complete_rate` 标注完整性。全部结果均为**纯毛收益（不含佣金/印花税/滑点，存在退市幸存者偏差）**。",
        "",
    ]
    for rspec in PULLBACK_RULE_SPECS:
        rname = str(rspec["rule"])
        md.extend([
            f"## {rspec['label_zh']}（`{rname}` | 支撑基准 `{rspec['level_col']}` | {rspec['horizon']}日 +{int(round(rspec['profit_take']*100))}%/{int(round(rspec['stop_loss']*100))}%）",
            "",
            "| 切分 | 模式 | 同队列n | 有效n | 缺失率 | 成交 | 取消 | 有效成交率 | 成交毛均 | 事件均值(有效分母) | 退出前MAE中位 | 全窗完整率 | 放量回踩(全回踩) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        sub = df[df["rule"] == rname]
        for _, r in sub.iterrows():
            md.append(
                f"| `{r['split']}` | {r['entry_label_zh']} | {int(r['cohort_signal_n'])} | {int(r['valid_observation_n'])} "
                f"| {_fp(r['data_missing_rate'])} | {int(r['filled_n'])} | {int(r['cancelled_n'])} "
                f"| {_fp(r['fill_rate_valid'])} | {_fp(r['filled_gross_mean'], True)} "
                f"| **{_fp(r['opportunity_adjusted_event_mean'], True)}** "
                f"| {_fp(r['mae_until_exit_med'], True)} | {_fp(r['full_window_complete_rate'])} "
                f"| {_fp(r['hv_down_after_retest_rate'])} |"
            )
        md.append("")

    report_md = out_dir / "pullback_report.md"
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    pbar.finish(f"回踩确认研究完成！耗时 {round(time.perf_counter() - t0, 2)}s")
    return {
        "output_dir": str(out_dir),
        "summary": summary,
        "comparison_csv": str(csv_path),
        "report_md": str(report_md),
    }
