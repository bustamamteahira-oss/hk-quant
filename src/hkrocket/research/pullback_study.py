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

PULLBACK_SCHEMA_VERSION = "pullback_study_v2_reclaim"
MAX_WAIT_COHORT = 8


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


DEFAULT_ENTRY_MODES: tuple[EntryModeSpec, ...] = (
    EntryModeSpec("A_chase_t1_open", "A·次日开盘追入(基准)", "chase_open", max_wait=1),
    EntryModeSpec("B_retest_limit_cons", "B·回踩突破位限价(保守assumed)", "limit_retest", fill_scenario="conservative"),
    EntryModeSpec("B_retest_limit_base", "B·回踩突破位限价(基准assumed)", "limit_retest", fill_scenario="base"),
    EntryModeSpec("B_retest_limit_opt", "B·回踩突破位限价(乐观assumed)", "limit_retest", fill_scenario="optimistic"),
    EntryModeSpec("C_dryup_reclaim_fixed", "C·缩量回踩+收复确认(固定止损)", "dryup_reclaim", structural_stop=False),
    EntryModeSpec("C_dryup_reclaim_struct", "C·缩量回踩+收复确认(结构止损)", "dryup_reclaim", structural_stop=True),
    EntryModeSpec("D_dryup_no_confirm", "D·缩量回踩未确认(尾盘对照)", "dryup_no_confirm"),
    EntryModeSpec("E_failed_retest_ctrl", "E·跌破支撑失效(反例对照)", "failed_retest"),
)

PULLBACK_RULE_SPECS: tuple[dict[str, Any], ...] = (
    {"rule": "TOUCH_10D_P15_VR5_P3", "label_zh": "10天冲+15%", "horizon": 10, "profit_take": 0.15, "stop_loss": -0.15, "level_col": "high_max_40_prev"},
    {"rule": "TOUCH_15D_P15_VR4_P4", "label_zh": "15天冲+15%", "horizon": 15, "profit_take": 0.15, "stop_loss": -0.15, "level_col": "high_max_20_prev"},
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


def _compute_causal_structural_arrays(
    code_id: np.ndarray,
    sidx: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal ``atr_14`` (through day t) and ``vol_mean_20_prev`` (t-20..t-1)."""
    n = len(code_id)
    atr14 = np.full(n, np.nan, dtype="float64")
    vol_ma20_prev = np.full(n, np.nan, dtype="float64")
    tr = np.full(n, np.nan, dtype="float64")
    for i in range(n):
        if np.isfinite(highs[i]) and np.isfinite(lows[i]) and highs[i] >= lows[i]:
            if i > 0 and code_id[i - 1] == code_id[i] and sidx[i] == sidx[i - 1] + 1 and np.isfinite(closes[i - 1]) and closes[i - 1] > 0:
                pc = closes[i - 1]
                tr[i] = max(highs[i] - lows[i], abs(highs[i] - pc), abs(lows[i] - pc))
            else:
                tr[i] = highs[i] - lows[i]

    # Simple rolling means requiring contiguous same-security XHKG observations (no gap compression).
    s = pd.DataFrame({"c": code_id, "s": sidx, "tr": tr, "v": vols})
    for _, grp in s.groupby("c", sort=False):
        idx = grp.index.to_numpy()
        g_s = grp["s"].to_numpy(dtype="int64")
        g_tr = grp["tr"].to_numpy(dtype="float64")
        g_v = grp["v"].to_numpy(dtype="float64")
        # Require contiguous window span == window-1 so suspended gaps never compress ATR/volume baseline.
        tr_ser = pd.Series(g_tr)
        v_ser = pd.Series(g_v)
        s_ser = pd.Series(g_s)
        atr_vals = tr_ser.rolling(14, min_periods=10).mean().to_numpy(dtype="float64")
        atr_ok = (s_ser - s_ser.shift(13)).to_numpy(dtype="float64") == 13.0
        atr14[idx] = np.where(atr_ok, atr_vals, np.nan)

        v_prev = v_ser.shift(1).rolling(20, min_periods=15).mean().to_numpy(dtype="float64")
        v_ok = (s_ser - s_ser.shift(20)).to_numpy(dtype="float64") == 20.0
        vol_ma20_prev[idx] = np.where(v_ok, v_prev, np.nan)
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
) -> tuple[str, dict[str, float] | None]:
    """Simulate one causal entry + forward triple barrier with STRICT exit-truncated MAE/MFE.

    Return statuses (mutually exclusive, summing to exact common cohort):
    - ``"filled"``: entry executed and forward window resolved cleanly (barrier hit or timeout).
    - ``"cancelled_support_break"``: support zone broke before fill/confirm -> setup invalidated.
    - ``"cancelled_chase_gap"``: post-confirm open gapped above ``max_confirm_gap`` -> skipped.
    - ``"unfilled"``: wait window expired cleanly with no qualifying setup.
    - ``"gap_or_bad"``: suspended gap, zero-volume bar, or invalid OHLC encountered before exit.
    """
    n_tot = len(code_id)
    sig_c = int(code_id[sig_pos])
    sig_s = int(sidx[sig_pos])
    sig_close = float(closes[sig_pos])
    sig_vol = float(vols[sig_pos])
    if not (np.isfinite(sig_close) and sig_close > 0.0 and np.isfinite(sig_vol) and sig_vol > 0.0):
        return "gap_or_bad", None

    brk_lvl = float(brk_levels[sig_pos]) if np.isfinite(brk_levels[sig_pos]) and brk_levels[sig_pos] > 0 else sig_close
    atr = float(atr14_arr[sig_pos]) if np.isfinite(atr14_arr[sig_pos]) and atr14_arr[sig_pos] > 0 else sig_close * 0.04
    pre_vol20 = float(vol_ma20_prev_arr[sig_pos]) if np.isfinite(vol_ma20_prev_arr[sig_pos]) and vol_ma20_prev_arr[sig_pos] > 0 else np.nan
    tol = spec.support_atr_mult * atr
    support_floor = brk_lvl - tol
    support_zone_top = brk_lvl + tol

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
            return "gap_or_bad", None
        if not _bar_valid_tradable(opens[p], highs[p], lows[p], closes[p], vols[p]):
            return "gap_or_bad", None
        fill_pos = p
        fill_px = float(opens[p])
        wait_s = 1
        entry_gap_after_confirm = float(opens[p] / sig_close - 1.0)
    elif spec.kind == "limit_retest":
        # Passive assumed-fill scenarios around breakout level (NOT guaranteed real fills!).
        limit_px = brk_lvl * 1.005
        trig_mult = 0.995 if spec.fill_scenario == "conservative" else (1.005 if spec.fill_scenario == "optimistic" else 1.000)
        trig_px = limit_px * trig_mult
        for w in range(1, max_w + 1):
            p = sig_pos + w
            if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + w:
                return "gap_or_bad", None
            if not _bar_valid_tradable(opens[p], highs[p], lows[p], closes[p], vols[p]):
                return "gap_or_bad", None
            if closes[p] < support_floor:
                return "cancelled_support_break", None
            if lows[p] <= trig_px:
                # Gap down below limit executes at open; otherwise assumed fill at limit_px.
                fill_px = float(min(opens[p], limit_px))
                if fill_px < support_floor:
                    return "cancelled_support_break", None
                fill_pos = p
                wait_s = w
                pb_low = float(lows[p])
                pb_depth = float((sig_close - lows[p]) / sig_close)
                pb_vol_vs_sig = float(vols[p] / sig_vol)
                pb_vol_vs_pre20 = float(vols[p] / pre_vol20) if np.isfinite(pre_vol20) else np.nan
                break
        if fill_pos < 0:
            return "unfilled", None
    elif spec.kind in ("dryup_reclaim", "dryup_no_confirm"):
        retest_pos = -1
        retest_vol = np.nan
        for w in range(1, max_w + 1):
            p = sig_pos + w
            if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + w:
                return "gap_or_bad", None
            if not _bar_valid_tradable(opens[p], highs[p], lows[p], closes[p], vols[p]):
                return "gap_or_bad", None
            # Hard invalidation: decisive close below breakout support cancels setup immediately!
            if closes[p] < support_floor:
                return "cancelled_support_break", None

            depth_p = float((sig_close - lows[p]) / sig_close)
            in_zone = (lows[p] <= support_zone_top) and (depth_p >= spec.min_pullback_depth)
            dry_vs_sig = vols[p] <= spec.vol_vs_sig_max * sig_vol
            dry_vs_pre20 = (not np.isfinite(pre_vol20)) or (vols[p] <= spec.vol_vs_pre20_max * pre_vol20)
            liq_ok = (not np.isfinite(amts[p])) or (amts[p] >= spec.min_retest_amount)

            if retest_pos < 0:
                if in_zone and dry_vs_sig and dry_vs_pre20 and liq_ok:
                    retest_pos = p
                    retest_vol = float(vols[p])
                    pb_low = float(lows[p])
                    pb_depth = depth_p
                    pb_vol_vs_sig = float(vols[p] / sig_vol)
                    pb_vol_vs_pre20 = float(vols[p] / pre_vol20) if np.isfinite(pre_vol20) else np.nan
                    if spec.kind == "dryup_no_confirm":
                        fill_pos = p
                        fill_px = float(closes[p])
                        wait_s = w
                        break
            else:
                if lows[p] < pb_low:
                    pb_low = float(lows[p])
                    pb_depth = max(pb_depth, depth_p)
                # Stop-falling / reclaim confirmation on a subsequent bar (strictly after retest day).
                broke_prev_high = closes[p] > highs[p - 1]
                reclaimed_lvl = closes[p] >= brk_lvl
                mild_vol = (vols[p] >= retest_vol) and (vols[p] <= 2.0 * sig_vol)
                if broke_prev_high and reclaimed_lvl and mild_vol:
                    nxt = p + 1
                    if nxt >= n_tot or int(code_id[nxt]) != sig_c or int(sidx[nxt]) != int(sidx[p]) + 1:
                        return "gap_or_bad", None
                    if not _bar_valid_tradable(opens[nxt], highs[nxt], lows[nxt], closes[nxt], vols[nxt]):
                        return "gap_or_bad", None
                    gap_ret = float(opens[nxt] / closes[p] - 1.0)
                    if gap_ret > spec.max_confirm_gap:
                        return "cancelled_chase_gap", None
                    fill_pos = nxt
                    fill_px = float(opens[nxt])
                    wait_s = w + 1
                    entry_gap_after_confirm = gap_ret
                    break
        if fill_pos < 0:
            return "unfilled", None
    elif spec.kind == "failed_retest":
        # Counterexample control: enter next open ONLY when support breaks decisively (to measure knife-catching cost).
        for w in range(1, max_w + 1):
            p = sig_pos + w
            if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + w:
                return "gap_or_bad", None
            if not _bar_valid_tradable(opens[p], highs[p], lows[p], closes[p], vols[p]):
                return "gap_or_bad", None
            if closes[p] < support_floor:
                nxt = p + 1
                if nxt >= n_tot or int(code_id[nxt]) != sig_c or int(sidx[nxt]) != int(sidx[p]) + 1:
                    return "gap_or_bad", None
                if not _bar_valid_tradable(opens[nxt], highs[nxt], lows[nxt], closes[nxt], vols[nxt]):
                    return "gap_or_bad", None
                fill_pos = nxt
                fill_px = float(opens[nxt])
                wait_s = w + 1
                pb_low = float(lows[p])
                pb_depth = float((sig_close - lows[p]) / sig_close)
                break
        if fill_pos < 0:
            return "unfilled", None
    else:
        raise ValueError(f"Unknown entry mode kind: {spec.kind}")

    if not (np.isfinite(fill_px) and fill_px > 0.0):
        return "gap_or_bad", None

    # Effective stop-loss: structural mode anchors stop below pullback low - 0.5*ATR (never looser than fixed SL).
    eff_sl = float(stop_loss)
    if spec.structural_stop and np.isfinite(pb_low) and pb_low > 0:
        struct_px = pb_low - 0.5 * atr
        struct_sl = struct_px / fill_px - 1.0
        if struct_sl < -0.01:
            eff_sl = max(float(stop_loss), float(struct_sl))

    upper = fill_px * (1.0 + profit_take)
    lower = fill_px * (1.0 + eff_sl)

    # Forward barrier window (strictly contiguous, positive-volume XHKG sessions).
    # - chase_open / dryup_reclaim / failed_retest enter at OPEN of fill_pos -> [fill_pos, fill_pos+horizon-1]
    # - dryup_no_confirm enters at CLOSE of fill_pos -> [fill_pos+1, fill_pos+horizon]
    # - limit_retest enters intraday on fill_pos -> conservative stop check on fill_pos (NO upside!), then [fill_pos+1, fill_pos+horizon]
    enters_at_open = spec.kind in ("chase_open", "dryup_reclaim", "failed_retest")
    start_offset = 0 if enters_at_open else 1
    end_offset = start_offset + horizon - 1
    last_needed_pos = fill_pos + end_offset
    if (
        last_needed_pos >= n_tot
        or int(code_id[last_needed_pos]) != sig_c
        or int(sidx[last_needed_pos]) != int(sidx[fill_pos]) + end_offset
    ):
        return "gap_or_bad", None

    mfe_until = -np.inf
    mae_until = np.inf
    mfe_full = -np.inf
    mae_full = np.inf
    u_any_until = False
    exit_ambig = False
    outcome = 0
    gret = np.nan

    # Conservative intraday stop-out check on assumed limit fill bar (never credit same-bar upside!).
    if spec.kind == "limit_retest":
        lo_r0 = float(lows[fill_pos] / fill_px - 1.0)
        mae_until = min(mae_until, lo_r0)
        mae_full = min(mae_full, lo_r0)
        if lows[fill_pos] <= lower:
            outcome = OUTCOME_LOWER_HIT
            gret = eff_sl
            exit_ambig = bool(highs[fill_pos] > fill_px)

    for k in range(start_offset, end_offset + 1):
        pk = fill_pos + k
        if not _bar_valid_tradable(opens[pk], highs[pk], lows[pk], closes[pk], vols[pk]):
            if outcome == 0:
                return "gap_or_bad", None
            continue
        hi_r = float(highs[pk] / fill_px - 1.0)
        lo_r = float(lows[pk] / fill_px - 1.0)
        op_r = float(opens[pk] / fill_px - 1.0)
        if hi_r > mfe_full:
            mfe_full = hi_r
        if lo_r < mae_full:
            mae_full = lo_r

        if outcome != 0:
            # Trade already exited! Do NOT pollute mfe_until / mae_until / u_any_until!
            continue

        hit_up = highs[pk] >= upper
        hit_dn = lows[pk] <= lower
        check_gap = (k > 0)
        # Open-gap exits execute instantaneously at open: exclude post-open H/L from until_exit!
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
        else:
            mfe_until = max(mfe_until, hi_r)
            mae_until = min(mae_until, lo_r)
            if hit_up and hit_dn:
                exit_ambig = True
                outcome = OUTCOME_AMBIGUOUS
                gret = eff_sl
            elif hit_up:
                u_any_until = True
                exit_ambig = bool(lo_r < 0.0)
                outcome = OUTCOME_UPPER_HIT
                gret = float(profit_take)
            elif hit_dn:
                exit_ambig = bool(hi_r > 0.0)
                outcome = OUTCOME_LOWER_HIT
                gret = eff_sl

    if outcome == 0:
        outcome = OUTCOME_TIMEOUT
        gret = float(closes[last_needed_pos] / fill_px - 1.0)

    return "filled", {
        "gross_return": gret,
        "outcome": float(outcome),
        "mfe_until_exit": float(mfe_until) if np.isfinite(mfe_until) else np.nan,
        "mae_until_exit": float(mae_until) if np.isfinite(mae_until) else np.nan,
        "mfe_full_window": float(mfe_full) if np.isfinite(mfe_full) else np.nan,
        "mae_full_window": float(mae_full) if np.isfinite(mae_full) else np.nan,
        "upper_hit_any_until_exit": 1.0 if u_any_until else 0.0,
        "exit_day_path_ambiguous": 1.0 if exit_ambig else 0.0,
        "wait_sessions": float(wait_s),
        "pullback_depth": float(pb_depth) if np.isfinite(pb_depth) else np.nan,
        "pb_vol_vs_sig": float(pb_vol_vs_sig) if np.isfinite(pb_vol_vs_sig) else np.nan,
        "pb_vol_vs_pre20": float(pb_vol_vs_pre20) if np.isfinite(pb_vol_vs_pre20) else np.nan,
        "entry_gap_after_confirm": float(entry_gap_after_confirm) if np.isfinite(entry_gap_after_confirm) else np.nan,
    }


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

    atr14_arr, vol_ma20_prev_arr = _compute_causal_structural_arrays(code_id, sidx, highs, lows, closes, vols)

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
        brk_levels = (
            pd.to_numeric(panel[lvl_col], errors="coerce").to_numpy(dtype="float64")
            if lvl_col in panel.columns
            else closes.copy()
        )
        dedup_m = deduplicate_causal_mask(code_id, sidx, rule_masks[rname], cooldown_sessions=cooldown_sessions)
        sig_idx_all = np.flatnonzero(dedup_m)

        # Common cohort boundary: EVERY mode sees the EXACT same original signals for each (rule, split).
        needed_span = max_wait_all + 1 + horizon
        for split_name, split_mask, cutoff in split_defs:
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
                filled: list[dict[str, float]] = []
                unfilled_n = 0
                cancel_sup_n = 0
                cancel_chase_n = 0
                gap_bad_n = 0
                for sp in cohort_idx:
                    st, res = _simulate_single_entry(
                        code_id, sidx, opens, highs, lows, closes, vols, amts,
                        brk_levels, atr14_arr, vol_ma20_prev_arr, sp, spec,
                        horizon=horizon,
                        profit_take=float(rspec["profit_take"]),
                        stop_loss=float(rspec["stop_loss"]),
                    )
                    if st == "filled" and res is not None:
                        filled.append(res)
                    elif st == "cancelled_support_break":
                        cancel_sup_n += 1
                    elif st == "cancelled_chase_gap":
                        cancel_chase_n += 1
                    elif st == "unfilled":
                        unfilled_n += 1
                    else:
                        gap_bad_n += 1

                filled_n = len(filled)
                denom_n = filled_n + unfilled_n + cancel_sup_n + cancel_chase_n
                fill_rate = (filled_n / cohort_n) if cohort_n > 0 else np.nan
                if filled_n > 0:
                    r_arr = np.array([f["gross_return"] for f in filled], dtype="float64")
                    o_arr = np.array([int(f["outcome"]) for f in filled], dtype="int32")
                    mfe_u = np.array([f["mfe_until_exit"] for f in filled], dtype="float64")
                    mae_u = np.array([f["mae_until_exit"] for f in filled], dtype="float64")
                    mae_f = np.array([f["mae_full_window"] for f in filled], dtype="float64")
                    amb_e = np.array([f["exit_day_path_ambiguous"] for f in filled], dtype="float64")
                    wt_arr = np.array([f["wait_sessions"] for f in filled], dtype="float64")
                    dp_arr = np.array([f["pullback_depth"] for f in filled], dtype="float64")
                    vp_arr = np.array([f["pb_vol_vs_pre20"] for f in filled], dtype="float64")

                    filled_mean = float(r_arr.mean())
                    opp_mean = float(r_arr.sum() / cohort_n) if cohort_n > 0 else np.nan
                    u_rate = float((o_arr == OUTCOME_UPPER_HIT).mean())
                    l_rate = float((o_arr == OUTCOME_LOWER_HIT).mean())
                    a_rate = float((o_arr == OUTCOME_AMBIGUOUS).mean())
                    t_rate = float((o_arr == OUTCOME_TIMEOUT).mean())
                    mfe_u_med = float(np.nanmedian(mfe_u)) if np.isfinite(mfe_u).any() else np.nan
                    mae_u_med = float(np.nanmedian(mae_u)) if np.isfinite(mae_u).any() else np.nan
                    mae_u_p10 = float(np.nanpercentile(mae_u[np.isfinite(mae_u)], 10)) if np.isfinite(mae_u).any() else np.nan
                    mae_f_med = float(np.nanmedian(mae_f)) if np.isfinite(mae_f).any() else np.nan
                    ambig_rate = float(amb_e.mean())
                    avg_wait = float(wt_arr.mean())
                    avg_depth = float(np.nanmean(dp_arr)) if np.isfinite(dp_arr).any() else np.nan
                    avg_vp20 = float(np.nanmean(vp_arr)) if np.isfinite(vp_arr).any() else np.nan
                else:
                    filled_mean = u_rate = l_rate = a_rate = t_rate = np.nan
                    mfe_u_med = mae_u_med = mae_u_p10 = mae_f_med = np.nan
                    ambig_rate = avg_wait = avg_depth = avg_vp20 = np.nan
                    opp_mean = 0.0 if cohort_n > 0 else np.nan

                rows.append({
                    "rule": rname,
                    "rule_label_zh": rspec["label_zh"],
                    "breakout_level_col": lvl_col,
                    "horizon": horizon,
                    "profit_take": float(rspec["profit_take"]),
                    "stop_loss": float(rspec["stop_loss"]),
                    "entry_mode": spec.name,
                    "entry_label_zh": spec.label_zh,
                    "fill_assumption": "assumed_fill_from_daily_ohlc" if spec.kind == "limit_retest" else "next_open_or_eod_close",
                    "split": split_name,
                    "cohort_signal_n": cohort_n,
                    "signal_n": denom_n,
                    "excluded_boundary_n": excluded_boundary_n,
                    "filled_n": filled_n,
                    "unfilled_n": unfilled_n,
                    "cancel_support_n": cancel_sup_n,
                    "cancel_chase_n": cancel_chase_n,
                    "gap_or_bad_n": gap_bad_n,
                    "fill_rate": fill_rate,
                    "filled_gross_mean": filled_mean,
                    "opportunity_adjusted_mean": opp_mean,
                    "upper_hit_rate": u_rate,
                    "lower_hit_rate": l_rate,
                    "ambiguous_rate": a_rate,
                    "timeout_rate": t_rate,
                    "mfe_until_exit_med": mfe_u_med,
                    "mae_until_exit_med": mae_u_med,
                    "mae_until_exit_p10": mae_u_p10,
                    "mae_full_window_med": mae_f_med,
                    "exit_day_ambig_rate": ambig_rate,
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
        "# 放量突破 vs 缩量回踩确认入场 对照研究报告（v2 · 同队列 + 退出截断 MAE/MFE）",
        "",
        f"- 数据包：`{bname}` (`{policy_ver}` / `{summary['code_commit']}`) | 耗时：**{elapsed}s** | 去重冷却：`{cooldown_sessions}` 交易日",
        f"- **严格同队列（Common Cohort）**：所有入场模式 A/B/C/D/E 使用**完全相同**的 `(rule, split)` 原始信号集合（统一预留 `max_wait={MAX_WAIT_COHORT} + 1 + horizon`）。",
        f"- 时间切分（严格 Purge，不做自动 Test 选优）：训练截止 `{train_end}` | 验证 `{val_start} ~ {val_end}` | 测试 `{test_start}+`",
        "- **口径与风险提醒**：",
        "  1. `opportunity_adjusted_mean` 是**每信号机会事件均值**（未成交/取消记为 `0%`），**不是**受资金容量与仓位重叠约束的真实组合收益率。",
        "  2. B 组限价回踩基于日线 OHLC 的 **`assumed_fill`（假设成交，分保守/基准/乐观三档）**，无逐笔盘口验证，切勿等同真实成交率。",
        "  3. `MAE/MFE` 已严格拆分为 **`until_exit`（退出即停，开盘跳空退出不计入当日盘后高低）** 与 **`full_window`（全窗口参考）**，并单独报告 `exit_day_ambig_rate`。",
        "  4. 全部结果均为**纯毛收益（不含佣金/印花税/滑点，存在退市幸存者偏差）**；看完 Test 后若人为挑最好模式仍存在测试集选择偏差，锁定规则后须进入 `live_recorded` 前向验证。",
        "",
    ]
    for rspec in PULLBACK_RULE_SPECS:
        rname = str(rspec["rule"])
        md.extend([
            f"## {rspec['label_zh']}（`{rname}` | 支撑基准 `{rspec['level_col']}` | {rspec['horizon']}日 +{int(round(rspec['profit_take']*100))}%/{int(round(rspec['stop_loss']*100))}%）",
            "",
            "| 切分 | 模式 | 同队列n | 成交 | 支撑取消 | 高开取消 | 成交率 | 成交毛均 | 事件均值(未成=0) | 持仓MAE中位 | 持仓MAE P10 | 退出日模糊率 | 平均等待 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        sub = df[df["rule"] == rname]
        for _, r in sub.iterrows():
            wt = f"{float(r['avg_wait_sessions']):.1f}d" if pd.notna(r["avg_wait_sessions"]) else "—"
            md.append(
                f"| `{r['split']}` | {r['entry_label_zh']} | {int(r['cohort_signal_n'])} | {int(r['filled_n'])} "
                f"| {int(r['cancel_support_n'])} | {int(r['cancel_chase_n'])} | {_fp(r['fill_rate'])} "
                f"| {_fp(r['filled_gross_mean'], True)} | **{_fp(r['opportunity_adjusted_mean'], True)}** "
                f"| {_fp(r['mae_until_exit_med'], True)} | {_fp(r['mae_until_exit_p10'], True)} "
                f"| {_fp(r['exit_day_ambig_rate'])} | {wt} |"
            )
        md.append("")

    report_md = out_dir / "pullback_report.md"
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {
        "output_dir": str(out_dir),
        "summary": summary,
        "comparison_csv": str(csv_path),
        "report_md": str(report_md),
    }
