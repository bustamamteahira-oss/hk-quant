from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from typing import Any

from .surge_study import (
    STATUS_COMPLETE,
    STATUS_GAP_WINDOW,
    STATUS_INCOMPLETE,
)

FULL_WINDOW_COMPLETE = "complete"
CH_BAD_FUTURE = "bad_future_bar"


def bar_is_valid_ohlcv(o: float, h: float, low: float, c: float, vol: float) -> bool:
    """Return True iff OHLCV are finite, strictly positive, and internally consistent."""
    if not (
        math.isfinite(o)
        and math.isfinite(h)
        and math.isfinite(low)
        and math.isfinite(c)
        and math.isfinite(vol)
    ):
        return False
    if o <= 0.0 or h <= 0.0 or low <= 0.0 or c <= 0.0 or vol <= 0.0:
        return False
    return h >= low and h >= max(o, c) and low <= min(o, c)


def compute_active_chandelier_stop(
    entry_open: float,
    peak_high: float,
    day_k: int,
    *,
    initial_sl: float = -0.15,
    ratchet_arm: float = 0.20,
    ratchet_lock: float = 0.05,
    trail_arm: float = 0.30,
    trail_pct: float = 0.12,
) -> tuple[float, int]:
    """Return ``(active_stop_price, mode)`` strictly using ``peak_high`` through ``day_k - 1``.

    ``mode``: ``0`` = initial stop, ``1`` = ratchet profit lock, ``2`` = Chandelier trailing stop.
    """
    stop_px = entry_open * (1.0 + float(initial_sl))
    if day_k <= 1:
        return float(stop_px), 0
    floor_px = entry_open * (1.0 + float(ratchet_lock))
    arm_ratchet_px = entry_open * (1.0 + float(ratchet_arm))
    arm_trail_px = entry_open * (1.0 + float(trail_arm))

    active_stop = stop_px
    mode = 0
    if peak_high >= arm_ratchet_px and floor_px > active_stop:
        active_stop = floor_px
        mode = 1
    if peak_high >= arm_trail_px:
        cand_trail = peak_high * (1.0 - float(trail_pct))
        if cand_trail > active_stop:
            active_stop = cand_trail
            mode = 2
    return float(active_stop), mode


def simulate_ratchet_chandelier_path(
    *,
    entry_open: float,
    entry_sidx: int,
    horizon: int,
    w_sidx: Sequence[int],
    w_dates: Sequence[date],
    w_o: Sequence[float],
    w_h: Sequence[float],
    w_l: Sequence[float],
    w_c: Sequence[float],
    w_v: Sequence[float],
    start_idx: int = 0,
    end_idx: int | None = None,
    max_data_sidx: int | None = None,
    initial_sl: float = -0.15,
    ratchet_arm: float = 0.20,
    ratchet_lock: float = 0.05,
    trail_arm: float = 0.30,
    trail_pct: float = 0.12,
    forward_open_mode: bool = False,
) -> dict[str, Any]:
    """Single-source-of-truth daily-OHLC-honest Ratchet + Uncapped Chandelier state machine.

    Guarantees identical execution semantics for BOTH research backtesting
    (``ml_alpha.compute_ratchet_chandelier_exits``) and forward paper tracking
    (``daily_monitor._evaluate_ledger_row_chandelier``).

    Passing ``start_idx`` / ``end_idx`` with pre-converted Python lists avoids per-row NumPy
    slice copies in large research runs while executing the exact same scalar loop.
    """
    eo = float(entry_open)
    e_si = int(entry_sidx)
    h_int = int(horizon)
    target_end_sidx = e_si + h_int - 1
    eff_max_sidx = int(max_data_sidx) if max_data_sidx is not None else target_end_sidx
    lo_i = int(start_idx)
    hi_i = int(end_idx) if end_idx is not None else len(w_sidx)

    stop_px = eo * (1.0 + float(initial_sl))
    floor_px = eo * (1.0 + float(ratchet_lock))
    arm_ratchet_px = eo * (1.0 + float(ratchet_arm))
    arm_trail_px = eo * (1.0 + float(trail_arm))
    trail_keep = 1.0 - float(trail_pct)
    upper_20_px = eo * 1.20
    upper_30_px = eo * 1.30
    down_15_px = eo * 0.85

    peak_high = eo
    pre_exit_max_h = -math.inf
    pre_exit_min_l = math.inf
    full_max_h = -math.inf
    full_min_l = math.inf

    u_any_until = False
    u_any_full = False
    hit_20_full = False
    hit_30_full = False
    crash_15_full = False
    full_contiguous = True
    pre_res_gap = False
    pre_res_bad = False
    fw_gap_after_exit = False
    fw_bad_after_exit = False
    fw_obs_ok = 0

    resolved = False
    exit_reason = "incomplete"
    exit_date: date | None = None
    exit_price = math.nan
    gross_return = math.nan
    holding_sessions = math.nan
    prev_sidx = e_si
    isfinite = math.isfinite

    for i in range(lo_i, hi_i):
        cur_sidx = w_sidx[i]
        if cur_sidx - prev_sidx > 1:
            full_contiguous = False
            if not resolved:
                pre_res_gap = True
                break
            fw_gap_after_exit = True
            prev_sidx = cur_sidx
            continue
        prev_sidx = cur_sidx

        o_i = w_o[i]
        h_i = w_h[i]
        l_i = w_l[i]
        c_i = w_c[i]
        v_i = w_v[i]
        if not (
            isfinite(o_i)
            and isfinite(h_i)
            and isfinite(l_i)
            and isfinite(c_i)
            and isfinite(v_i)
            and o_i > 0.0
            and h_i > 0.0
            and l_i > 0.0
            and c_i > 0.0
            and v_i > 0.0
            and h_i >= l_i
            and h_i >= (o_i if o_i > c_i else c_i)
            and l_i <= (o_i if o_i < c_i else c_i)
        ):
            full_contiguous = False
            if not resolved:
                pre_res_bad = True
                break
            fw_bad_after_exit = True
            continue

        if full_contiguous:
            if h_i > full_max_h:
                full_max_h = h_i
            if l_i < full_min_l:
                full_min_l = l_i
            if l_i <= down_15_px and (not hit_20_full):
                crash_15_full = True
            if h_i >= upper_20_px:
                u_any_full = True
                hit_20_full = True
            if h_i >= upper_30_px:
                hit_30_full = True
            fw_obs_ok += 1

        if resolved:
            continue

        k = cur_sidx - e_si + 1
        if k <= 1:
            active_stop = stop_px
            mode = 0
        else:
            active_stop = stop_px
            mode = 0
            if peak_high >= arm_ratchet_px and floor_px > active_stop:
                active_stop = floor_px
                mode = 1
            if peak_high >= arm_trail_px:
                cand_trail = peak_high * trail_keep
                if cand_trail > active_stop:
                    active_stop = cand_trail
                    mode = 2

        if k > 1 and o_i <= active_stop:
            exit_price = o_i
            if exit_price > pre_exit_max_h:
                pre_exit_max_h = exit_price
            if exit_price < pre_exit_min_l:
                pre_exit_min_l = exit_price
            gross_return = exit_price / eo - 1.0
            exit_reason = "chandelier_gap" if mode == 2 else ("ratchet_gap" if mode == 1 else "stop_gap")
            exit_date = w_dates[i]
            holding_sessions = float(k)
            resolved = True
        elif l_i <= active_stop:
            exit_price = active_stop
            if exit_price > pre_exit_max_h:
                pre_exit_max_h = exit_price
            if exit_price < pre_exit_min_l:
                pre_exit_min_l = exit_price
            gross_return = exit_price / eo - 1.0
            exit_reason = "chandelier_stop" if mode == 2 else ("ratchet_stop" if mode == 1 else "initial_stop")
            exit_date = w_dates[i]
            holding_sessions = float(k)
            resolved = True
        else:
            if h_i > pre_exit_max_h:
                pre_exit_max_h = h_i
            if l_i < pre_exit_min_l:
                pre_exit_min_l = l_i
            if h_i > peak_high:
                peak_high = h_i
            if h_i >= upper_20_px:
                u_any_until = True

    n_rows = hi_i - lo_i
    if not resolved and not pre_res_gap and not pre_res_bad and fw_obs_ok >= h_int and n_rows > 0:
        last_pos = lo_i + h_int - 1 if n_rows >= h_int else hi_i - 1
        exit_price = w_c[last_pos]
        gross_return = exit_price / eo - 1.0
        exit_reason = "timeout"
        exit_date = w_dates[last_pos]
        holding_sessions = float(h_int)
        resolved = True

    if resolved:
        label_status = STATUS_COMPLETE
        if fw_gap_after_exit:
            full_window_status = "gap_after_exit"
        elif fw_bad_after_exit:
            full_window_status = "bad_bar_after_exit"
        elif eff_max_sidx < target_end_sidx or fw_obs_ok < h_int:
            full_window_status = "partial_after_exit"
        else:
            full_window_status = FULL_WINDOW_COMPLETE
        mfe_until = (pre_exit_max_h / eo - 1.0) if isfinite(pre_exit_max_h) else math.nan
        mae_until = (pre_exit_min_l / eo - 1.0) if isfinite(pre_exit_min_l) else math.nan
    elif pre_res_gap:
        label_status = STATUS_GAP_WINDOW
        full_window_status = "gap_before_exit"
        exit_reason = STATUS_GAP_WINDOW
        mfe_until = math.nan
        mae_until = math.nan
    elif pre_res_bad:
        label_status = CH_BAD_FUTURE
        full_window_status = "bad_bar_before_exit"
        exit_reason = CH_BAD_FUTURE
        mfe_until = math.nan
        mae_until = math.nan
    elif forward_open_mode and eff_max_sidx < target_end_sidx:
        label_status = "open"
        full_window_status = "open_partial"
        exit_reason = "open"
        mfe_until = (pre_exit_max_h / eo - 1.0) if isfinite(pre_exit_max_h) else math.nan
        mae_until = (pre_exit_min_l / eo - 1.0) if isfinite(pre_exit_min_l) else math.nan
    else:
        label_status = STATUS_INCOMPLETE
        full_window_status = STATUS_INCOMPLETE
        exit_reason = "incomplete"
        mfe_until = math.nan
        mae_until = math.nan

    mfe_full = (full_max_h / eo - 1.0) if isfinite(full_max_h) else math.nan
    mae_full = (full_min_l / eo - 1.0) if isfinite(full_min_l) else math.nan
    full_complete = full_window_status == FULL_WINDOW_COMPLETE

    return {
        "resolved": resolved,
        "exit_reason": exit_reason,
        "label_status": label_status,
        "full_window_status": full_window_status,
        "full_window_complete": full_complete,
        "exit_date": exit_date,
        "exit_price": exit_price,
        "gross_return": gross_return,
        "holding_sessions": holding_sessions,
        "mfe_until_exit": mfe_until,
        "mae_until_exit": mae_until,
        "mfe_full_horizon": mfe_full,
        "mae_full_horizon": mae_full,
        "upper_hit_any_until": u_any_until,
        "upper_hit_any_full": u_any_full,
        "hit_20_full": hit_20_full if full_complete else False,
        "hit_30_full": hit_30_full if full_complete else False,
        "crash_15_full": crash_15_full if full_complete else False,
        "fw_obs_ok": fw_obs_ok,
        "pre_res_gap": pre_res_gap,
        "pre_res_bad": pre_res_bad,
    }
