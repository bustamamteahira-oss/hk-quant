"""Multi-Head ML Alpha & Daily-OHLC-Honest Ratchet/Chandelier Exit Engine.

Primary objective: **maximize gross upside surge capture & gross profit** (trading costs
are intentionally excluded per research mandate).

Zero-lookahead & honesty guarantees:
1. Feature allowlist (`ALLOWED_ML_FEATURES`) strictly permits causal `<= signal_date` features
   and explicitly rejects post-hoc columns (`near_ca_5s_posthoc`, `ca_fwd_20s_posthoc`, etc.).
2. `compute_ratchet_chandelier_exits()` evaluates day `k` strictly against `peak_high` from
   **prior** completed bars `[entry, k-1]` (zero intraday ordering ambiguity!).
3. Expanding Purged Walk-Forward CV enforces `window_end_date < val_start` / `< test_start`
   with fold-local median imputation, winsorization, and z-score scaling.
4. Sample weights combine a López de Prado overlap-uniqueness proxy with cross-sectional
   daily cluster damping so clustered surge waves do not dominate training.
5. 3-tier backend auto-detection: `lightgbm` -> `sklearn` (`HistGradientBoosting`) ->
   zero-dependency pure-NumPy L2 Ridge + IRLS Logistic Regression (`numpy_linear`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .monte_carlo import _current_git_commit
from .surge_study import (
    STATUS_COMPLETE,
    build_unified_surge_features,
    compute_causal_market_regime,
    compute_vectorized_triple_barrier_and_speed,
    validate_bundle_dir,
)

LOG = logging.getLogger(__name__)

ML_SCHEMA_VERSION = "ml_alpha_v2_ensemble_mtm_audited"

INDIVIDUAL_ML_BACKENDS: tuple[str, ...] = ("lightgbm", "sklearn", "numpy_linear")
MARKET_REGIME_FEATURES: frozenset[str] = frozenset({
    "mkt_breadth_above_ma20", "mkt_breadth_delta_5d",
    "mkt_ew_ret_5d", "mkt_ew_ret_20d", "mkt_xs_ret_1d_std",
})
LIQUIDITY_TIER_FLOORS: tuple[tuple[str, float], ...] = (
    ("liq_1m", 1_000_000.0),
    ("liq_3m", 3_000_000.0),
    ("liq_10m", 10_000_000.0),
)

# Hard-coded strictly causal feature allowlist (NO post-hoc or forward columns permitted!).
ALLOWED_ML_FEATURES: tuple[str, ...] = (
    # Volume & split-adjusted expansion
    "vr5_mean", "vr5_med", "adj_vr5_mean", "vr10_med",
    "vr20_mean", "vr20_med", "adj_vr20_mean", "vr40_mean",
    # Money amount expansion & directional flow
    "ar5_med", "ar10_med", "ar20_med", "ar40_med",
    "persist_amt_5d", "persist_up_amt_5d", "up_amt_ratio_10d", "cmf_10",
    # Volatility contraction (VCP)
    "rv_5_prev", "rv_20_prev", "rv_5_to_20",
    "range_5_prev", "range_20_prev", "range_5_to_20",
    # Candle microstructure & short momentum
    "ret_1d", "open_gap_1d", "ret_5d", "ret_10d", "ret_20d",
    "close_pos", "body_to_range", "upper_shadow_ratio",
    # Breakout margin & longer trend structure
    "brk_20_margin", "brk_40_margin", "dist_to_120d_high",
    "close_vs_ma60", "above_ma20_num",
    # Liquidity & price level (causal raw basis)
    "log_amount", "log_raw_close", "active_days_20", "log_board_lot_notional",
    # Strictly causal market regime & relative strength
    "mkt_breadth_above_ma20", "mkt_breadth_delta_5d",
    "mkt_ew_ret_5d", "mkt_ew_ret_20d", "mkt_xs_ret_1d_std",
    "rs_5d", "rs_20d", "is_post_resume_num", "ca_prev_5s_num",
)

FORBIDDEN_FEATURE_TOKENS: tuple[str, ...] = (
    "posthoc", "fwd", "mfe", "mae", "barrier", "exit_", "entry_", "label",
    "window_end", "holding_", "gross_return", "tb_",
)

ML_FEATURE_LABELS_ZH: dict[str, str] = {
    "vr5_mean": "5日均量比", "vr5_med": "5日中位量比", "adj_vr5_mean": "5日复权量比",
    "vr10_med": "10日中位量比", "vr20_mean": "20日均量比", "vr20_med": "20日中位量比",
    "adj_vr20_mean": "20日复权量比", "vr40_mean": "40日均量比",
    "ar5_med": "5日额比", "ar10_med": "10日额比", "ar20_med": "20日额比", "ar40_med": "40日额比",
    "persist_amt_5d": "5日放量天数", "persist_up_amt_5d": "5日放量阳线天数",
    "up_amt_ratio_10d": "10日上涨成交占比", "cmf_10": "10日资金流(CMF)",
    "rv_5_prev": "5日波动率", "rv_20_prev": "20日波动率", "rv_5_to_20": "波动率收敛比(5/20)",
    "range_5_prev": "5日振幅", "range_20_prev": "20日振幅", "range_5_to_20": "振幅收敛比(5/20)",
    "ret_1d": "1日涨跌", "open_gap_1d": "今开跳空", "ret_5d": "5日涨跌",
    "ret_10d": "10日涨跌", "ret_20d": "20日涨跌",
    "close_pos": "收盘区间位置", "body_to_range": "实体/振幅比", "upper_shadow_ratio": "上影线占比",
    "brk_20_margin": "距20日高突破幅度", "brk_40_margin": "距40日高突破幅度",
    "dist_to_120d_high": "距120日高点", "close_vs_ma60": "偏离60日均线",
    "above_ma20_num": "站上20日均线",
    "log_amount": "对数成交额", "log_raw_close": "对数股价",
    "active_days_20": "20日活跃天数", "log_board_lot_notional": "对数一手金额",
    "mkt_breadth_above_ma20": "市场MA20宽度", "mkt_breadth_delta_5d": "市场宽度5日变化",
    "mkt_ew_ret_5d": "市场5日动量", "mkt_ew_ret_20d": "市场20日动量",
    "mkt_xs_ret_1d_std": "全市场涨跌离散度", "rs_5d": "相对市场5日强弱",
    "rs_20d": "相对市场20日强弱", "is_post_resume_num": "是否复牌首日",
    "ca_prev_5s_num": "近5日公司行动",
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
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


def detect_available_ml_backends() -> tuple[list[str], dict[str, str]]:
    """Probe all ML backends independently; return ``(available, errors)``."""
    available: list[str] = []
    errors: dict[str, str] = {}
    for name, mod_name, hint in (
        ("lightgbm", "lightgbm", "Install with `pip install -e '.[dev,ml]'` (on macOS also run `brew install libomp`)"),
        ("sklearn", "sklearn.ensemble", "Install with `pip install -e '.[dev,ml]'`"),
    ):
        try:
            __import__(mod_name)
            available.append(name)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc} ({hint})"
            errors[name] = err_msg
            LOG.warning("ML backend %s unavailable: %s", name, err_msg)
    available.append("numpy_linear")
    return available, errors


def detect_ml_backend(preferred: str = "auto") -> str:
    """Select best available ML backend (or pass through ``all`` / ``ensemble``)."""
    pref = (preferred or "auto").strip().lower()
    if pref in ("all", "ensemble"):
        return pref
    if pref == "numpy_linear":
        return "numpy_linear"
    available, _ = detect_available_ml_backends()
    if pref in available:
        return pref
    if pref in ("lightgbm", "sklearn"):
        LOG.warning("Requested backend %s unavailable; falling back to %s", pref, available[0])
    return available[0]


def _resolve_backend_plan(preferred: str) -> tuple[list[str], bool, dict[str, str]]:
    """Return ``(individual_backends_to_run, include_ensemble, unavailable_errors)``."""
    pref = (preferred or "auto").strip().lower()
    available, errors = detect_available_ml_backends()
    if pref in ("all", "ensemble"):
        return available, (len(available) >= 2), errors
    if pref == "auto":
        return [available[0]], False, errors
    if pref in available:
        return [pref], False, errors
    LOG.warning("Requested backend %s unavailable; falling back to %s", pref, available[0])
    return [available[0]], False, errors


def validate_feature_allowlist(feature_cols: list[str] | tuple[str, ...]) -> list[str]:
    """Fail closed if any non-allowlisted or post-hoc/forward feature leaks in."""
    allowed = set(ALLOWED_ML_FEATURES)
    clean: list[str] = []
    for col in feature_cols:
        lc = col.lower()
        if col not in allowed or any(tok in lc for tok in FORBIDDEN_FEATURE_TOKENS):
            raise ValueError(f"Disallowed or potentially leaky ML feature: {col!r}")
        clean.append(col)
    if not clean:
        raise ValueError("Feature list is empty")
    return clean


def compute_ratchet_chandelier_exits(
    panel: pd.DataFrame,
    sidx_to_date: dict[int, date],
    *,
    horizon: int = 30,
    initial_sl: float = -0.15,
    ratchet_arm: float = 0.20,
    ratchet_lock: float = 0.05,
    trail_arm: float = 0.30,
    trail_pct: float = 0.12,
    max_entry_session_gap: int = 5,
    price_prefix: str = "tr_",
) -> dict[str, np.ndarray]:
    """Daily-OHLC-honest Ratchet + Uncapped Chandelier trailing exit labels.

    Critical causality guarantee: on holding day ``k`` (`k >= 2`), the active trailing stop
    ``stop_k`` is computed strictly from ``peak_high`` observed on **prior** completed bars
    ``[entry, k - 1]`` BEFORE inspecting bar ``k``'s open/high/low/close. There is zero
    intraday ordering ambiguity and NO fixed upper cap truncating Hong Kong fat-tail surges!

    Exit precedence on holding day ``k``:
    1. If ``k > 1`` and ``open_k <= stop_k`` -> gap exit at actual ``open_k``.
    2. Else if ``low_k <= stop_k`` -> stop exit at ``stop_k``.
    3. Update ``peak_high = max(peak_high, high_k)`` ONLY AFTER checking stop on day ``k``.
    4. If still open after ``horizon`` complete sessions -> timeout exit at ``close_horizon``.
    """
    n = len(panel)
    out_ret = np.full(n, np.nan, dtype="float64")
    out_mfe = np.full(n, np.nan, dtype="float64")
    out_mae = np.full(n, np.nan, dtype="float64")
    out_hold = np.full(n, np.nan, dtype="float64")
    out_reason = np.full(n, "incomplete", dtype=object)
    out_status = np.full(n, "insufficient_future_window", dtype=object)
    out_end_date = np.full(n, None, dtype=object)
    out_entry_date = np.full(n, None, dtype=object)
    out_exit_date = np.full(n, None, dtype=object)
    out_entry_open = np.full(n, np.nan, dtype="float64")
    out_hit_20 = np.zeros(n, dtype=bool)
    out_hit_30 = np.zeros(n, dtype=bool)
    out_crash_15 = np.zeros(n, dtype=bool)

    if n == 0 or horizon <= 0:
        return {
            "gross_return": out_ret, "mfe": out_mfe, "mae": out_mae,
            "holding_sessions": out_hold, "exit_reason": out_reason,
            "label_status": out_status, "window_end_date": out_end_date,
            "entry_date": out_entry_date, "exit_date": out_exit_date,
            "entry_open": out_entry_open, "y_surge_20": out_hit_20,
            "y_surge_30": out_hit_30, "y_crash_15": out_crash_15,
        }

    code_id = pd.factorize(panel["stock_code"].astype(str), sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    tdates = panel["trade_date"].to_numpy(dtype=object)
    opens = pd.to_numeric(panel[f"{price_prefix}open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(panel[f"{price_prefix}high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(panel[f"{price_prefix}low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(panel[f"{price_prefix}close"], errors="coerce").to_numpy(dtype="float64")
    vols = pd.to_numeric(panel["volume"], errors="coerce").to_numpy(dtype="float64")

    bar_valid = (
        np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes) & np.isfinite(vols)
        & (opens > 0.0) & (highs > 0.0) & (lows > 0.0) & (closes > 0.0) & (vols > 0.0)
        & (highs >= lows) & (highs >= np.maximum(opens, closes)) & (lows <= np.minimum(opens, closes))
    )

    # Pre-filter valid entries and complete contiguous horizon windows vectorized.
    e_pos = np.arange(n, dtype="int64") + 1
    in_b_e = e_pos < n
    safe_e = np.where(in_b_e, e_pos, 0)
    same_e = in_b_e & (code_id[safe_e] == code_id)
    e_sidx = np.where(same_e, sidx[safe_e], -1)
    gap_e = np.where(same_e, e_sidx - sidx, -1)
    e_open = np.where(same_e, opens[safe_e], np.nan)
    entry_ok = (
        same_e & (gap_e >= 1) & (gap_e <= max_entry_session_gap)
        & bar_valid[safe_e] & np.isfinite(e_open) & (e_open > 0.0)
    )

    bad_prefix = np.zeros(n + 1, dtype="int32")
    bad_prefix[1:] = np.cumsum((~bar_valid).astype("int32"))

    end_pos = np.arange(n, dtype="int64") + horizon
    in_b_end = end_pos < n
    safe_end = np.where(in_b_end, end_pos, 0)
    full_ok = (
        entry_ok & in_b_end
        & (code_id[safe_end] == code_id)
        & (sidx[safe_end] == e_sidx + horizon - 1)
        & ((bad_prefix[safe_end + 1] - bad_prefix[safe_e]) == 0)
    )

    valid_idx = np.flatnonzero(full_ok)
    if valid_idx.size == 0:
        return {
            "gross_return": out_ret, "mfe": out_mfe, "mae": out_mae,
            "holding_sessions": out_hold, "exit_reason": out_reason,
            "label_status": out_status, "window_end_date": out_end_date,
            "entry_date": out_entry_date, "exit_date": out_exit_date,
            "entry_open": out_entry_open, "y_surge_20": out_hit_20,
            "y_surge_30": out_hit_30, "y_crash_15": out_crash_15,
        }

    # Vectorized stepping across k = 1..horizon using strictly prior peak_high!
    eo = opens[valid_idx + 1]
    stop_px = eo * (1.0 + float(initial_sl))
    floor_px = eo * (1.0 + float(ratchet_lock))
    arm_ratchet_px = eo * (1.0 + float(ratchet_arm))
    arm_trail_px = eo * (1.0 + float(trail_arm))
    trail_keep = 1.0 - float(trail_pct)

    m = valid_idx.size
    alive = np.ones(m, dtype=bool)
    peak_high = eo.copy()
    run_max_h = np.full(m, -np.inf, dtype="float64")
    run_min_l = np.full(m, np.inf, dtype="float64")
    exit_ret = np.full(m, np.nan, dtype="float64")
    exit_hold = np.full(m, float(horizon), dtype="float64")
    exit_rsn = np.full(m, "timeout", dtype=object)
    stopped_before_peak = np.zeros(m, dtype=bool)
    hit20_clean = np.zeros(m, dtype=bool)
    hit30_clean = np.zeros(m, dtype=bool)
    crash15 = np.zeros(m, dtype=bool)

    for k in range(1, horizon + 1):
        pk = valid_idx + k
        ok_k = opens[pk]
        hk = highs[pk]
        lk = lows[pk]

        run_max_h = np.maximum(run_max_h, hk)
        run_min_l = np.minimum(run_min_l, lk)

        # Track whether -15% crash happens before hitting +20% (for entry router target y_crash_15).
        dn15 = lk <= (eo * 0.85)
        up20 = hk >= (eo * 1.20)
        crash15 |= (~hit20_clean) & dn15
        hit20_clean |= up20
        hit30_clean |= hk >= (eo * 1.30)

        if k == 1:
            active_stop = stop_px
            mode = np.zeros(m, dtype="int8")  # 0=init_sl, 1=ratchet, 2=chandelier
        else:
            # Stop for day k uses peak_high strictly through day k-1!
            ratchet_on = peak_high >= arm_ratchet_px
            trail_on = peak_high >= arm_trail_px
            cand_trail = peak_high * trail_keep
            active_stop = stop_px.copy()
            mode = np.zeros(m, dtype="int8")
            active_stop = np.where(ratchet_on & (floor_px > active_stop), floor_px, active_stop)
            mode = np.where(ratchet_on & (floor_px >= stop_px), 1, mode)
            use_tr = trail_on & (cand_trail > active_stop)
            active_stop = np.where(use_tr, cand_trail, active_stop)
            mode = np.where(use_tr, 2, mode)

        # Chronological check: open gap down first (k > 1), then intraday stop touch.
        gap_hit = alive & (k > 1) & (ok_k <= active_stop)
        if gap_hit.any():
            exit_ret[gap_hit] = ok_k[gap_hit] / eo[gap_hit] - 1.0
            exit_hold[gap_hit] = float(k)
            exit_rsn[gap_hit] = np.where(
                mode[gap_hit] == 2, "chandelier_gap",
                np.where(mode[gap_hit] == 1, "ratchet_gap", "stop_gap"),
            )
            alive[gap_hit] = False

        low_hit = alive & (lk <= active_stop)
        if low_hit.any():
            exit_ret[low_hit] = active_stop[low_hit] / eo[low_hit] - 1.0
            exit_hold[low_hit] = float(k)
            exit_rsn[low_hit] = np.where(
                mode[low_hit] == 2, "chandelier_stop",
                np.where(mode[low_hit] == 1, "ratchet_stop", "initial_stop"),
            )
            alive[low_hit] = False

        # Strictly update peak_high AFTER checking day k's stop!
        peak_high = np.maximum(peak_high, hk)

    if alive.any():
        last_closes = closes[valid_idx[alive] + horizon]
        exit_ret[alive] = last_closes / eo[alive] - 1.0
        exit_hold[alive] = float(horizon)
        exit_rsn[alive] = "timeout"

    del stopped_before_peak
    out_ret[valid_idx] = exit_ret
    out_mfe[valid_idx] = run_max_h / eo - 1.0
    out_mae[valid_idx] = run_min_l / eo - 1.0
    out_hold[valid_idx] = exit_hold
    out_reason[valid_idx] = exit_rsn
    out_status[valid_idx] = STATUS_COMPLETE
    out_entry_date[valid_idx] = tdates[valid_idx + 1]
    out_exit_date[valid_idx] = tdates[valid_idx + exit_hold.astype("int64")]
    out_entry_open[valid_idx] = eo
    out_end_date[valid_idx] = [
        sidx_to_date.get(int(s), tdates[valid_idx[j] + horizon])
        for j, s in enumerate((e_sidx[valid_idx] + horizon - 1).tolist())
    ]
    out_hit_20[valid_idx] = hit20_clean
    out_hit_30[valid_idx] = hit30_clean
    out_crash_15[valid_idx] = crash15

    return {
        "gross_return": out_ret,
        "mfe": out_mfe,
        "mae": out_mae,
        "holding_sessions": out_hold,
        "exit_reason": out_reason,
        "label_status": out_status,
        "window_end_date": out_end_date,
        "entry_date": out_entry_date,
        "exit_date": out_exit_date,
        "entry_open": out_entry_open,
        "y_surge_20": out_hit_20,
        "y_surge_30": out_hit_30,
        "y_crash_15": out_crash_15,
    }


def _enrich_ml_features(panel: pd.DataFrame, regime_daily: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Attach strictly causal regime + relative strength + log-scaled features."""
    df = panel.copy()
    if not regime_daily.empty:
        rmap = regime_daily.set_index("trade_date")
        for col in (
            "mkt_breadth_above_ma20", "mkt_breadth_delta_5d",
            "mkt_ew_ret_5d", "mkt_ew_ret_20d", "mkt_xs_ret_1d_std",
        ):
            if col in rmap.columns:
                df[col] = df["trade_date"].map(rmap[col])
            else:
                df[col] = np.nan
    else:
        for col in (
            "mkt_breadth_above_ma20", "mkt_breadth_delta_5d",
            "mkt_ew_ret_5d", "mkt_ew_ret_20d", "mkt_xs_ret_1d_std",
        ):
            df[col] = np.nan

    ret5 = pd.to_numeric(df["ret_5d"], errors="coerce") if "ret_5d" in df.columns else pd.Series(np.nan, index=df.index)
    ret20 = pd.to_numeric(df["ret_20d"], errors="coerce") if "ret_20d" in df.columns else pd.Series(np.nan, index=df.index)
    df["rs_5d"] = ret5 - pd.to_numeric(df["mkt_ew_ret_5d"], errors="coerce")
    df["rs_20d"] = ret20 - pd.to_numeric(df["mkt_ew_ret_20d"], errors="coerce")

    amt = pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype="float64")
    rc = pd.to_numeric(df["raw_close"], errors="coerce").to_numpy(dtype="float64")
    bln = pd.to_numeric(df["board_lot_notional"], errors="coerce").to_numpy(dtype="float64") if "board_lot_notional" in df.columns else np.full(len(df), np.nan)
    df["log_amount"] = np.where(np.isfinite(amt) & (amt > 0), np.log1p(amt), np.nan)
    df["log_raw_close"] = np.where(np.isfinite(rc) & (rc > 0), np.log(rc), np.nan)
    df["log_board_lot_notional"] = np.where(np.isfinite(bln) & (bln > 0), np.log1p(bln), np.nan)

    above = df["above_ma20"] if "above_ma20" in df.columns else pd.Series(np.nan, index=df.index)
    df["above_ma20_num"] = pd.to_numeric(above.astype("float64"), errors="coerce")
    post_res = df["is_post_resume"] if "is_post_resume" in df.columns else pd.Series(False, index=df.index)
    ca_prev = df["ca_prev_5s"] if "ca_prev_5s" in df.columns else pd.Series(False, index=df.index)
    df["is_post_resume_num"] = post_res.fillna(False).astype("float64")
    df["ca_prev_5s_num"] = ca_prev.fillna(False).astype("float64")

    present = [c for c in ALLOWED_ML_FEATURES if c in df.columns]
    validated = validate_feature_allowlist(present)
    return df, validated


def _compute_sample_weights(
    codes: np.ndarray,
    sidx: np.ndarray,
    trade_dates: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """López de Prado overlap-uniqueness proxy * daily cross-sectional cluster damping."""
    n = len(codes)
    if n == 0:
        return np.array([], dtype="float64")
    df_w = pd.DataFrame({"c": codes, "s": sidx, "d": trade_dates, "orig": np.arange(n)})
    # Daily cluster damping: downweight huge macro-beta signal days.
    day_cnt = df_w.groupby("d")["orig"].transform("count").to_numpy(dtype="float64")
    w_day = 1.0 / np.sqrt(np.maximum(day_cnt, 1.0))

    # Per-code label-overlap density within +/- horizon sessions (uniqueness proxy).
    uniq = np.ones(n, dtype="float64")
    df_sorted = df_w.sort_values(["c", "s"]).reset_index(drop=True)
    sc = df_sorted["c"].to_numpy()
    ss = df_sorted["s"].to_numpy(dtype="int64")
    orig = df_sorted["orig"].to_numpy(dtype="int64")
    starts = np.r_[0, np.flatnonzero(sc[1:] != sc[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    h = max(1, int(horizon))
    for st, en in zip(starts, ends):
        if en - st <= 1:
            continue
        seg = ss[st:en]
        lo = np.searchsorted(seg, seg - h + 1, side="left")
        hi = np.searchsorted(seg, seg + h - 1, side="right")
        uniq[orig[st:en]] = 1.0 / np.maximum((hi - lo).astype("float64"), 1.0)

    w = w_day * uniq
    mean_w = float(np.nanmean(w))
    if np.isfinite(mean_w) and mean_w > 0:
        w = w / mean_w
    return w


class _FoldPreprocessor:
    """Strictly fold-local median imputation, winsorization (1%-99%), and z-scaling."""

    def __init__(self) -> None:
        self.medians: np.ndarray | None = None
        self.lo: np.ndarray | None = None
        self.hi: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self.keep_mask: np.ndarray | None = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype="float64")
        all_nan = np.all(~np.isfinite(Xf), axis=0)
        med = np.zeros(Xf.shape[1], dtype="float64")
        if (~all_nan).any():
            med[~all_nan] = np.nanmedian(Xf[:, ~all_nan], axis=0)
        Xc = np.where(np.isfinite(Xf), Xf, med[None, :])
        lo = np.percentile(Xc, 1.0, axis=0)
        hi = np.percentile(Xc, 99.0, axis=0)
        Xc = np.clip(Xc, lo[None, :], hi[None, :])
        mu = Xc.mean(axis=0)
        sd = Xc.std(axis=0)
        keep = (~all_nan) & np.isfinite(sd) & (sd > 1e-8)
        self.medians, self.lo, self.hi, self.means, self.stds, self.keep_mask = med, lo, hi, mu, sd, keep
        if not keep.any():
            return np.zeros((Xf.shape[0], 1), dtype="float64")
        return (Xc[:, keep] - mu[None, keep]) / sd[None, keep]

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.medians is not None and self.keep_mask is not None
        Xf = np.asarray(X, dtype="float64")
        Xc = np.where(np.isfinite(Xf), Xf, self.medians[None, :])
        Xc = np.clip(Xc, self.lo[None, :], self.hi[None, :])
        if not self.keep_mask.any():
            return np.zeros((Xf.shape[0], 1), dtype="float64")
        return (Xc[:, self.keep_mask] - self.means[None, self.keep_mask]) / self.stds[None, self.keep_mask]


def _fit_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float = 25.0) -> tuple[np.ndarray, float]:
    sw = np.sqrt(np.maximum(w, 1e-6))
    yw = y * sw
    w_sum = float(np.sum(w))
    y_bar = float(np.sum(w * y) / max(w_sum, 1e-12))
    yw_c = yw - y_bar * sw
    x_bar = np.sum(X * w[:, None], axis=0) / max(w_sum, 1e-12)
    Xw_c = (X - x_bar[None, :]) * sw[:, None]
    p = X.shape[1]
    A = Xw_c.T @ Xw_c + alpha * np.eye(p, dtype="float64")
    b = Xw_c.T @ yw_c
    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
    intercept = float(y_bar - x_bar @ coef)
    return coef, intercept


def _fit_irls_logistic(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    alpha: float = 15.0,
    max_iter: int = 20,
) -> tuple[np.ndarray, float]:
    n, p = X.shape
    coef = np.zeros(p, dtype="float64")
    p0 = float(np.clip(np.sum(w * y) / max(np.sum(w), 1e-12), 1e-4, 1.0 - 1e-4))
    intercept = math.log(p0 / (1.0 - p0))
    reg = np.eye(p + 1, dtype="float64") * alpha
    reg[0, 0] = 1e-6
    Xd = np.concatenate([np.ones((n, 1), dtype="float64"), X], axis=1)
    theta = np.concatenate([[intercept], coef])
    for _ in range(max_iter):
        z = np.clip(Xd @ theta, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        wt = w * np.maximum(prob * (1.0 - prob), 1e-5)
        grad = Xd.T @ (w * (prob - y)) + reg @ theta
        H = (Xd.T * wt[None, :]) @ Xd + reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        theta -= step
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return theta[1:], float(theta[0])


def _fit_predict_heads(
    backend: str,
    X_tr: np.ndarray,
    y_ret_tr: np.ndarray,
    y_surge_tr: np.ndarray,
    y_crash_tr: np.ndarray,
    w_tr: np.ndarray,
    X_eval: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 3 heads (ret regressor, surge classifier, crash classifier) + importance vector."""
    n_f = X_tr.shape[1]
    if backend == "lightgbm":
        import lightgbm as lgb

        reg = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.04, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1,
        )
        reg.fit(X_tr, y_ret_tr, sample_weight=w_tr)
        p_ret = reg.predict(X_eval)

        clf_s = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.04, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1,
        )
        if len(np.unique(y_surge_tr)) > 1:
            clf_s.fit(X_tr, y_surge_tr, sample_weight=w_tr)
            p_surge = clf_s.predict_proba(X_eval)[:, 1]
        else:
            p_surge = np.full(len(X_eval), float(y_surge_tr.mean()))

        clf_c = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.04, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1,
        )
        if len(np.unique(y_crash_tr)) > 1:
            clf_c.fit(X_tr, y_crash_tr, sample_weight=w_tr)
            p_crash = clf_c.predict_proba(X_eval)[:, 1]
        else:
            p_crash = np.full(len(X_eval), float(y_crash_tr.mean()))
        imp = np.asarray(reg.feature_importances_, dtype="float64")
        imp = imp / max(imp.sum(), 1e-12)
        return p_ret, p_surge, p_crash, imp

    if backend == "sklearn":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        reg = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=5.0, random_state=seed,
        )
        reg.fit(X_tr, y_ret_tr, sample_weight=w_tr)
        p_ret = reg.predict(X_eval)

        if len(np.unique(y_surge_tr)) > 1:
            clf_s = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                l2_regularization=5.0, random_state=seed,
            )
            clf_s.fit(X_tr, y_surge_tr, sample_weight=w_tr)
            p_surge = clf_s.predict_proba(X_eval)[:, 1]
        else:
            p_surge = np.full(len(X_eval), float(y_surge_tr.mean()))

        if len(np.unique(y_crash_tr)) > 1:
            clf_c = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                l2_regularization=5.0, random_state=seed,
            )
            clf_c.fit(X_tr, y_crash_tr, sample_weight=w_tr)
            p_crash = clf_c.predict_proba(X_eval)[:, 1]
        else:
            p_crash = np.full(len(X_eval), float(y_crash_tr.mean()))

        # Fast correlation-magnitude importance proxy (avoids slow permutation cost on large panels).
        yc = y_ret_tr - y_ret_tr.mean()
        yn = np.linalg.norm(yc) + 1e-12
        imp = np.array([
            abs(float((X_tr[:, j] - X_tr[:, j].mean()) @ yc) / ((np.linalg.norm(X_tr[:, j] - X_tr[:, j].mean()) + 1e-12) * yn))
            for j in range(n_f)
        ], dtype="float64")
        imp = imp / max(imp.sum(), 1e-12)
        return p_ret, p_surge, p_crash, imp

    # Tier 3: Zero-dependency pure-NumPy L2 Ridge + IRLS Logistic Regression.
    c_ret, b_ret = _fit_ridge(X_tr, y_ret_tr, w_tr, alpha=max(25.0, 0.05 * len(X_tr)))
    p_ret = X_eval @ c_ret + b_ret

    if len(np.unique(y_surge_tr)) > 1:
        c_s, b_s = _fit_irls_logistic(X_tr, y_surge_tr.astype("float64"), w_tr, alpha=max(15.0, 0.03 * len(X_tr)))
        p_surge = 1.0 / (1.0 + np.exp(-np.clip(X_eval @ c_s + b_s, -30.0, 30.0)))
    else:
        p_surge = np.full(len(X_eval), float(y_surge_tr.mean()))
        c_s = np.zeros(n_f, dtype="float64")

    if len(np.unique(y_crash_tr)) > 1:
        c_c, b_c = _fit_irls_logistic(X_tr, y_crash_tr.astype("float64"), w_tr, alpha=max(15.0, 0.03 * len(X_tr)))
        p_crash = 1.0 / (1.0 + np.exp(-np.clip(X_eval @ c_c + b_c, -30.0, 30.0)))
    else:
        p_crash = np.full(len(X_eval), float(y_crash_tr.mean()))

    imp = np.abs(c_ret) / max(np.abs(c_ret).sum(), 1e-12) * 0.65 + np.abs(c_s) / max(np.abs(c_s).sum(), 1e-12) * 0.35
    return p_ret, p_surge, p_crash, imp


def _event_robustness_stats(vals: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute gross return summary including top-1% / top-5% outlier-trimmed means."""
    arr = pd.to_numeric(vals, errors="coerce").to_numpy(dtype="float64") if not isinstance(vals, np.ndarray) else vals.astype("float64")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean": np.nan, "median": np.nan, "trim1_mean": np.nan, "trim5_mean": np.nan,
            "p10": np.nan, "p90": np.nan, "max": np.nan, "min": np.nan, "win_rate": np.nan,
        }
    s_arr = np.sort(arr)
    n = s_arr.size
    cut1 = max(1, int(math.floor(n * 0.01))) if n >= 50 else 0
    cut5 = max(1, int(math.floor(n * 0.05))) if n >= 20 else 0
    t1 = s_arr[: n - cut1] if cut1 > 0 else s_arr
    t5 = s_arr[: n - cut5] if cut5 > 0 else s_arr
    return {
        "mean": float(s_arr.mean()),
        "median": float(np.median(s_arr)),
        "trim1_mean": float(t1.mean()) if t1.size else np.nan,
        "trim5_mean": float(t5.mean()) if t5.size else np.nan,
        "p10": float(np.percentile(s_arr, 10.0)),
        "p90": float(np.percentile(s_arr, 90.0)),
        "max": float(s_arr[-1]),
        "min": float(s_arr[0]),
        "win_rate": float((s_arr > 0.0).mean()),
    }


def _simulate_slot_portfolio(
    signals_df: pd.DataFrame,
    *,
    ret_col: str,
    hold_col: str,
    all_dates: list[date],
    max_slots: int = 10,
    score_col: str | None = None,
    mtm_closes: dict[str, dict[date, float]] | None = None,
    entry_date_col: str | None = None,
    exit_date_col: str | None = None,
    entry_open_col: str | None = None,
    return_trades: bool = False,
) -> tuple[dict[str, float], pd.DataFrame] | tuple[dict[str, float], pd.DataFrame, list[dict[str, Any]]]:
    """Simulate a non-overlapping equal-weight ``max_slots`` gross portfolio with cash recycling.

    When ``mtm_closes`` is supplied, open positions are marked daily at ``tr_close / entry_open``
    (true daily mark-to-market for honest max drawdown & Sharpe). When ``mtm_closes`` is None,
    open positions stay marked at cost until ``exit_day_idx <= di`` (zero early P&L booking).
    """
    empty_stats: dict[str, float] = {
        "trades": 0, "total_gross_ret": 0.0, "cagr_gross": 0.0,
        "max_dd": 0.0, "mean_trade_gross": np.nan, "win_rate": np.nan, "sharpe_approx": 0.0,
    }
    empty_curve = pd.DataFrame(columns=["trade_date", "equity", "active_slots"])
    if signals_df.empty or not all_dates:
        return (empty_stats, empty_curve, []) if return_trades else (empty_stats, empty_curve)

    work = signals_df.dropna(subset=[ret_col, hold_col, "signal_date"]).copy()
    if work.empty:
        return (empty_stats, empty_curve, []) if return_trades else (empty_stats, empty_curve)

    sort_cols = ["signal_date"] + ([score_col] if score_col and score_col in work.columns else [])
    asc = [True] + ([False] if score_col and score_col in work.columns else [])
    work = work.sort_values(sort_cols, ascending=asc)
    date_to_i = {d: i for i, d in enumerate(all_dates)}
    n_d = len(all_dates)

    # Active positions: (exit_day_idx, entry_day_idx, stock_code, cost_alloc, entry_open, final_val, last_known_val)
    cash = 1.0
    active: list[list[Any]] = []
    by_day: dict[int, list[dict[str, Any]]] = {}
    for rec in work.to_dict("records"):
        di = date_to_i.get(rec["signal_date"])
        if di is not None:
            by_day.setdefault(di, []).append(rec)

    eq_vals = np.ones(n_d, dtype="float64")
    slot_vals = np.zeros(n_d, dtype="int32")
    trade_rets: list[float] = []
    audit_trades: list[dict[str, Any]] = []
    slot_frac = 1.0 / float(max(1, max_slots))
    open_codes: set[str] = set()

    def _mark_pos(pos: list[Any], cur_date: date, cur_di: int) -> float:
        cost = float(pos[3])
        if mtm_closes is None or cur_di < int(pos[1]):
            return cost
        e_px = float(pos[4])
        if not (np.isfinite(e_px) and e_px > 0.0):
            return float(pos[6])
        c_map = mtm_closes.get(str(pos[2]))
        if not c_map:
            return float(pos[6])
        px = c_map.get(cur_date)
        if px is not None and np.isfinite(px) and px > 0.0:
            val = cost * (float(px) / e_px)
            pos[6] = val
            return val
        return float(pos[6])

    for di in range(n_d):
        cur_d = all_dates[di]
        # Settle positions maturing on or before di.
        still: list[list[Any]] = []
        for pos in active:
            if int(pos[0]) <= di:
                cash += float(pos[5])
                open_codes.discard(str(pos[2]))
            else:
                still.append(pos)
        active = still

        # Compute mark-to-market equity BEFORE opening new slots on di.
        open_val = sum(_mark_pos(pos, cur_d, di) for pos in active)
        free_slots = max_slots - len(active)
        if free_slots > 0 and di in by_day:
            cur_eq = cash + open_val
            per_slot = min(cash / free_slots, cur_eq * slot_frac)
            for rec in by_day[di]:
                if len(active) >= max_slots or cash < 1e-6:
                    break
                sc = str(rec["stock_code"])
                if sc in open_codes:
                    continue
                alloc = min(cash, per_slot)
                r = float(rec[ret_col])
                h = max(1, int(round(float(rec[hold_col]))))
                ex_d_raw = rec.get(exit_date_col) if exit_date_col else None
                en_d_raw = rec.get(entry_date_col) if entry_date_col else None
                ex_i = date_to_i.get(ex_d_raw) if ex_d_raw is not None else None
                if ex_i is None:
                    ex_i = min(n_d - 1, di + h)
                en_i = date_to_i.get(en_d_raw) if en_d_raw is not None else min(n_d - 1, di + 1)
                e_open = float(rec[entry_open_col]) if (entry_open_col and rec.get(entry_open_col) is not None and pd.notna(rec.get(entry_open_col))) else np.nan
                final_val = alloc * (1.0 + r)
                cash -= alloc
                active.append([ex_i, en_i, sc, alloc, e_open, final_val, alloc])
                open_codes.add(sc)
                trade_rets.append(r)
                if return_trades:
                    audit_trades.append({
                        "signal_date": rec.get("signal_date"),
                        "entry_date": en_d_raw,
                        "exit_date": ex_d_raw if ex_d_raw is not None else all_dates[ex_i],
                        "stock_code": sc,
                        "raw_close": rec.get("raw_close"),
                        "amount": rec.get("amount"),
                        "vr20_mean": rec.get("vr20_mean"),
                        "ret_5d": rec.get("ret_5d"),
                        "range_20_prev": rec.get("range_20_prev"),
                        "entry_open": e_open,
                        "holding_sessions": h,
                        "exit_reason": rec.get("chandelier_reason") if ret_col == "chandelier_ret" else "fixed_tb",
                        "gross_return": r,
                        "mfe": rec.get("mfe"),
                        "mae": rec.get("mae"),
                        "ml_alpha_score": rec.get("ml_alpha_score"),
                        "pred_chandelier_ret": rec.get("pred_chandelier_ret"),
                        "pred_p_surge20": rec.get("pred_p_surge20"),
                        "pred_p_crash15": rec.get("pred_p_crash15"),
                        "entry_route": rec.get("entry_route"),
                        "is_rule_g": bool(rec.get("is_rule_g", False)),
                        "portfolio_alloc_frac": float(alloc / max(cur_eq, 1e-12)),
                        "portfolio_pnl_contrib": float((alloc * r) / max(cur_eq, 1e-12)),
                    })

        # Recompute end-of-day equity (newly opened positions mark at cost on signal_date since di < en_i).
        eq_vals[di] = cash + sum(_mark_pos(pos, cur_d, di) for pos in active)
        slot_vals[di] = len(active)

    settled_end_eq = cash + sum(float(pos[5]) for pos in active)
    # Only overwrite final day if mtm_closes is disabled; with extended all_dates all complete trades settle on their real exit_date!
    if active and mtm_closes is None:
        eq_vals[-1] = settled_end_eq
    end_eq = float(settled_end_eq)
    total_ret = end_eq - 1.0
    years = max(n_d / 245.0, 1.0 / 245.0)
    cagr = (max(end_eq, 1e-6) ** (1.0 / years)) - 1.0
    peak = np.maximum.accumulate(eq_vals)
    dd = eq_vals / np.maximum(peak, 1e-12) - 1.0
    max_dd = float(dd.min())
    d_rets = np.diff(eq_vals) / np.maximum(eq_vals[:-1], 1e-12)
    sharpe = float((d_rets.mean() / d_rets.std(ddof=1)) * math.sqrt(245.0)) if len(d_rets) > 2 and d_rets.std(ddof=1) > 1e-12 else 0.0
    curve_df = pd.DataFrame({"trade_date": all_dates, "equity": eq_vals, "active_slots": slot_vals})
    tr_arr = np.asarray(trade_rets, dtype="float64")
    stats = {
        "trades": int(len(tr_arr)),
        "total_gross_ret": float(total_ret),
        "cagr_gross": float(cagr),
        "max_dd": max_dd,
        "mean_trade_gross": float(tr_arr.mean()) if tr_arr.size else np.nan,
        "win_rate": float((tr_arr > 0.0).mean()) if tr_arr.size else np.nan,
        "sharpe_approx": sharpe,
    }
    return (stats, curve_df, audit_trades) if return_trades else (stats, curve_df)


def _build_expanding_folds(
    unique_dates: list[date],
    *,
    n_folds: int = 4,
    min_train_frac: float = 0.45,
) -> list[tuple[date, date, date]]:
    """Return list of `(train_end, test_start, test_end)` chronological expanding folds."""
    n_d = len(unique_dates)
    if n_d < 40:
        return []
    first_te = int(math.floor(n_d * min_train_frac))
    rem = n_d - first_te
    eff_folds = max(1, min(int(n_folds), rem // 10))
    if eff_folds == 0:
        return []
    edges = np.linspace(first_te, n_d, eff_folds + 1, dtype=int)
    folds: list[tuple[date, date, date]] = []
    for i in range(eff_folds):
        ts_idx = int(edges[i])
        te_idx = int(edges[i + 1]) - 1
        if ts_idx <= 5 or te_idx < ts_idx:
            continue
        folds.append((unique_dates[ts_idx - 1], unique_dates[ts_idx], unique_dates[te_idx]))
    return folds


def _xs_zscore(vals: np.ndarray) -> np.ndarray:
    v = np.asarray(vals, dtype="float64")
    fin = np.isfinite(v)
    if fin.sum() < 2:
        return np.zeros_like(v)
    mu = float(v[fin].mean())
    sd = float(v[fin].std(ddof=0))
    if sd <= 1e-12:
        return np.zeros_like(v)
    return np.where(fin, (v - mu) / sd, 0.0)


def _by_date_xs_zscore(vals: np.ndarray, signal_dates: np.ndarray) -> np.ndarray:
    """Z-score strictly within each signal_date cross-section (zero cross-date leakage)."""
    v = np.asarray(vals, dtype="float64")
    out = np.zeros_like(v)
    if v.size == 0:
        return out
    groups: dict[Any, list[int]] = {}
    for idx, d in enumerate(signal_dates):
        groups.setdefault(d, []).append(idx)
    for idxs in groups.values():
        arr_idx = np.asarray(idxs, dtype="int64")
        out[arr_idx] = _xs_zscore(v[arr_idx])
    return out


def _build_mtm_closes(panel: pd.DataFrame, needed_codes: set[str], min_date: date) -> dict[str, dict[date, float]]:
    """Build lightweight ``code -> {trade_date: tr_close}`` lookup only for traded codes."""
    if not needed_codes or panel.empty:
        return {}
    sub = panel[panel["stock_code"].astype(str).isin(needed_codes) & (panel["trade_date"] >= min_date)]
    if sub.empty:
        return {}
    closes = pd.to_numeric(sub["tr_close"], errors="coerce").to_numpy(dtype="float64")
    codes = sub["stock_code"].astype(str).to_numpy()
    dates = sub["trade_date"].to_numpy(dtype=object)
    out: dict[str, dict[date, float]] = {}
    for sc, dt, px in zip(codes, dates, closes):
        if np.isfinite(px) and px > 0.0 and dt is not None:
            out.setdefault(sc, {})[dt] = float(px)
    return out


def _backend_display_zh(name: str) -> str:
    return {
        "ensemble": "融合Ensemble",
        "lightgbm": "LightGBM",
        "sklearn": "Sklearn树",
        "numpy_linear": "线性Ridge",
    }.get(name, name)


def run_ml_alpha_study(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path = "reports/ml_alpha_latest",
    backend: str = "auto",
    horizon: int = 30,
    initial_sl: float = -0.15,
    ratchet_arm: float = 0.20,
    ratchet_lock: float = 0.05,
    trail_arm: float = 0.30,
    trail_pct: float = 0.12,
    fixed_pt: float = 0.30,
    fixed_sl: float = -0.15,
    min_amount_hkd: float = 1_000_000.0,
    min_active_days: int = 10,
    min_raw_close: float = 0.10,
    n_folds: int = 4,
    top_k_daily: int = 5,
    max_slots: int = 10,
    crash_route_threshold: float = 0.45,
    seed: int = 42,
    _panel_override: pd.DataFrame | None = None,
    _sidx_to_date_override: dict[int, date] | None = None,
) -> dict[str, Any]:
    """Run expanding Purged Walk-Forward ML Alpha v2 (multi-model + ensemble + daily MTM audit)."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    indiv_backends, include_ensemble, unavailable_errs = _resolve_backend_plan(backend)
    primary_backend = "ensemble" if include_ensemble else indiv_backends[0]
    models_to_eval = (["ensemble"] + indiv_backends) if include_ensemble else list(indiv_backends)

    if _panel_override is not None and _sidx_to_date_override is not None:
        raw_panel = _panel_override.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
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
        raw_panel = build_unified_surge_features(bdir)

    if raw_panel.empty:
        raise ValueError("Feature panel is empty")

    raw_panel = raw_panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
    regime_daily = compute_causal_market_regime(raw_panel)
    panel, feat_cols = _enrich_ml_features(raw_panel, regime_daily)

    amt = pd.to_numeric(panel["amount"], errors="coerce").to_numpy(dtype="float64")
    act20 = pd.to_numeric(panel["active_days_20"], errors="coerce").to_numpy(dtype="float64")
    rc = pd.to_numeric(panel["raw_close"], errors="coerce").to_numpy(dtype="float64")
    pool_mask = (
        np.isfinite(amt) & (amt >= float(min_amount_hkd))
        & np.isfinite(act20) & (act20 >= float(min_active_days))
        & np.isfinite(rc) & (rc >= float(min_raw_close))
    )
    vr20_m = pd.to_numeric(panel["vr20_mean"], errors="coerce").to_numpy(dtype="float64")
    cpos = pd.to_numeric(panel["close_pos"], errors="coerce").to_numpy(dtype="float64")
    pers5 = pd.to_numeric(panel["persist_amt_5d"], errors="coerce").to_numpy(dtype="float64")
    rng20 = pd.to_numeric(panel["range_20_prev"], errors="coerce").to_numpy(dtype="float64")
    ret5 = pd.to_numeric(panel["ret_5d"], errors="coerce").to_numpy(dtype="float64")
    brk40 = panel["breakout_40"].fillna(False).to_numpy(dtype=bool) if "breakout_40" in panel.columns else np.zeros(len(panel), dtype=bool)
    rule_g_mask = (
        pool_mask & np.isfinite(vr20_m) & (vr20_m >= 2.0) & brk40
        & np.isfinite(cpos) & (cpos >= 0.70) & np.isfinite(pers5) & (pers5 >= 3)
        & np.isfinite(rng20) & (rng20 <= 0.40) & np.isfinite(ret5) & (ret5 <= 0.35)
    )

    ch_lbl = compute_ratchet_chandelier_exits(
        panel, sidx_to_date,
        horizon=horizon, initial_sl=initial_sl,
        ratchet_arm=ratchet_arm, ratchet_lock=ratchet_lock,
        trail_arm=trail_arm, trail_pct=trail_pct,
    )
    tb_all = compute_vectorized_triple_barrier_and_speed(
        panel, sidx_to_date,
        horizons=(horizon,), profit_take=fixed_pt, stop_loss=fixed_sl,
        eval_mask=pool_mask,
    )
    tb_lbl = tb_all[horizon]

    is_comp_ch = (ch_lbl["label_status"] == STATUS_COMPLETE) & np.isfinite(ch_lbl["gross_return"])
    is_comp_tb = (tb_lbl["label_status"] == STATUS_COMPLETE) & np.isfinite(tb_lbl["gross_return"])
    labeled_pool = pool_mask & is_comp_ch

    unique_dates = sorted({d for d in panel.loc[labeled_pool, "trade_date"].tolist() if d is not None})
    folds = _build_expanding_folds(unique_dates, n_folds=n_folds, min_train_frac=0.45)

    X_all = panel[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
    tdates = panel["trade_date"].to_numpy(dtype=object)
    codes = panel["stock_code"].astype(str).to_numpy()
    code_ids = pd.factorize(panel["stock_code"].astype(str), sort=False)[0].astype("int32")
    sidxs = panel["session_index"].to_numpy(dtype="int64")
    w_ends = ch_lbl["window_end_date"]
    y_ret_all = ch_lbl["gross_return"]
    y_s20_all = ch_lbl["y_surge_20"].astype("int8")
    y_s30_all = ch_lbl["y_surge_30"].astype("int8")
    y_crash_all = ch_lbl["y_crash_15"].astype("int8")
    y_mfe_all = ch_lbl["mfe"]
    y_mae_all = ch_lbl["mae"]

    latest_date = panel["trade_date"].max()
    latest_pool_idx = np.flatnonzero(pool_mask & (tdates == latest_date))

    fold_rows: list[dict[str, Any]] = []
    oos_base_frames: list[pd.DataFrame] = []
    oos_model_preds: dict[str, list[pd.DataFrame]] = {m: [] for m in models_to_eval}
    imp_accums: dict[str, np.ndarray] = {b: np.zeros(len(feat_cols), dtype="float64") for b in indiv_backends}
    imp_counts: dict[str, int] = {b: 0 for b in indiv_backends}

    for fi, (tr_end, te_start, te_end) in enumerate(folds, start=1):
        w_ok = np.array([wd is not None and wd < te_start for wd in w_ends], dtype=bool)
        tr_idx = np.flatnonzero(labeled_pool & (tdates <= tr_end) & w_ok)
        te_idx = np.flatnonzero(labeled_pool & (tdates >= te_start) & (tdates <= te_end))
        if tr_idx.size < 30 or te_idx.size < 10:
            continue

        prep = _FoldPreprocessor()
        X_tr = prep.fit_transform(X_all[tr_idx])
        X_te = prep.transform(X_all[te_idx])
        w_tr = _compute_sample_weights(codes[tr_idx], sidxs[tr_idx], tdates[tr_idx], horizon)
        te_dates = tdates[te_idx]

        # Exact TB exit dates for MTM & audit (guarded to same security).
        tb_hold_te = np.where(is_comp_tb[te_idx], tb_lbl["holding_sessions"][te_idx], np.nan)
        tb_exit_dates = np.full(te_idx.size, None, dtype=object)
        for j, ti in enumerate(te_idx):
            h_v = tb_hold_te[j]
            if np.isfinite(h_v):
                p_ex = int(ti) + max(1, int(round(float(h_v))))
                if p_ex < len(tdates) and code_ids[p_ex] == code_ids[ti]:
                    tb_exit_dates[j] = tdates[p_ex]

        base_df = pd.DataFrame({
            "fold": fi,
            "signal_date": te_dates,
            "entry_date": ch_lbl["entry_date"][te_idx],
            "exit_date": ch_lbl["exit_date"][te_idx],
            "fixed_tb_exit_date": tb_exit_dates,
            "entry_open": ch_lbl["entry_open"][te_idx],
            "stock_code": codes[te_idx],
            "raw_close": rc[te_idx],
            "amount": amt[te_idx],
            "vr20_mean": vr20_m[te_idx],
            "ret_5d": ret5[te_idx],
            "range_20_prev": rng20[te_idx],
            "chandelier_ret": y_ret_all[te_idx],
            "chandelier_hold": ch_lbl["holding_sessions"][te_idx],
            "chandelier_reason": ch_lbl["exit_reason"][te_idx],
            "fixed_tb_ret": np.where(is_comp_tb[te_idx], tb_lbl["gross_return"][te_idx], np.nan),
            "fixed_tb_hold": tb_hold_te,
            "mfe": y_mfe_all[te_idx],
            "mae": y_mae_all[te_idx],
            "y_surge_20": y_s20_all[te_idx],
            "y_surge_30": y_s30_all[te_idx],
            "is_rule_g": rule_g_mask[te_idx],
        })
        oos_base_frames.append(base_df)

        fold_model_scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for b_i, bname_run in enumerate(indiv_backends):
            p_ret_te, p_s20_te, p_cr_te, imp_f = _fit_predict_heads(
                bname_run, X_tr, y_ret_all[tr_idx], y_s20_all[tr_idx], y_crash_all[tr_idx],
                w_tr, X_te, seed=seed + fi * 13 + b_i,
            )
            if prep.keep_mask is not None and prep.keep_mask.any() and len(imp_f) == int(prep.keep_mask.sum()):
                full_imp = np.zeros(len(feat_cols), dtype="float64")
                full_imp[prep.keep_mask] = imp_f
                imp_accums[bname_run] += full_imp
                imp_counts[bname_run] += 1
            a_sc = (
                _by_date_xs_zscore(p_ret_te, te_dates)
                + 0.60 * _by_date_xs_zscore(p_s20_te, te_dates)
                - 0.50 * _by_date_xs_zscore(p_cr_te, te_dates)
            )
            fold_model_scores[bname_run] = (p_ret_te, p_s20_te, p_cr_te, a_sc)
            oos_model_preds[bname_run].append(pd.DataFrame({
                "pred_chandelier_ret": p_ret_te,
                "pred_p_surge20": p_s20_te,
                "pred_p_crash15": p_cr_te,
                "ml_alpha_score": a_sc,
                "entry_route": np.where(p_cr_te >= crash_route_threshold, "等待缩量回踩确认", "T+1开盘+移动止盈"),
            }))

        if include_ensemble:
            ens_ret = np.mean([fold_model_scores[b][0] for b in indiv_backends], axis=0)
            ens_s20 = np.mean([fold_model_scores[b][1] for b in indiv_backends], axis=0)
            ens_cr = np.mean([fold_model_scores[b][2] for b in indiv_backends], axis=0)
            ens_sc = _by_date_xs_zscore(
                np.mean([fold_model_scores[b][3] for b in indiv_backends], axis=0), te_dates,
            )
            fold_model_scores["ensemble"] = (ens_ret, ens_s20, ens_cr, ens_sc)
            oos_model_preds["ensemble"].append(pd.DataFrame({
                "pred_chandelier_ret": ens_ret,
                "pred_p_surge20": ens_s20,
                "pred_p_crash15": ens_cr,
                "ml_alpha_score": ens_sc,
                "entry_route": np.where(ens_cr >= crash_route_threshold, "等待缩量回踩确认", "T+1开盘+移动止盈"),
            }))

        # Primary fold diagnostics + per-backend mean comparison columns.
        p_ret_pri, _, _, sc_pri = fold_model_scores[primary_backend]
        fold_df = base_df.copy()
        fold_df["ml_alpha_score"] = sc_pri
        fold_df_ranked = fold_df.sort_values(["signal_date", "ml_alpha_score"], ascending=[True, False])
        topk_df = fold_df_ranked.groupby("signal_date", sort=False).head(top_k_daily)
        g_sub = fold_df[fold_df["is_rule_g"]]
        base_ch = float(fold_df["chandelier_ret"].mean())
        topk_ch = float(topk_df["chandelier_ret"].mean()) if not topk_df.empty else np.nan
        topk_tb = float(np.nanmean(topk_df["fixed_tb_ret"])) if not topk_df.empty and topk_df["fixed_tb_ret"].notna().any() else np.nan
        g_tb = float(np.nanmean(g_sub["fixed_tb_ret"])) if not g_sub.empty and g_sub["fixed_tb_ret"].notna().any() else np.nan
        r_pred = pd.Series(p_ret_pri).rank(method="average")
        r_true = pd.Series(y_ret_all[te_idx]).rank(method="average")
        ic_s = r_pred.corr(r_true) if len(r_pred) >= 3 and r_pred.std() > 0 and r_true.std() > 0 else np.nan

        frow: dict[str, Any] = {
            "fold": fi,
            "backend": primary_backend,
            "train_end": str(tr_end),
            "test_start": str(te_start),
            "test_end": str(te_end),
            "train_n": int(tr_idx.size),
            "test_n": int(te_idx.size),
            "topk_n": int(len(topk_df)),
            "rank_ic_spearman": float(ic_s) if np.isfinite(ic_s) else np.nan,
            "topk_chandelier_gross_mean": topk_ch,
            "topk_fixed_tb_gross_mean": topk_tb,
            "topk_surge20_rate": float(topk_df["y_surge_20"].mean()) if not topk_df.empty else np.nan,
            "topk_surge30_rate": float(topk_df["y_surge_30"].mean()) if not topk_df.empty else np.nan,
            "pool_chandelier_gross_mean": base_ch,
            "rule_g_fixed_tb_gross_mean": g_tb,
            "excess_vs_pool_pp": (topk_ch - base_ch) if np.isfinite(topk_ch) else np.nan,
        }
        for m_name in models_to_eval:
            if m_name != primary_backend:
                f_m = base_df.copy()
                f_m["sc"] = fold_model_scores[m_name][3]
                tk_m = f_m.sort_values(["signal_date", "sc"], ascending=[True, False]).groupby("signal_date", sort=False).head(top_k_daily)
                frow[f"{m_name}_chandelier_mean"] = float(tk_m["chandelier_ret"].mean()) if not tk_m.empty else np.nan
        fold_rows.append(frow)

    # Fit final models on ALL purged labeled rows to score latest trading day consensus signals!
    latest_preds = pd.DataFrame()
    if latest_pool_idx.size > 0 and np.flatnonzero(labeled_pool).size >= 30:
        all_tr_idx = np.flatnonzero(labeled_pool)
        prep_f = _FoldPreprocessor()
        Xf_tr = prep_f.fit_transform(X_all[all_tr_idx])
        Xf_lat = prep_f.transform(X_all[latest_pool_idx])
        wf_tr = _compute_sample_weights(codes[all_tr_idx], sidxs[all_tr_idx], tdates[all_tr_idx], horizon)
        lat_models: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for b_i, bname_run in enumerate(indiv_backends):
            pl_ret, pl_s20, pl_cr, imp_lat = _fit_predict_heads(
                bname_run, Xf_tr, y_ret_all[all_tr_idx], y_s20_all[all_tr_idx], y_crash_all[all_tr_idx],
                wf_tr, Xf_lat, seed=seed + 100 + b_i,
            )
            if imp_counts[bname_run] == 0 and prep_f.keep_mask is not None and len(imp_lat) == int(prep_f.keep_mask.sum()):
                imp_accums[bname_run][prep_f.keep_mask] = imp_lat
                imp_counts[bname_run] = 1
            l_sc = _xs_zscore(pl_ret) + 0.60 * _xs_zscore(pl_s20) - 0.50 * _xs_zscore(pl_cr)
            lat_models[bname_run] = (pl_ret, pl_s20, pl_cr, l_sc)

        if include_ensemble:
            p_ret_l = np.mean([lat_models[b][0] for b in indiv_backends], axis=0)
            p_s20_l = np.mean([lat_models[b][1] for b in indiv_backends], axis=0)
            p_cr_l = np.mean([lat_models[b][2] for b in indiv_backends], axis=0)
            p_sc_l = _xs_zscore(np.mean([lat_models[b][3] for b in indiv_backends], axis=0))
        else:
            p_ret_l, p_s20_l, p_cr_l, p_sc_l = lat_models[primary_backend]

        lat_dict: dict[str, Any] = {
            "signal_date": tdates[latest_pool_idx],
            "stock_code": codes[latest_pool_idx],
            "board": panel.loc[latest_pool_idx, "board"].to_numpy() if "board" in panel.columns else "",
            "raw_close": rc[latest_pool_idx],
            "amount": amt[latest_pool_idx],
            "vr20_mean": vr20_m[latest_pool_idx],
            "ret_5d": ret5[latest_pool_idx],
            "range_20_prev": rng20[latest_pool_idx],
            "persist_amt_5d": pers5[latest_pool_idx],
            "is_rule_g": rule_g_mask[latest_pool_idx],
            "ml_backend": primary_backend,
            "pred_chandelier_ret": p_ret_l,
            "pred_p_surge20": p_s20_l,
            "pred_p_crash15": p_cr_l,
            "ml_alpha_score": p_sc_l,
            "entry_route": np.where(p_cr_l >= crash_route_threshold, "等待缩量回踩确认", "T+1开盘+移动止盈"),
        }
        top20_hits = np.zeros(latest_pool_idx.size, dtype="int32")
        for bname_run in indiv_backends:
            b_sc = lat_models[bname_run][3]
            ranks = pd.Series(b_sc).rank(ascending=False, method="min").to_numpy(dtype="int32")
            lat_dict[f"score_{bname_run}"] = b_sc
            lat_dict[f"rank_{bname_run}"] = ranks
            top20_hits += (ranks <= 20).astype("int32")
        lat_dict["models_top20_hits"] = top20_hits
        lat_dict["models_run_count"] = np.full(latest_pool_idx.size, len(indiv_backends), dtype="int32")
        latest_preds = pd.DataFrame(lat_dict).sort_values("ml_alpha_score", ascending=False).head(100).reset_index(drop=True)
        latest_preds["ml_rank"] = np.arange(1, len(latest_preds) + 1)

    oos_base = pd.concat(oos_base_frames, ignore_index=True) if oos_base_frames else pd.DataFrame()
    fold_df_out = pd.DataFrame(fold_rows)
    oos_by_model: dict[str, pd.DataFrame] = {}
    if not oos_base.empty:
        for m_name in models_to_eval:
            mp = pd.concat(oos_model_preds[m_name], ignore_index=True)
            oos_by_model[m_name] = pd.concat([oos_base.reset_index(drop=True), mp.reset_index(drop=True)], axis=1)

    comp_rows: list[dict[str, Any]] = []
    eq_curves: list[pd.DataFrame] = []
    all_audit_trades: list[dict[str, Any]] = []
    liq_rows: list[dict[str, Any]] = []
    surge_capture_by_model: dict[str, float] = {}

    if not oos_base.empty:
        min_oos_d = min(oos_base["signal_date"])
        max_exit_candidates = [d for d in oos_base["exit_date"].tolist() if d is not None and pd.notna(d)]
        max_tb_ex = [d for d in oos_base["fixed_tb_exit_date"].tolist() if d is not None and pd.notna(d)]
        max_oos_d = max(max_exit_candidates + max_tb_ex + list(oos_base["signal_date"].unique()))
        all_dates = sorted({d for d in panel["trade_date"].unique().tolist() if d is not None and min_oos_d <= d <= max_oos_d})

        mfe_p99 = float(np.nanpercentile(oos_base["mfe"].to_numpy(dtype="float64"), 99.0))
        top1_total = int((oos_base["mfe"] >= mfe_p99).sum())

        topk_by_model: dict[str, pd.DataFrame] = {}
        top10_by_model: dict[str, pd.DataFrame] = {}
        for m_name in models_to_eval:
            ranked = oos_by_model[m_name].sort_values(["signal_date", "ml_alpha_score"], ascending=[True, False])
            topk_by_model[m_name] = ranked.groupby("signal_date", sort=False).head(top_k_daily)
            top10_by_model[m_name] = ranked.groupby("signal_date", sort=False).head(max(10, top_k_daily))
            if top1_total > 0:
                surge_capture_by_model[m_name] = float((top10_by_model[m_name]["mfe"] >= mfe_p99).sum() / top1_total)

        g_oos = oos_by_model[primary_backend][oos_by_model[primary_backend]["is_rule_g"]]
        base_oos = oos_by_model[primary_backend]

        specs: list[tuple[str, str, pd.DataFrame, str, str, str | None, str | None]] = []
        pri_lbl = _backend_display_zh(primary_backend)
        specs.append(("ML_TopK_Chandelier", f"{pri_lbl} Top{top_k_daily} + 移动止盈(无封顶)", topk_by_model[primary_backend], "chandelier_ret", "chandelier_hold", "ml_alpha_score", "exit_date"))
        specs.append(("ML_TopK_FixedTB", f"{pri_lbl} Top{top_k_daily} + 固定障碍(+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%)", topk_by_model[primary_backend], "fixed_tb_ret", "fixed_tb_hold", "ml_alpha_score", "fixed_tb_exit_date"))
        if include_ensemble:
            for b_run in indiv_backends:
                b_lbl = _backend_display_zh(b_run)
                specs.append((f"{b_run}_TopK_Chandelier", f"{b_lbl} Top{top_k_daily} + 移动止盈(无封顶)", topk_by_model[b_run], "chandelier_ret", "chandelier_hold", "ml_alpha_score", "exit_date"))
                specs.append((f"{b_run}_TopK_FixedTB", f"{b_lbl} Top{top_k_daily} + 固定障碍(+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%)", topk_by_model[b_run], "fixed_tb_ret", "fixed_tb_hold", "ml_alpha_score", "fixed_tb_exit_date"))
        specs.extend([
            ("Rule_G_Chandelier", "规则 G + 移动止盈(无封顶)", g_oos, "chandelier_ret", "chandelier_hold", None, "exit_date"),
            ("Rule_G_FixedTB", f"规则 G + 固定障碍(+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%)", g_oos, "fixed_tb_ret", "fixed_tb_hold", None, "fixed_tb_exit_date"),
            ("Pool_Baseline_Chandelier", "全流动池基准 + 移动止盈", base_oos, "chandelier_ret", "chandelier_hold", None, "exit_date"),
        ])

        # Prebuild MTM close map strictly for candidate stocks picked by Top-K / Rule G.
        needed_codes: set[str] = set()
        for _, _, sub_df, _, _, _, _ in specs:
            if len(sub_df) <= 15000 and not sub_df.empty:
                needed_codes.update(sub_df["stock_code"].astype(str).unique().tolist())
        mtm_closes = _build_mtm_closes(panel, needed_codes, min_oos_d)

        for key, lbl_zh, sub_df, rc_name, hc_name, sc_name, ex_col in specs:
            use_mtm = mtm_closes if len(sub_df) <= 15000 else None
            pstats, c_df, t_list = _simulate_slot_portfolio(
                sub_df, ret_col=rc_name, hold_col=hc_name,
                all_dates=all_dates, max_slots=max_slots, score_col=sc_name,
                mtm_closes=use_mtm, entry_date_col="entry_date", exit_date_col=ex_col,
                entry_open_col="entry_open", return_trades=True,
            )
            rob = _event_robustness_stats(sub_df[rc_name]) if not sub_df.empty else _event_robustness_stats(np.array([]))
            comp_rows.append({
                "strategy": key,
                "label_zh": lbl_zh,
                "signal_n": int(len(sub_df)),
                "event_gross_mean": rob["mean"],
                "event_gross_median": rob["median"],
                "event_gross_trim1_mean": rob["trim1_mean"],
                "event_gross_trim5_mean": rob["trim5_mean"],
                "win_rate_event": rob["win_rate"],
                "p10_gross_ret": rob["p10"],
                "p90_gross_ret": rob["p90"],
                "max_single_trade_ret": rob["max"],
                "min_single_trade_ret": rob["min"],
                "surge_20_rate": float(sub_df["y_surge_20"].mean()) if not sub_df.empty else np.nan,
                "surge_30_rate": float(sub_df["y_surge_30"].mean()) if not sub_df.empty else np.nan,
                "portfolio_trades": pstats["trades"],
                "portfolio_total_gross_ret": pstats["total_gross_ret"],
                "portfolio_cagr_gross": pstats["cagr_gross"],
                "portfolio_max_dd": pstats["max_dd"],
                "portfolio_sharpe_approx": pstats["sharpe_approx"],
                "portfolio_win_rate": pstats["win_rate"],
                "mtm_applied": bool(use_mtm is not None),
            })
            if not c_df.empty:
                c_df = c_df.copy()
                c_df["strategy"] = key
                eq_curves.append(c_df)
            if key != "Pool_Baseline_Chandelier":
                for t_rec in t_list:
                    t_rec["strategy"] = key
                    all_audit_trades.append(t_rec)

        # Liquidity tier robustness diagnostics (1M / 3M / 10M HKD daily turnover floors).
        for tier_lbl, floor_hkd in LIQUIDITY_TIER_FLOORS:
            for m_name in models_to_eval:
                m_sub = oos_by_model[m_name]
                m_sub = m_sub[m_sub["amount"] >= floor_hkd]
                tk_sub = m_sub.sort_values(["signal_date", "ml_alpha_score"], ascending=[True, False]).groupby("signal_date", sort=False).head(top_k_daily)
                rob_c = _event_robustness_stats(tk_sub["chandelier_ret"]) if not tk_sub.empty else _event_robustness_stats(np.array([]))
                rob_t = _event_robustness_stats(tk_sub["fixed_tb_ret"]) if not tk_sub.empty else _event_robustness_stats(np.array([]))
                liq_rows.append({
                    "liquidity_tier": tier_lbl,
                    "min_amount_hkd": float(floor_hkd),
                    "model": m_name,
                    "model_zh": _backend_display_zh(m_name),
                    "signal_n": int(len(tk_sub)),
                    "chandelier_mean": rob_c["mean"],
                    "chandelier_median": rob_c["median"],
                    "chandelier_trim1_mean": rob_c["trim1_mean"],
                    "fixed_tb_mean": rob_t["mean"],
                    "surge_20_rate": float(tk_sub["y_surge_20"].mean()) if not tk_sub.empty else np.nan,
                    "surge_30_rate": float(tk_sub["y_surge_30"].mean()) if not tk_sub.empty else np.nan,
                })
            g_sub = g_oos[g_oos["amount"] >= floor_hkd]
            rob_gc = _event_robustness_stats(g_sub["chandelier_ret"]) if not g_sub.empty else _event_robustness_stats(np.array([]))
            rob_gt = _event_robustness_stats(g_sub["fixed_tb_ret"]) if not g_sub.empty else _event_robustness_stats(np.array([]))
            liq_rows.append({
                "liquidity_tier": tier_lbl,
                "min_amount_hkd": float(floor_hkd),
                "model": "rule_g",
                "model_zh": "规则 G",
                "signal_n": int(len(g_sub)),
                "chandelier_mean": rob_gc["mean"],
                "chandelier_median": rob_gc["median"],
                "chandelier_trim1_mean": rob_gc["trim1_mean"],
                "fixed_tb_mean": rob_gt["mean"],
                "surge_20_rate": float(g_sub["y_surge_20"].mean()) if not g_sub.empty else np.nan,
                "surge_30_rate": float(g_sub["y_surge_30"].mean()) if not g_sub.empty else np.nan,
            })

    comp_df = pd.DataFrame(comp_rows)
    eq_df = pd.concat(eq_curves, ignore_index=True) if eq_curves else pd.DataFrame(columns=["trade_date", "equity", "active_slots", "strategy"])
    trades_df = pd.DataFrame(all_audit_trades)
    if not trades_df.empty:
        trades_df = trades_df.sort_values(["strategy", "portfolio_pnl_contrib"], ascending=[True, False]).reset_index(drop=True)
    liq_df = pd.DataFrame(liq_rows)

    # Feature importance averaged across individual models, separating market_regime vs cross_sectional.
    imp_avg = np.zeros(len(feat_cols), dtype="float64")
    imp_models = 0
    for b_run in indiv_backends:
        if imp_counts[b_run] > 0:
            imp_avg += imp_accums[b_run] / float(imp_counts[b_run])
            imp_models += 1
    if imp_models > 0:
        imp_avg = imp_avg / float(imp_models)
    is_xs = np.array([c not in MARKET_REGIME_FEATURES for c in feat_cols], dtype=bool)
    xs_sum = float(imp_avg[is_xs].sum()) if is_xs.any() else 0.0
    xs_norm = np.where(is_xs, imp_avg / max(xs_sum, 1e-12), 0.0) if xs_sum > 0 else np.zeros(len(feat_cols), dtype="float64")
    imp_df = pd.DataFrame({
        "feature": feat_cols,
        "label_zh": [ML_FEATURE_LABELS_ZH.get(c, c) for c in feat_cols],
        "feature_scope": ["cross_sectional" if x else "market_regime" for x in is_xs],
        "importance": imp_avg,
        "xs_importance": xs_norm,
    }).sort_values(["feature_scope", "importance"], ascending=[True, False]).reset_index(drop=True)

    _atomic_write_csv(comp_df, out_dir / "ml_model_comparison.csv")
    _atomic_write_csv(fold_df_out, out_dir / "ml_fold_metrics.csv")
    _atomic_write_csv(imp_df, out_dir / "ml_feature_importance.csv")
    _atomic_write_csv(latest_preds, out_dir / "ml_latest_signals.csv")
    _atomic_write_csv(eq_df, out_dir / "ml_equity_curve.csv")
    _atomic_write_csv(trades_df, out_dir / "ml_oos_trades.csv")
    _atomic_write_csv(liq_df, out_dir / "ml_liquidity_tiers.csv")

    elapsed = round(time.perf_counter() - t0, 2)
    ch_row = comp_df[comp_df["strategy"] == "ML_TopK_Chandelier"]
    tb_row = comp_df[comp_df["strategy"] == "ML_TopK_FixedTB"]
    g_row = comp_df[comp_df["strategy"] == "Rule_G_FixedTB"]
    pri_capture = surge_capture_by_model.get(primary_backend, np.nan)

    summary: dict[str, Any] = {
        "schema_version": ML_SCHEMA_VERSION,
        "dataset_version": bname,
        "policy_version": policy_ver,
        "code_commit": _current_git_commit(),
        "backend": primary_backend,
        "requested_backend": str(backend),
        "models_run": indiv_backends,
        "ensemble_included": bool(include_ensemble),
        "unavailable_backends": unavailable_errs,
        "mtm_mode": "daily_close_tr_verified",
        "feature_count": int(len(feat_cols)),
        "horizon": int(horizon),
        "initial_sl": float(initial_sl),
        "ratchet_arm": float(ratchet_arm),
        "ratchet_lock": float(ratchet_lock),
        "trail_arm": float(trail_arm),
        "trail_pct": float(trail_pct),
        "fixed_pt": float(fixed_pt),
        "fixed_sl": float(fixed_sl),
        "top_k_daily": int(top_k_daily),
        "max_slots": int(max_slots),
        "crash_route_threshold": float(crash_route_threshold),
        "n_folds_evaluated": int(len(fold_df_out)),
        "oos_signal_count": int(len(oos_base)),
        "oos_audit_trade_count": int(len(trades_df)),
        "latest_signal_date": str(latest_date) if latest_date is not None else "",
        "latest_scored_count": int(len(latest_preds)),
        "top1pct_surge_capture_rate": None if not np.isfinite(pri_capture) else round(float(pri_capture), 5),
        "surge_capture_by_model": {k: round(float(v), 5) for k, v in surge_capture_by_model.items() if np.isfinite(v)},
        "ml_chandelier_event_gross": None if ch_row.empty or not np.isfinite(ch_row.iloc[0]["event_gross_mean"]) else float(ch_row.iloc[0]["event_gross_mean"]),
        "ml_chandelier_trim1_gross": None if ch_row.empty or not np.isfinite(ch_row.iloc[0]["event_gross_trim1_mean"]) else float(ch_row.iloc[0]["event_gross_trim1_mean"]),
        "ml_fixed_tb_event_gross": None if tb_row.empty or not np.isfinite(tb_row.iloc[0]["event_gross_mean"]) else float(tb_row.iloc[0]["event_gross_mean"]),
        "rule_g_fixed_tb_event_gross": None if g_row.empty or not np.isfinite(g_row.iloc[0]["event_gross_mean"]) else float(g_row.iloc[0]["event_gross_mean"]),
        "mean_rank_ic": None if fold_df_out.empty or not fold_df_out["rank_ic_spearman"].notna().any() else float(fold_df_out["rank_ic_spearman"].mean()),
        "elapsed_seconds": elapsed,
        "cost_model": "gross_only_zero_cost_mandate",
    }
    _atomic_write_text(out_dir / "ml_alpha_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))

    def _fp(v: Any, signed: bool = False) -> str:
        if v is None or pd.isna(v) or not np.isfinite(float(v)):
            return "—"
        return f"{float(v) * 100:+.2f}%" if signed else f"{float(v) * 100:.2f}%"

    ic_str = f"{summary['mean_rank_ic']:.4f}" if summary["mean_rank_ic"] is not None else "—"
    models_str = " + ".join(indiv_backends) + (" → ensemble" if include_ensemble else "")
    md = [
        f"# AI 多头暴涨预测 v2 与全模型融合审计报告（`{primary_backend}`）",
        "",
        f"- 数据包：`{bname}` (`{policy_ver}` / `{summary['code_commit']}`) | 耗时：**{elapsed}s** | 实际运行模型：**{models_str}**",
        "- 净值口径：**逐日盯市（MTM, `tr_close / entry_open`）** | 收益口径：**纯毛收益（忽略交易成本，聚焦暴涨捕获）**",
        f"- 退出机制：初止损 `{initial_sl*100:.0f}%` → 浮盈 `+{ratchet_arm*100:.0f}%` 锁 `+{ratchet_lock*100:.0f}%` → 浮盈 `+{trail_arm*100:.0f}%` 启动前一日高点回撤 `{trail_pct*100:.0f}%` 无封顶吊灯止盈（零盘中前视）",
        f"- 样本外折数：**{len(fold_df_out)}** | 主模型 Rank IC：**{ic_str}** | 全市场 Top-1% 暴涨捕获率：**{_fp(summary['top1pct_surge_capture_rate'])}**",
        "",
        "## 1. 全模型与退出机制样本外对比（含剔 1% 极值稳健毛均）",
        "",
        "| 策略 | 信号数 | 单笔毛均 | 剔1%极值 | 单笔中位 | 冲+20%率 | 冲+30%率 | 交易数 | 累计毛利 | 年化毛利 | MTM回撤 | Sharpe |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in comp_df.iterrows():
        md.append(
            f"| {r['label_zh']} | {int(r['signal_n'])} | {_fp(r['event_gross_mean'], True)} "
            f"| {_fp(r['event_gross_trim1_mean'], True)} | {_fp(r['event_gross_median'], True)} "
            f"| {_fp(r['surge_20_rate'])} | {_fp(r['surge_30_rate'])} "
            f"| {int(r['portfolio_trades'])} | {_fp(r['portfolio_total_gross_ret'], True)} "
            f"| {_fp(r['portfolio_cagr_gross'], True)} | {_fp(r['portfolio_max_dd'], True)} "
            f"| {float(r['portfolio_sharpe_approx']):.2f} |"
        )
    if not liq_df.empty:
        md.extend(["", "## 2. 流动性分层稳健性（100万 / 300万 / 1000万 HKD）", "", "| 门槛 | 模型 | 信号数 | 移动止盈毛均 | 剔1%极值 | 固定障碍毛均 | 冲+30%率 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for _, r in liq_df.iterrows():
            md.append(
                f"| `{r['liquidity_tier']}` | {r['model_zh']} | {int(r['signal_n'])} "
                f"| {_fp(r['chandelier_mean'], True)} | {_fp(r['chandelier_trim1_mean'], True)} "
                f"| {_fp(r['fixed_tb_mean'], True)} | {_fp(r['surge_30_rate'])} |"
            )
    if not trades_df.empty:
        pri_tr = trades_df[trades_df["strategy"] == "ML_TopK_Chandelier"]
        if not pri_tr.empty:
            md.extend(["", "## 3. 主模型前 10 大暴涨审计交易（核验真妖股 vs 异常）", "", "| 代码 | 信号日 | 退出日 | 成交额(HKD) | 退出原因 | 单笔毛利 | 贡献仓位 |", "| --- | --- | --- | ---: | --- | ---: | ---: |"])
            for _, r in pri_tr.nlargest(10, "gross_return").iterrows():
                amt_v = float(r["amount"]) if pd.notna(r["amount"]) else 0.0
                md.append(
                    f"| `{r['stock_code']}` | {r['signal_date']} | {r['exit_date']} "
                    f"| {amt_v/1e4:.0f}万 | `{r['exit_reason']}` | {_fp(r['gross_return'], True)} | {_fp(r['portfolio_pnl_contrib'], True)} |"
                )
            md.extend(["", "## 4. 主模型前 5 大亏损审计交易", "", "| 代码 | 信号日 | 退出日 | 成交额(HKD) | 退出原因 | 单笔毛利 | 贡献仓位 |", "| --- | --- | --- | ---: | --- | ---: | ---: |"])
            for _, r in pri_tr.nsmallest(5, "gross_return").iterrows():
                amt_v = float(r["amount"]) if pd.notna(r["amount"]) else 0.0
                md.append(
                    f"| `{r['stock_code']}` | {r['signal_date']} | {r['exit_date']} "
                    f"| {amt_v/1e4:.0f}万 | `{r['exit_reason']}` | {_fp(r['gross_return'], True)} | {_fp(r['portfolio_pnl_contrib'], True)} |"
                )
    xs_imp = imp_df[imp_df["feature_scope"] == "cross_sectional"].sort_values("xs_importance", ascending=False)
    md.extend(["", "## 5. 前 12 横截面选股特征（已剥离全市场择时因子）", "", "| 特征 | 中文含义 | 选股归一化权重 |", "| --- | --- | ---: |"])
    for _, r in xs_imp.head(12).iterrows():
        md.append(f"| `{r['feature']}` | {r['label_zh']} | {float(r['xs_importance']) * 100:.2f}% |")
    if unavailable_errs:
        md.extend(["", "## 6. 未启用的可选后端", ""])
        for bn, err_txt in unavailable_errs.items():
            md.append(f"- `{bn}`: {err_txt}")
    _atomic_write_text(out_dir / "ml_alpha_report.md", "\n".join(md) + "\n")

    return {
        "output_dir": str(out_dir),
        "summary": summary,
        "report_md": str(out_dir / "ml_alpha_report.md"),
        "latest_signals_csv": str(out_dir / "ml_latest_signals.csv"),
        "oos_trades_csv": str(out_dir / "ml_oos_trades.csv"),
        "liquidity_tiers_csv": str(out_dir / "ml_liquidity_tiers.csv"),
    }

