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

from ..progress import ProgressBar
from .exits import bar_is_valid_ohlcv, simulate_ratchet_chandelier_path
from .monte_carlo import _current_git_commit
from .surge_study import (
    STATUS_COMPLETE,
    STATUS_INCOMPLETE,
    build_unified_surge_features,
    compute_causal_market_regime,
    compute_vectorized_triple_barrier_and_speed,
    validate_bundle_dir,
)

LOG = logging.getLogger(__name__)

ML_SCHEMA_VERSION = "ml_alpha_v4_1_parity_audited"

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
        os.chmod(tmp_name, 0o644)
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
        os.chmod(tmp_name, 0o644)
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
    max_entry_session_gap: int = 1,
    price_prefix: str = "tr_",
) -> dict[str, np.ndarray]:
    """Daily-OHLC-honest Ratchet + Uncapped Chandelier trailing exit labels (v4.1 shared kernel).

    Delegates path simulation directly to :func:`hkrocket.research.exits.simulate_ratchet_chandelier_path`
    so backtesting and forward paper tracking share ONE identical execution state machine.
    """
    n = len(panel)
    out_ret = np.full(n, np.nan, dtype="float64")
    out_mfe_exit = np.full(n, np.nan, dtype="float64")
    out_mae_exit = np.full(n, np.nan, dtype="float64")
    out_mfe_full = np.full(n, np.nan, dtype="float64")
    out_mae_full = np.full(n, np.nan, dtype="float64")
    out_hold = np.full(n, np.nan, dtype="float64")
    out_reason = np.full(n, "incomplete", dtype=object)
    out_status = np.full(n, "insufficient_future_window", dtype=object)
    out_full_status = np.full(n, "insufficient_future_window", dtype=object)
    out_full_ok = np.zeros(n, dtype=bool)
    out_delayed_excl = np.zeros(n, dtype=bool)
    out_end_date = np.full(n, None, dtype=object)
    out_full_end_date = np.full(n, None, dtype=object)
    out_entry_date = np.full(n, None, dtype=object)
    out_exit_date = np.full(n, None, dtype=object)
    out_entry_open = np.full(n, np.nan, dtype="float64")
    out_exit_price = np.full(n, np.nan, dtype="float64")
    out_hit_20 = np.zeros(n, dtype=bool)
    out_hit_30 = np.zeros(n, dtype=bool)
    out_crash_15 = np.zeros(n, dtype=bool)
    out_ret_halt = np.full(n, np.nan, dtype="float64")
    out_halt_status = np.full(n, "not_applicable", dtype=object)

    def _pack() -> dict[str, np.ndarray]:
        return {
            "gross_return": out_ret,
            "mfe_until_exit": out_mfe_exit,
            "mae_until_exit": out_mae_exit,
            "mfe_full_horizon": out_mfe_full,
            "mae_full_horizon": out_mae_full,
            "mfe": out_mfe_full,
            "mae": out_mae_full,
            "holding_sessions": out_hold,
            "exit_reason": out_reason,
            "label_status": out_status,
            "full_window_complete": out_full_ok,
            "full_window_status": out_full_status,
            "delayed_resume_excluded": out_delayed_excl,
            "window_end_date": out_end_date,
            "full_window_end_date": out_full_end_date,
            "entry_date": out_entry_date,
            "exit_date": out_exit_date,
            "entry_open": out_entry_open,
            "exit_price": out_exit_price,
            "y_surge_20": out_hit_20,
            "y_surge_30": out_hit_30,
            "y_crash_15": out_crash_15,
            "gross_return_halt_resume": out_ret_halt,
            "halt_resume_status": out_halt_status,
        }

    if n == 0 or horizon <= 0:
        return _pack()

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

    # Precompute exclusive end index per contiguous stock block for O(1) window slicing.
    stock_end = np.empty(n, dtype="int64")
    cur_end = n
    for p_i in range(n - 1, -1, -1):
        if p_i + 1 < n and code_id[p_i + 1] != code_id[p_i]:
            cur_end = p_i + 1
        stock_end[p_i] = cur_end

    e_pos = np.arange(n, dtype="int64") + 1
    in_b_e = e_pos < n
    safe_e = np.where(in_b_e, e_pos, 0)
    same_e = in_b_e & (code_id[safe_e] == code_id)
    e_sidx = np.where(same_e, sidx[safe_e], -1)
    gap_e = np.where(same_e, e_sidx - sidx, -1)
    e_open = np.where(same_e, opens[safe_e], np.nan)
    entry_bar_ok = bar_valid[safe_e] & np.isfinite(e_open) & (e_open > 0.0)

    delayed_mask = same_e & (gap_e > max_entry_session_gap) & (gap_e <= 5) & entry_bar_ok
    out_delayed_excl[delayed_mask] = True
    out_status[delayed_mask] = "delayed_resume_excluded"
    out_full_status[delayed_mask] = "delayed_resume_excluded"

    bad_entry_mask = same_e & (gap_e >= 1) & (gap_e <= max_entry_session_gap) & (~entry_bar_ok)
    out_status[bad_entry_mask] = "entry_not_tradable_or_invalid"
    out_full_status[bad_entry_mask] = "entry_not_tradable_or_invalid"

    gap_entry_mask = same_e & (gap_e > 5)
    out_status[gap_entry_mask] = "suspended_or_gap_window"
    out_full_status[gap_entry_mask] = "gap_before_exit"

    entry_ok = same_e & (gap_e >= 1) & (gap_e <= max_entry_session_gap) & entry_bar_ok
    valid_idx = np.flatnonzero(entry_ok)
    if valid_idx.size == 0:
        return _pack()

    h_int = int(horizon)
    sidx_l = sidx.tolist()
    tdates_l = tdates.tolist()
    opens_l = opens.tolist()
    highs_l = highs.tolist()
    lows_l = lows.tolist()
    closes_l = closes.tolist()
    vols_l = vols.tolist()
    stock_end_l = stock_end.tolist()
    for row_i in valid_idx.tolist():
        st_i = row_i + 1
        en_i = stock_end_l[row_i]
        if en_i > st_i + h_int:
            en_i = st_i + h_int
        eo_i = opens_l[st_i]
        es_i = sidx_l[st_i]
        if not bar_is_valid_ohlcv(eo_i, highs_l[st_i], lows_l[st_i], closes_l[st_i], vols_l[st_i]):
            out_status[row_i] = "entry_not_tradable_or_invalid"
            out_full_status[row_i] = "entry_not_tradable_or_invalid"
            continue
        p_res = simulate_ratchet_chandelier_path(
            entry_open=eo_i,
            entry_sidx=es_i,
            horizon=h_int,
            w_sidx=sidx_l,
            w_dates=tdates_l,
            w_o=opens_l,
            w_h=highs_l,
            w_l=lows_l,
            w_c=closes_l,
            w_v=vols_l,
            start_idx=st_i,
            end_idx=en_i,
            max_data_sidx=None,
            initial_sl=initial_sl,
            ratchet_arm=ratchet_arm,
            ratchet_lock=ratchet_lock,
            trail_arm=trail_arm,
            trail_pct=trail_pct,
            forward_open_mode=False,
        )
        out_entry_date[row_i] = tdates_l[st_i]
        out_entry_open[row_i] = eo_i
        out_status[row_i] = p_res["label_status"]
        out_full_status[row_i] = p_res["full_window_status"]
        out_full_ok[row_i] = bool(p_res["full_window_complete"])
        out_reason[row_i] = p_res["exit_reason"]
        if p_res["resolved"]:
            out_ret[row_i] = p_res["gross_return"]
            out_exit_price[row_i] = p_res["exit_price"]
            out_hold[row_i] = p_res["holding_sessions"]
            out_exit_date[row_i] = p_res["exit_date"]
            out_mfe_exit[row_i] = p_res["mfe_until_exit"]
            out_mae_exit[row_i] = p_res["mae_until_exit"]
            if p_res["full_window_complete"]:
                out_mfe_full[row_i] = p_res["mfe_full_horizon"]
                out_mae_full[row_i] = p_res["mae_full_horizon"]
                out_hit_20[row_i] = bool(p_res["hit_20_full"])
                out_hit_30[row_i] = bool(p_res["hit_30_full"])
                out_crash_15[row_i] = bool(p_res["crash_15_full"])
                f_end = sidx_to_date.get(es_i + h_int - 1, p_res["exit_date"])
                out_full_end_date[row_i] = f_end
                out_end_date[row_i] = f_end
            else:
                out_end_date[row_i] = p_res["exit_date"]
            out_ret_halt[row_i] = p_res["gross_return"]
            out_halt_status[row_i] = "clean_exit"

    # Separate diagnostic: halt-resume open-price sensitivity for pre-exit suspensions/gaps.
    pre_gap_idx = valid_idx[out_status[valid_idx] == "suspended_or_gap_window"]
    max_scan = h_int + 30
    for row_i in pre_gap_idx.tolist():
        cid_j = int(code_id[row_i])
        eo_j = float(opens[row_i + 1])
        prev_s = int(sidx[row_i + 1])
        saw_gap = False
        resumed = False
        lim = min(n, row_i + max_scan + 2)
        for p in range(row_i + 2, lim):
            if int(code_id[p]) != cid_j:
                break
            cur_s = int(sidx[p])
            if (cur_s - prev_s) > 1 or (not bar_valid[p]):
                saw_gap = True
                prev_s = cur_s
                continue
            prev_s = cur_s
            if saw_gap and np.isfinite(opens[p]) and opens[p] > 0.0:
                out_ret_halt[row_i] = float(opens[p] / eo_j - 1.0)
                out_halt_status[row_i] = "resumed_open_exit"
                resumed = True
                break
        if not resumed:
            out_halt_status[row_i] = "still_halted_unobserved"
    return _pack()


def _enrich_ml_features(
    panel: pd.DataFrame,
    regime_daily: pd.DataFrame,
    *,
    strict_feature_schema: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str]]:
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
    missing = [c for c in ALLOWED_ML_FEATURES if c not in df.columns]
    if missing:
        msg = f"ML feature schema missing {len(missing)}/{len(ALLOWED_ML_FEATURES)} column(s): {missing[:10]}"
        if strict_feature_schema:
            raise ValueError(msg)
        LOG.warning("%s", msg)
    validated = validate_feature_allowlist(present)
    return df, validated, missing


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


def _spearman_corr_fast(a: np.ndarray, b: np.ndarray) -> float:
    """Pure-pandas/NumPy tie-safe Spearman rank correlation."""
    av = np.asarray(a, dtype="float64")
    bv = np.asarray(b, dtype="float64")
    ok = np.isfinite(av) & np.isfinite(bv)
    if int(ok.sum()) < 3:
        return float("nan")
    s_a = pd.Series(av[ok]).rank(method="average")
    s_b = pd.Series(bv[ok]).rank(method="average")
    if float(s_a.std()) <= 1e-12 or float(s_b.std()) <= 1e-12:
        return float("nan")
    val = float(s_a.corr(s_b))
    return val if np.isfinite(val) else float("nan")


def _mean_daily_spearman(
    preds: np.ndarray,
    truths: np.ndarray,
    date_groups: list[np.ndarray],
) -> float:
    ics: list[float] = []
    for idxs in date_groups:
        ic = _spearman_corr_fast(preds[idxs], truths[idxs])
        if np.isfinite(ic):
            ics.append(ic)
    return float(np.mean(ics)) if ics else float("nan")


def _permutation_importance_spearman(
    predict_fn: Any,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    eval_dates: np.ndarray | None = None,
    regime_mask: np.ndarray | None = None,
    seed: int = 42,
    max_rows: int = 12000,
    min_stocks_per_day: int = 10,
) -> np.ndarray:
    """Unified OOS permutation importance (within-date daily XS Rank IC drop when dates given)."""
    n, n_f = X_eval.shape
    if n < 20 or n_f == 0:
        return np.zeros(n_f, dtype="float64")
    rng = np.random.default_rng(seed)
    ok_y = np.isfinite(np.asarray(y_eval, dtype="float64"))
    idx_all = np.flatnonzero(ok_y)
    if idx_all.size < 20:
        return np.zeros(n_f, dtype="float64")
    if idx_all.size > max_rows:
        idx_sub = np.sort(rng.choice(idx_all, size=max_rows, replace=False))
    else:
        idx_sub = idx_all
    Xs = X_eval[idx_sub].copy()
    ys = np.asarray(y_eval[idx_sub], dtype="float64")

    # Build within-date groups if dates are supplied so cross-sectional features are permuted strictly inside each day.
    date_groups: list[np.ndarray] = []
    if eval_dates is not None:
        ds = eval_dates[idx_sub]
        gmap: dict[Any, list[int]] = {}
        for i, d in enumerate(ds):
            if d is not None:
                gmap.setdefault(d, []).append(i)
        date_groups = [
            np.asarray(v, dtype="int64")
            for k in sorted(gmap.keys())
            if len((v := gmap[k])) >= min_stocks_per_day
        ]

    use_daily = len(date_groups) >= 3
    base_pred = np.asarray(predict_fn(Xs), dtype="float64")
    base_ic = _mean_daily_spearman(base_pred, ys, date_groups) if use_daily else _spearman_corr_fast(base_pred, ys)
    base_pooled = _spearman_corr_fast(base_pred, ys)
    if not np.isfinite(base_ic) and not np.isfinite(base_pooled):
        return np.zeros(n_f, dtype="float64")

    drops = np.zeros(n_f, dtype="float64")
    for j in range(n_f):
        orig = Xs[:, j].copy()
        is_reg = bool(regime_mask[j]) if (regime_mask is not None and j < len(regime_mask)) else False
        if use_daily and not is_reg:
            perm_col = orig.copy()
            for g in date_groups:
                perm_col[g] = orig[rng.permutation(g)]
            Xs[:, j] = perm_col
            p_perm = np.asarray(predict_fn(Xs), dtype="float64")
            ic_perm = _mean_daily_spearman(p_perm, ys, date_groups)
            if np.isfinite(base_ic) and np.isfinite(ic_perm):
                drops[j] = max(0.0, base_ic - ic_perm)
        else:
            # Market-regime features are constant within a day -> permute across date blocks and measure pooled IC drop.
            if use_daily:
                n_g = len(date_groups)
                perm_order = rng.permutation(n_g)
                perm_col = orig.copy()
                for dst_i, src_i in enumerate(perm_order.tolist()):
                    val = orig[date_groups[src_i][0]]
                    perm_col[date_groups[dst_i]] = val
                Xs[:, j] = perm_col
            else:
                Xs[:, j] = orig[rng.permutation(len(orig))]
            p_perm = np.asarray(predict_fn(Xs), dtype="float64")
            ic_perm = _spearman_corr_fast(p_perm, ys)
            if np.isfinite(base_pooled) and np.isfinite(ic_perm):
                drops[j] = max(0.0, base_pooled - ic_perm)
        Xs[:, j] = orig
    s_tot = float(drops.sum())
    if s_tot > 1e-12:
        return drops / s_tot
    return np.zeros(n_f, dtype="float64")


def _mbb_mean_ci95(arr: np.ndarray, block_len: int, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    n_d = arr.size
    if n_d < max(10, 2 * block_len):
        return (float("nan"), float("nan"))
    n_full, rem = divmod(n_d, block_len)
    max_start = n_d - block_len
    boot = np.empty(n_boot, dtype="float64")
    for b in range(n_boot):
        pieces: list[np.ndarray] = []
        for _ in range(n_full):
            st = int(rng.integers(0, max_start + 1))
            pieces.append(arr[st : st + block_len])
        if rem > 0:
            st = int(rng.integers(0, n_d - rem + 1))
            pieces.append(arr[st : st + rem])
        boot[b] = float(np.concatenate(pieces).mean())
    return (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


def _compute_daily_rank_ic_stats(
    preds: np.ndarray,
    truths: np.ndarray,
    signal_dates: np.ndarray,
    *,
    min_stocks_per_day: int = 10,
    block_len: int = 30,
    block_lengths: tuple[int, ...] = (5, 10, 20, 30),
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute true daily cross-sectional Spearman Rank IC + multi-block bootstrap 95% CIs."""
    p_arr = np.asarray(preds, dtype="float64")
    y_arr = np.asarray(truths, dtype="float64")
    pooled = _spearman_corr_fast(p_arr, y_arr)
    groups: dict[Any, list[int]] = {}
    for i, d in enumerate(signal_dates):
        if d is not None:
            groups.setdefault(d, []).append(i)
    daily_ics: list[float] = []
    for d in sorted(groups.keys()):
        idxs = np.asarray(groups[d], dtype="int64")
        if idxs.size < min_stocks_per_day:
            continue
        ic = _spearman_corr_fast(p_arr[idxs], y_arr[idxs])
        if np.isfinite(ic):
            daily_ics.append(ic)
    if not daily_ics:
        return {
            "daily_ic_mean": np.nan,
            "daily_ic_median": np.nan,
            "daily_ic_pos_rate": np.nan,
            "daily_ic_days_n": 0.0,
            "daily_ic_ci95_lo": np.nan,
            "daily_ic_ci95_hi": np.nan,
            "daily_ic_block_len_primary": int(block_len),
            "ci95_by_block": {},
            "pooled_spearman": pooled,
        }
    arr = np.asarray(daily_ics, dtype="float64")
    ci_by_block: dict[str, list[float | None]] = {}
    for bl in block_lengths:
        lo_b, hi_b = _mbb_mean_ci95(arr, int(bl), n_boot, np.random.default_rng(seed + int(bl)))
        ci_by_block[str(int(bl))] = [
            round(lo_b, 5) if np.isfinite(lo_b) else None,
            round(hi_b, 5) if np.isfinite(hi_b) else None,
        ]
    # Primary conservative CI uses block_len=30 (falls back cleanly only when series too short).
    ci_lo, ci_hi = _mbb_mean_ci95(arr, int(block_len), n_boot, np.random.default_rng(seed + int(block_len)))
    eff_bl = int(block_len)
    if not np.isfinite(ci_lo):
        for fb in sorted(block_lengths, reverse=True):
            lo_b, hi_b = _mbb_mean_ci95(arr, int(fb), n_boot, np.random.default_rng(seed + int(fb)))
            if np.isfinite(lo_b):
                ci_lo, ci_hi, eff_bl = lo_b, hi_b, int(fb)
                break
    return {
        "daily_ic_mean": float(arr.mean()),
        "daily_ic_median": float(np.median(arr)),
        "daily_ic_pos_rate": float((arr > 0.0).mean()),
        "daily_ic_days_n": float(arr.size),
        "daily_ic_ci95_lo": ci_lo,
        "daily_ic_ci95_hi": ci_hi,
        "daily_ic_block_len_primary": eff_bl,
        "ci95_by_block": ci_by_block,
        "pooled_spearman": pooled,
    }


def _binary_calibration_stats(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    *,
    threshold: float = 0.45,
) -> dict[str, float | int | None]:
    """Compute Brier score, skill score vs base rate, and route threshold actual hit rates."""
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(p_pred, dtype="float64")
    ok = np.isfinite(y) & np.isfinite(p)
    if int(ok.sum()) < 10:
        return {
            "n": 0, "base_rate": None, "brier": None, "brier_baseline": None,
            "brier_skill_score": None, "n_high": 0, "actual_rate_high": None,
            "n_low": 0, "actual_rate_low": None,
        }
    y = y[ok]
    p = np.clip(p[ok], 0.0, 1.0)
    base_rate = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    brier_base = base_rate * (1.0 - base_rate)
    bss = (1.0 - brier / brier_base) if brier_base > 1e-12 else None
    hi = p >= threshold
    lo = ~hi
    return {
        "n": int(y.size),
        "base_rate": round(base_rate, 5),
        "brier": round(brier, 5),
        "brier_baseline": round(brier_base, 5),
        "brier_skill_score": round(float(bss), 5) if bss is not None else None,
        "n_high": int(hi.sum()),
        "actual_rate_high": round(float(y[hi].mean()), 5) if hi.any() else None,
        "n_low": int(lo.sum()),
        "actual_rate_low": round(float(y[lo].mean()), 5) if lo.any() else None,
    }


def _fit_predict_heads(
    backend: str,
    X_tr: np.ndarray,
    y_ret_tr: np.ndarray,
    y_surge_tr: np.ndarray,
    y_crash_tr: np.ndarray,
    w_tr: np.ndarray,
    X_eval: np.ndarray,
    seed: int = 42,
    *,
    cls_mask_tr: np.ndarray | None = None,
    y_ret_eval: np.ndarray | None = None,
    eval_dates: np.ndarray | None = None,
    regime_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 3 heads (ret regressor, surge classifier, crash classifier) + within-date OOS importance.

    Strict missing-label guard: when ``cls_mask_tr`` is supplied, classifiers NEVER fall back to
    incomplete/unknown rows:
    - ``n_complete == 0`` -> return ``NaN`` probabilities (disabled head).
    - ``1 <= n_complete < 30`` -> return constant prior from complete rows only.
    - ``n_complete >= 30`` -> train classifier strictly on complete rows.
    """
    n_f = X_tr.shape[1]
    n_ev = len(X_eval)
    if cls_mask_tr is not None:
        n_cls = int(np.sum(cls_mask_tr))
        if n_cls == 0:
            cls_mode = "disabled"
            Xc = ys_c = yc_c = wc = None
        elif n_cls < 30:
            cls_mode = "prior_only"
            Xc = X_tr[cls_mask_tr]
            ys_c = y_surge_tr[cls_mask_tr]
            yc_c = y_crash_tr[cls_mask_tr]
            wc = w_tr[cls_mask_tr]
        else:
            cls_mode = "fit"
            Xc = X_tr[cls_mask_tr]
            ys_c = y_surge_tr[cls_mask_tr]
            yc_c = y_crash_tr[cls_mask_tr]
            wc = w_tr[cls_mask_tr]
    else:
        cls_mode = "fit" if len(X_tr) >= 30 else ("prior_only" if len(X_tr) > 0 else "disabled")
        Xc, ys_c, yc_c, wc = X_tr, y_surge_tr, y_crash_tr, w_tr

    def _cls_fallback() -> tuple[np.ndarray, np.ndarray]:
        if cls_mode == "disabled":
            return np.full(n_ev, np.nan, dtype="float64"), np.full(n_ev, np.nan, dtype="float64")
        return np.full(n_ev, float(ys_c.mean()), dtype="float64"), np.full(n_ev, float(yc_c.mean()), dtype="float64")

    if backend == "lightgbm":
        import lightgbm as lgb

        reg = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.04, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1,
        )
        reg.fit(X_tr, y_ret_tr, sample_weight=w_tr)
        p_ret = reg.predict(X_eval)

        if cls_mode != "fit":
            p_surge, p_crash = _cls_fallback()
        else:
            clf_s = lgb.LGBMClassifier(
                n_estimators=180, learning_rate=0.04, num_leaves=15, min_child_samples=40,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1,
            )
            if len(np.unique(ys_c)) > 1:
                clf_s.fit(Xc, ys_c, sample_weight=wc)
                p_surge = clf_s.predict_proba(X_eval)[:, 1]
            else:
                p_surge = np.full(n_ev, float(ys_c.mean()), dtype="float64")

            clf_c = lgb.LGBMClassifier(
                n_estimators=150, learning_rate=0.04, num_leaves=15, min_child_samples=40,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1,
            )
            if len(np.unique(yc_c)) > 1:
                clf_c.fit(Xc, yc_c, sample_weight=wc)
                p_crash = clf_c.predict_proba(X_eval)[:, 1]
            else:
                p_crash = np.full(n_ev, float(yc_c.mean()), dtype="float64")

        if y_ret_eval is not None:
            imp = _permutation_importance_spearman(
                reg.predict, X_eval, y_ret_eval, eval_dates=eval_dates, regime_mask=regime_mask, seed=seed
            )
        else:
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

        if cls_mode != "fit":
            p_surge, p_crash = _cls_fallback()
        else:
            if len(np.unique(ys_c)) > 1:
                clf_s = HistGradientBoostingClassifier(
                    max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                    l2_regularization=5.0, random_state=seed,
                )
                clf_s.fit(Xc, ys_c, sample_weight=wc)
                p_surge = clf_s.predict_proba(X_eval)[:, 1]
            else:
                p_surge = np.full(n_ev, float(ys_c.mean()), dtype="float64")

            if len(np.unique(yc_c)) > 1:
                clf_c = HistGradientBoostingClassifier(
                    max_iter=120, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                    l2_regularization=5.0, random_state=seed,
                )
                clf_c.fit(Xc, yc_c, sample_weight=wc)
                p_crash = clf_c.predict_proba(X_eval)[:, 1]
            else:
                p_crash = np.full(n_ev, float(yc_c.mean()), dtype="float64")

        if y_ret_eval is not None:
            imp = _permutation_importance_spearman(
                reg.predict, X_eval, y_ret_eval, eval_dates=eval_dates, regime_mask=regime_mask, seed=seed
            )
        else:
            imp = np.zeros(n_f, dtype="float64")
        return p_ret, p_surge, p_crash, imp

    # Tier 3: Zero-dependency pure-NumPy L2 Ridge + IRLS Logistic Regression.
    c_ret, b_ret = _fit_ridge(X_tr, y_ret_tr, w_tr, alpha=max(25.0, 0.05 * len(X_tr)))
    p_ret = X_eval @ c_ret + b_ret

    if cls_mode != "fit":
        p_surge, p_crash = _cls_fallback()
        c_s = np.zeros(n_f, dtype="float64")
    else:
        if len(np.unique(ys_c)) > 1:
            c_s, b_s = _fit_irls_logistic(Xc, ys_c.astype("float64"), wc, alpha=max(15.0, 0.03 * len(Xc)))
            p_surge = 1.0 / (1.0 + np.exp(-np.clip(X_eval @ c_s + b_s, -30.0, 30.0)))
        else:
            p_surge = np.full(n_ev, float(ys_c.mean()), dtype="float64")
            c_s = np.zeros(n_f, dtype="float64")

        if len(np.unique(yc_c)) > 1:
            c_c, b_c = _fit_irls_logistic(Xc, yc_c.astype("float64"), wc, alpha=max(15.0, 0.03 * len(Xc)))
            p_crash = 1.0 / (1.0 + np.exp(-np.clip(X_eval @ c_c + b_c, -30.0, 30.0)))
        else:
            p_crash = np.full(n_ev, float(yc_c.mean()), dtype="float64")

    if y_ret_eval is not None:
        imp = _permutation_importance_spearman(
            lambda Xm: Xm @ c_ret + b_ret, X_eval, y_ret_eval,
            eval_dates=eval_dates, regime_mask=regime_mask, seed=seed,
        )
    else:
        imp = np.abs(c_ret) / max(np.abs(c_ret).sum(), 1e-12) * 0.65 + np.abs(c_s) / max(np.abs(c_s).sum(), 1e-12) * 0.35
    return p_ret, p_surge, p_crash, imp


def _event_robustness_stats(vals: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute gross return summary including one-sided top-1% / top-5% trimmed means.

    Only the upper tail is removed (bottom tail is retained) for conservative outlier sensitivity.
    """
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
    tie_break_col: str | None = None,
    mtm_closes: dict[str, dict[date, float]] | None = None,
    entry_date_col: str | None = None,
    exit_date_col: str | None = None,
    entry_open_col: str | None = None,
    exit_price_col: str | None = None,
    model_source: str = "",
    return_trades: bool = False,
    return_daily_attr: bool = False,
    return_daily_pos_pnl: bool = False,
) -> Any:
    """Simulate a non-overlapping equal-weight ``max_slots`` gross portfolio with cash recycling.

    When ``mtm_closes`` is supplied, open positions are marked daily at ``tr_close / entry_open``
    (true daily mark-to-market for honest max drawdown & Sharpe). When ``mtm_closes`` is None,
    open positions stay marked at cost until ``exit_day_idx <= di`` (zero early P&L booking).
    """
    empty_stats: dict[str, float] = {
        "trades": 0, "total_gross_ret": 0.0, "cagr_gross": 0.0,
        "max_dd": 0.0, "mean_trade_gross": np.nan, "win_rate": np.nan, "sharpe_approx": 0.0,
        "end_cash": 1.0, "end_open_val": 0.0, "end_nav": 1.0, "end_state_diff": 0.0,
    }
    empty_curve = pd.DataFrame(columns=["trade_date", "equity", "active_slots"])

    def _pack_ret(
        st: dict[str, float],
        cv: pd.DataFrame,
        tr: list[dict[str, Any]],
        da: list[dict[str, Any]],
        dp: list[dict[str, Any]],
    ) -> Any:
        out: list[Any] = [st, cv]
        if return_trades:
            out.append(tr)
        if return_daily_attr:
            out.append(da)
        if return_daily_pos_pnl:
            out.append(dp)
        return tuple(out)

    if signals_df.empty or not all_dates:
        return _pack_ret(empty_stats, empty_curve, [], [], [])

    work = signals_df.dropna(subset=[ret_col, hold_col, "signal_date"]).copy()
    if work.empty:
        return _pack_ret(empty_stats, empty_curve, [], [], [])

    sort_cols = ["signal_date"]
    asc = [True]
    if score_col and score_col in work.columns:
        sort_cols.append(score_col)
        asc.append(False)
    if tie_break_col and tie_break_col in work.columns:
        sort_cols.append(tie_break_col)
        asc.append(True)
    work = work.sort_values(sort_cols, ascending=asc)
    date_to_i = {d: i for i, d in enumerate(all_dates)}
    n_d = len(all_dates)

    # Active positions:
    # [ex_i, en_i, stock_code, cost_alloc, entry_open, final_val, last_val,
    #  en_date, ex_date, sig_date, exit_price, exit_reason]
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
    daily_attrs: list[dict[str, Any]] = []
    daily_pos_pnl: list[dict[str, Any]] = []
    slot_frac = 1.0 / float(max(1, max_slots))
    open_codes: set[str] = set()

    def _mark_pos(pos: list[Any], cur_date: date, cur_di: int) -> tuple[float, str]:
        cost = float(pos[3])
        if mtm_closes is None or cur_di < int(pos[1]):
            return cost, "cost_entry_day"
        e_px = float(pos[4])
        if not (np.isfinite(e_px) and e_px > 0.0):
            return float(pos[6]), "stale_carried_forward"
        c_map = mtm_closes.get(str(pos[2]))
        if not c_map:
            return float(pos[6]), "stale_carried_forward"
        px = c_map.get(cur_date)
        if px is not None and np.isfinite(px) and px > 0.0:
            val = cost * (float(px) / e_px)
            pos[6] = val
            return val, "ok"
        return float(pos[6]), "stale_carried_forward"

    for di in range(n_d):
        cur_d = all_dates[di]
        prev_eq = eq_vals[di - 1] if di > 0 else 1.0
        day_deltas: dict[str, float] = {}
        realized_exits_n = 0
        day_pos_start = len(daily_pos_pnl)

        # Settle positions maturing on or before di.
        still: list[list[Any]] = []
        for pos in active:
            if int(pos[0]) <= di:
                prev_v = float(pos[6])
                ex_v = float(pos[5])
                delta_v = ex_v - prev_v
                sc_p = str(pos[2])
                day_deltas[sc_p] = day_deltas.get(sc_p, 0.0) + delta_v
                realized_exits_n += 1
                cash += ex_v
                open_codes.discard(sc_p)
                if return_daily_pos_pnl:
                    daily_pos_pnl.append({
                        "trade_date": cur_d,
                        "signal_date": pos[9],
                        "stock_code": sc_p,
                        "model_source": model_source,
                        "entry_date": pos[7],
                        "exit_date": pos[8],
                        "entry_open": float(pos[4]) if np.isfinite(pos[4]) else np.nan,
                        "exit_price": float(pos[10]) if np.isfinite(pos[10]) else np.nan,
                        "exit_reason": pos[11],
                        "prev_val": prev_v,
                        "cur_val": ex_v,
                        "realized_exit_val": ex_v,
                        "pnl_delta_val": delta_v,
                        "pnl_contrib_ret": float(delta_v / max(prev_eq, 1e-12)),
                        "portfolio_cash_end": np.nan,
                        "portfolio_open_val_end": np.nan,
                        "portfolio_nav_end": np.nan,
                        "is_exit_day": True,
                        "mtm_data_status": "settled_exit",
                        "cost_model": "gross_no_cost",
                    })
            else:
                still.append(pos)
        active = still

        # Compute mark-to-market equity BEFORE opening new slots on di.
        open_val = 0.0
        for pos in active:
            prev_v = float(pos[6])
            cur_v, mtm_st = _mark_pos(pos, cur_d, di)
            delta_v = cur_v - prev_v
            sc_p = str(pos[2])
            if delta_v != 0.0:
                day_deltas[sc_p] = day_deltas.get(sc_p, 0.0) + delta_v
            open_val += cur_v
            if return_daily_pos_pnl:
                daily_pos_pnl.append({
                    "trade_date": cur_d,
                    "signal_date": pos[9],
                    "stock_code": sc_p,
                    "model_source": model_source,
                    "entry_date": pos[7],
                    "exit_date": pos[8],
                    "entry_open": float(pos[4]) if np.isfinite(pos[4]) else np.nan,
                    "exit_price": float(pos[10]) if np.isfinite(pos[10]) else np.nan,
                    "exit_reason": pos[11],
                    "prev_val": prev_v,
                    "cur_val": cur_v,
                    "realized_exit_val": np.nan,
                    "pnl_delta_val": delta_v,
                    "pnl_contrib_ret": float(delta_v / max(prev_eq, 1e-12)),
                    "portfolio_cash_end": np.nan,
                    "portfolio_open_val_end": np.nan,
                    "portfolio_nav_end": np.nan,
                    "is_exit_day": False,
                    "mtm_data_status": mtm_st,
                    "cost_model": "gross_no_cost",
                })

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
                ex_i = date_to_i.get(ex_d_raw) if (ex_d_raw is not None and pd.notna(ex_d_raw)) else None
                if ex_i is None:
                    ex_i = min(n_d - 1, di + h)
                ex_d_eff = ex_d_raw if (ex_d_raw is not None and pd.notna(ex_d_raw)) else all_dates[ex_i]
                en_i = date_to_i.get(en_d_raw) if (en_d_raw is not None and pd.notna(en_d_raw)) else min(n_d - 1, di + 1)
                e_open = float(rec[entry_open_col]) if (entry_open_col and rec.get(entry_open_col) is not None and pd.notna(rec.get(entry_open_col))) else np.nan
                ex_px_raw = rec.get(exit_price_col) if exit_price_col else None
                if ex_px_raw is not None and pd.notna(ex_px_raw) and np.isfinite(float(ex_px_raw)):
                    ex_px = float(ex_px_raw)
                elif np.isfinite(e_open) and e_open > 0.0:
                    ex_px = float(e_open * (1.0 + r))
                else:
                    ex_px = np.nan
                ex_rsn = str(rec.get("chandelier_reason") if ret_col == "chandelier_ret" else "fixed_tb")
                final_val = alloc * (1.0 + r)
                cash -= alloc
                active.append([ex_i, en_i, sc, alloc, e_open, final_val, alloc, en_d_raw, ex_d_eff, rec.get("signal_date"), ex_px, ex_rsn])
                open_codes.add(sc)
                trade_rets.append(r)
                if return_daily_pos_pnl:
                    daily_pos_pnl.append({
                        "trade_date": cur_d,
                        "signal_date": rec.get("signal_date"),
                        "stock_code": sc,
                        "model_source": model_source,
                        "entry_date": en_d_raw,
                        "exit_date": ex_d_eff,
                        "entry_open": e_open,
                        "exit_price": ex_px,
                        "exit_reason": ex_rsn,
                        "prev_val": alloc,
                        "cur_val": alloc,
                        "realized_exit_val": np.nan,
                        "pnl_delta_val": 0.0,
                        "pnl_contrib_ret": 0.0,
                        "portfolio_cash_end": np.nan,
                        "portfolio_open_val_end": np.nan,
                        "portfolio_nav_end": np.nan,
                        "is_exit_day": False,
                        "mtm_data_status": "opened_at_cost",
                        "cost_model": "gross_no_cost",
                    })
                if return_trades:
                    audit_trades.append({
                        "fold": rec.get("fold"),
                        "signal_date": rec.get("signal_date"),
                        "entry_date": en_d_raw,
                        "exit_date": ex_d_eff,
                        "stock_code": sc,
                        "raw_close": rec.get("raw_close"),
                        "amount": rec.get("amount"),
                        "vr20_mean": rec.get("vr20_mean"),
                        "ret_5d": rec.get("ret_5d"),
                        "range_20_prev": rec.get("range_20_prev"),
                        "entry_open": e_open,
                        "exit_price": ex_px,
                        "holding_sessions": h,
                        "exit_reason": ex_rsn,
                        "full_window_status": rec.get("full_window_status", "complete"),
                        "gross_return": r,
                        "mfe_until_exit": rec.get("mfe_until_exit"),
                        "mae_until_exit": rec.get("mae_until_exit"),
                        "mfe_full_horizon": rec.get("mfe_full_horizon", rec.get("mfe")),
                        "mae_full_horizon": rec.get("mae_full_horizon", rec.get("mae")),
                        "mfe": rec.get("mfe_full_horizon", rec.get("mfe")),
                        "mae": rec.get("mae_full_horizon", rec.get("mae")),
                        "ml_alpha_score": rec.get("ml_alpha_score"),
                        "pred_chandelier_ret": rec.get("pred_chandelier_ret"),
                        "pred_p_surge20": rec.get("pred_p_surge20"),
                        "pred_p_crash15": rec.get("pred_p_crash15"),
                        "entry_route": rec.get("entry_route"),
                        "is_rule_g": bool(rec.get("is_rule_g", False)),
                        "portfolio_alloc_frac": float(alloc / max(cur_eq, 1e-12)),
                        "portfolio_pnl_contrib": float((alloc * r) / max(cur_eq, 1e-12)),
                    })

        # Newly opened positions mark at cost on signal_date since di < en_i.
        end_open_val = sum(float(pos[6]) for pos in active)
        eq_vals[di] = cash + end_open_val
        slot_vals[di] = len(active)
        if return_daily_pos_pnl and len(daily_pos_pnl) > day_pos_start:
            for j_p in range(day_pos_start, len(daily_pos_pnl)):
                daily_pos_pnl[j_p]["portfolio_cash_end"] = float(cash)
                daily_pos_pnl[j_p]["portfolio_open_val_end"] = float(end_open_val)
                daily_pos_pnl[j_p]["portfolio_nav_end"] = float(eq_vals[di])

        if return_daily_attr:
            d_ret = (eq_vals[di] / max(prev_eq, 1e-12)) - 1.0
            top_code = ""
            top_pnl_pct = 0.0
            if day_deltas:
                top_code, top_dv = max(day_deltas.items(), key=lambda kv: abs(kv[1]))
                top_pnl_pct = float(top_dv / max(prev_eq, 1e-12))
            daily_attrs.append({
                "trade_date": cur_d,
                "equity": float(eq_vals[di]),
                "daily_ret": float(d_ret),
                "active_slots": int(len(active)),
                "realized_exits_n": int(realized_exits_n),
                "top_contrib_code": top_code,
                "top_contrib_pnl": top_pnl_pct,
                "active_codes": "|".join(sorted({str(p[2]) for p in active})),
            })

    end_open_mtm = sum(float(pos[6]) for pos in active)
    settled_end_eq = cash + sum(float(pos[5]) for pos in active)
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
    end_state_diff = abs((cash + end_open_mtm) - float(eq_vals[-1])) if mtm_closes is not None else abs(settled_end_eq - float(eq_vals[-1]))
    stats = {
        "trades": int(len(tr_arr)),
        "total_gross_ret": float(total_ret),
        "cagr_gross": float(cagr),
        "max_dd": max_dd,
        "mean_trade_gross": float(tr_arr.mean()) if tr_arr.size else np.nan,
        "win_rate": float((tr_arr > 0.0).mean()) if tr_arr.size else np.nan,
        "sharpe_approx": sharpe,
        "end_cash": float(cash),
        "end_open_val": float(end_open_mtm),
        "end_nav": float(eq_vals[-1]),
        "end_state_diff": float(end_state_diff),
    }
    return _pack_ret(stats, curve_df, audit_trades, daily_attrs, daily_pos_pnl)


def _simulate_random_mtm_distribution(
    base_oos: pd.DataFrame,
    all_dates: list[date],
    mtm_closes: dict[str, dict[date, float]],
    *,
    ret_col: str = "chandelier_ret",
    hold_col: str = "chandelier_hold",
    exit_date_col: str = "exit_date",
    top_k_daily: int = 5,
    max_slots: int = 10,
    n_seeds: int = 200,
    base_seed: int = 1042,
    daily_cap_by_date: dict[date, int] | None = None,
    selection_timing: str = "rank_topk_first_then_drop_invalid",
) -> tuple[dict[str, Any], int, pd.DataFrame, np.ndarray]:
    """Run ``n_seeds`` deterministic random MTM portfolios and return exact median-seed picks.

    By default (``selection_timing="rank_topk_first_then_drop_invalid"``), candidates are sampled
    from the FULL pool first and invalid ``ret_col``/``hold_col`` rows are skipped afterward —
    matching the exact selection timing of ML and Rule G Top-K portfolios.

    When ``daily_cap_by_date`` is supplied, each day ``d`` draws up to ``daily_cap_by_date[d]``
    candidates (skipping days not present or capped at 0), supporting both capacity-matched
    broad-pool baselines and random-order permutations inside a filtered rule pool.

    Returns ``(dist_info, med_seed, rep_picked_df, all_seed_total_rets)`` where ``rep_picked_df``
    contains the exact admitted valid rows chosen day-by-day by ``med_seed`` in draw order (with
    descending ``_rand_sc`` per day) so replaying it through ``_simulate_slot_portfolio`` reproduces
    the median seed's full path (return, max drawdown, Sharpe) to machine precision.
    """
    empty_df = base_oos.iloc[0:0].copy()
    if base_oos.empty or not all_dates or n_seeds <= 0 or ret_col not in base_oos.columns or hold_col not in base_oos.columns:
        return {}, int(base_seed), empty_df, np.array([], dtype="float64")
    if selection_timing not in {"rank_topk_first_then_drop_invalid", "drop_invalid_first"}:
        raise ValueError(f"Unsupported selection_timing: {selection_timing}")

    if selection_timing == "drop_invalid_first":
        keep_mask = base_oos[[ret_col, hold_col, "signal_date"]].notna().all(axis=1).to_numpy()
    else:
        keep_mask = base_oos["signal_date"].notna().to_numpy()
    orig_positions = np.arange(len(base_oos), dtype="int64")[keep_mask]
    work = base_oos.loc[keep_mask].copy().reset_index(drop=True)
    if work.empty:
        return {}, int(base_seed), empty_df, np.array([], dtype="float64")

    date_to_i = {d: i for i, d in enumerate(all_dates)}
    n_d = len(all_dates)
    sig_di = np.array([date_to_i.get(d, -1) for d in work["signal_date"].tolist()], dtype="int32")
    ok_d = sig_di >= 0
    if not ok_d.any():
        return {}, int(base_seed), empty_df, np.array([], dtype="float64")
    work = work.loc[ok_d].reset_index(drop=True)
    orig_positions = orig_positions[ok_d]
    sig_di = sig_di[ok_d]

    codes_ser = work["stock_code"].astype(str)
    code_ids, uniques = pd.factorize(codes_ser, sort=False)
    code_ids = code_ids.astype("int32")
    rets = pd.to_numeric(work[ret_col], errors="coerce").to_numpy(dtype="float64")
    holds_raw = pd.to_numeric(work[hold_col], errors="coerce").to_numpy(dtype="float64")
    row_valid = np.isfinite(rets) & np.isfinite(holds_raw)
    if not row_valid.any():
        return {}, int(base_seed), empty_df, np.array([], dtype="float64")
    holds = np.where(row_valid, np.maximum(1, np.rint(np.where(row_valid, holds_raw, 1.0))), 1).astype("int32")
    e_opens = pd.to_numeric(work["entry_open"], errors="coerce").to_numpy(dtype="float64") if "entry_open" in work.columns else np.full(len(work), np.nan)
    en_di = np.array([
        date_to_i.get(d, min(n_d - 1, int(sig_di[j]) + 1)) if (d is not None and pd.notna(d)) else min(n_d - 1, int(sig_di[j]) + 1)
        for j, d in enumerate(work["entry_date"].tolist())
    ], dtype="int32")
    ex_col_vals = work[exit_date_col].tolist() if exit_date_col in work.columns else [None] * len(work)
    ex_di = np.array([
        date_to_i.get(d, min(n_d - 1, int(sig_di[j]) + int(holds[j]))) if (d is not None and pd.notna(d)) else min(n_d - 1, int(sig_di[j]) + int(holds[j]))
        for j, d in enumerate(ex_col_vals)
    ], dtype="int32")

    day_idx_map: dict[int, list[int]] = {}
    for idx_r, di in enumerate(sig_di.tolist()):
        day_idx_map.setdefault(di, []).append(idx_r)
    day_rows = [np.asarray(day_idx_map.get(di, []), dtype="int32") for di in range(n_d)]

    n_c = len(uniques)
    close_mat = np.full((n_c, n_d), np.nan, dtype="float64")
    for ci, sc in enumerate(uniques.tolist()):
        cm = mtm_closes.get(str(sc))
        if cm:
            for d_k, px in cm.items():
                di_k = date_to_i.get(d_k)
                if di_k is not None:
                    close_mat[ci, di_k] = px

    slot_frac = 1.0 / float(max(1, max_slots))
    r_rets = np.empty(n_seeds, dtype="float64")
    r_dds = np.empty(n_seeds, dtype="float64")
    r_shps = np.empty(n_seeds, dtype="float64")
    r_entries = np.empty(n_seeds, dtype="float64")
    r_skipped = np.empty(n_seeds, dtype="float64")
    r_skipped_visited = np.empty(n_seeds, dtype="float64")
    r_avg_slots = np.empty(n_seeds, dtype="float64")
    sqrt_245 = math.sqrt(245.0)
    k_n = max(1, int(top_k_daily))
    day_caps = (
        [max(0, int(daily_cap_by_date.get(d, 0))) for d in all_dates]
        if daily_cap_by_date is not None
        else None
    )

    def _run_one_seed(seed_offset: int, capture_picks: bool = False) -> tuple[float, float, float, int, int, int, float, list[tuple[int, float]]]:
        rng = np.random.default_rng(base_seed + seed_offset)
        cash = 1.0
        active: list[list[float]] = []  # [ex_i, en_i, cid, alloc, e_open, final_val, last_val]
        open_cids: set[int] = set()
        eq_vals = np.ones(n_d, dtype="float64")
        picked_records: list[tuple[int, float]] = []
        valid_entries = 0
        drawn_invalid_total = 0
        skipped_invalid_visited = 0
        slot_sum = 0

        for di in range(n_d):
            if active:
                still: list[list[float]] = []
                for pos in active:
                    if int(pos[0]) <= di:
                        cash += pos[5]
                        open_cids.discard(int(pos[2]))
                    else:
                        still.append(pos)
                active = still

            open_val = 0.0
            for pos in active:
                if di >= int(pos[1]):
                    e_px = pos[4]
                    if e_px > 0.0:
                        px = close_mat[int(pos[2]), di]
                        if px == px and px > 0.0:
                            pos[6] = pos[3] * (px / e_px)
                open_val += pos[6]

            free = max_slots - len(active)
            cands = day_rows[di]
            eff_k = day_caps[di] if day_caps is not None else k_n
            if free > 0 and eff_k > 0 and cands.size > 0:
                cur_eq = cash + open_val
                per_slot = min(cash / free, cur_eq * slot_frac)
                if cands.size > eff_k:
                    chosen = cands[rng.choice(cands.size, size=eff_k, replace=False)]
                else:
                    chosen = cands[rng.permutation(cands.size)]
                drawn_invalid_total += int((~row_valid[chosen]).sum())
                rank_ord = float(chosen.size)
                for r_idx in chosen.tolist():
                    if len(active) >= max_slots or cash < 1e-6:
                        break
                    if not row_valid[r_idx]:
                        skipped_invalid_visited += 1
                        continue
                    cid = int(code_ids[r_idx])
                    if cid in open_cids:
                        continue
                    alloc = min(cash, per_slot)
                    e_px = float(e_opens[r_idx]) if np.isfinite(e_opens[r_idx]) else 0.0
                    cash -= alloc
                    active.append([
                        float(ex_di[r_idx]), float(en_di[r_idx]), float(cid),
                        alloc, e_px, alloc * (1.0 + float(rets[r_idx])), alloc,
                    ])
                    open_cids.add(cid)
                    valid_entries += 1
                    if capture_picks:
                        picked_records.append((int(r_idx), rank_ord))
                        rank_ord -= 1.0

            slot_sum += len(active)
            eq_vals[di] = cash + sum(pos[6] for pos in active)

        end_eq = cash + sum(pos[5] for pos in active)
        tot_ret = float(end_eq - 1.0)
        peak = np.maximum.accumulate(eq_vals)
        max_dd = float((eq_vals / np.maximum(peak, 1e-12) - 1.0).min())
        d_r = np.diff(eq_vals) / np.maximum(eq_vals[:-1], 1e-12)
        sd_r = float(d_r.std(ddof=1)) if d_r.size > 2 else 0.0
        shp = float((d_r.mean() / sd_r) * sqrt_245) if sd_r > 1e-12 else 0.0
        avg_sl = float(slot_sum / max(1, n_d))
        return tot_ret, max_dd, shp, valid_entries, drawn_invalid_total, skipped_invalid_visited, avg_sl, picked_records

    for s_i in range(n_seeds):
        tot_r, m_dd, shp_v, ve_n, di_n, sv_n, av_sl, _ = _run_one_seed(s_i, capture_picks=False)
        r_rets[s_i] = tot_r
        r_dds[s_i] = m_dd
        r_shps[s_i] = shp_v
        r_entries[s_i] = float(ve_n)
        r_skipped[s_i] = float(di_n)
        r_skipped_visited[s_i] = float(sv_n)
        r_avg_slots[s_i] = av_sl

    order = np.argsort(r_rets)
    med_pos = int(order[n_seeds // 2])
    med_seed = int(base_seed + med_pos)
    med_ret_exact, med_dd_exact, med_shp_exact, med_ve, med_di, med_sv, med_av_sl, med_picks = _run_one_seed(med_pos, capture_picks=True)
    if med_picks:
        rep_orig_idx = [int(orig_positions[ri]) for ri, _ in med_picks]
        rep_scores = [sc for _, sc in med_picks]
        rep_picked_df = base_oos.iloc[rep_orig_idx].copy()
        rep_picked_df["_rand_sc"] = np.asarray(rep_scores, dtype="float64")
    else:
        rep_picked_df = empty_df

    dist_info = {
        "seeds": int(n_seeds),
        "distribution_scope": "historical_oos_random_selection_not_ci",
        "selection_timing": selection_timing,
        "daily_cap_mode": "matched_daily_counts" if day_caps is not None else f"fixed_top_{k_n}",
        "representative_median_seed": med_seed,
        "total_gross_ret_median_seed": float(med_ret_exact),
        "max_dd_median_seed": float(med_dd_exact),
        "sharpe_median_seed": float(med_shp_exact),
        "avg_valid_entries_per_seed": round(float(r_entries.mean()), 2),
        "median_seed_valid_entries": int(med_ve),
        "total_skipped_invalid_drawn_mean": round(float(r_skipped.mean()), 2),
        "median_seed_skipped_invalid_drawn": int(med_di),
        "skipped_invalid_before_slot_cap_mean": round(float(r_skipped_visited.mean()), 2),
        "median_seed_skipped_invalid_before_slot_cap": int(med_sv),
        "avg_active_slots_mean": round(float(r_avg_slots.mean()), 4),
        "median_seed_avg_active_slots": round(float(med_av_sl), 4),
        "total_gross_ret_min": round(float(r_rets.min()), 5),
        "total_gross_ret_p2_5": round(float(np.percentile(r_rets, 2.5)), 5),
        "total_gross_ret_p5": round(float(np.percentile(r_rets, 5.0)), 5),
        "total_gross_ret_median": round(float(np.median(r_rets)), 5),
        "total_gross_ret_mean": round(float(r_rets.mean()), 5),
        "total_gross_ret_p95": round(float(np.percentile(r_rets, 95.0)), 5),
        "total_gross_ret_p97_5": round(float(np.percentile(r_rets, 97.5)), 5),
        "total_gross_ret_max": round(float(r_rets.max()), 5),
        "max_dd_min": round(float(r_dds.min()), 5),
        "max_dd_mean": round(float(r_dds.mean()), 5),
        "max_dd_p50": round(float(np.median(r_dds)), 5),
        "max_dd_max": round(float(r_dds.max()), 5),
        "sharpe_p2_5": round(float(np.percentile(r_shps, 2.5)), 4),
        "sharpe_median": round(float(np.median(r_shps)), 4),
        "sharpe_mean": round(float(r_shps.mean()), 4),
        "sharpe_p97_5": round(float(np.percentile(r_shps, 97.5)), 4),
        "sharpe_min": round(float(r_shps.min()), 4),
        "sharpe_max": round(float(r_shps.max()), 4),
    }
    return dist_info, med_seed, rep_picked_df, r_rets


def _portfolio_block_bootstrap_ci(
    eq_vals: np.ndarray,
    *,
    block_len: int = 30,
    n_boot: int = 2000,
    block_lengths: tuple[int, ...] = (10, 20, 30, 60),
    seed: int = 42,
) -> dict[str, Any]:
    """Date-block bootstrap 95% intervals for portfolio total gross return and max drawdown."""
    arr = np.asarray(eq_vals, dtype="float64")
    if arr.size < 10:
        return {"block_len": int(block_len), "n_boot": 0, "status": "insufficient_span", "ci95_by_block": {}, "status_by_block": {}}
    d_r = np.diff(arr) / np.maximum(arr[:-1], 1e-12)
    d_r = np.where(np.isfinite(d_r), d_r, 0.0)
    n_d = int(d_r.size)

    def _run_bl(bl: int, s_off: int) -> dict[str, Any]:
        if bl <= 0 or n_d < bl * 2:
            return {"status": "insufficient_span"}
        rng = np.random.default_rng(seed + s_off)
        n_blocks = (n_d + bl - 1) // bl
        max_start = n_d - bl + 1
        b_tot = np.empty(n_boot, dtype="float64")
        b_dd = np.empty(n_boot, dtype="float64")
        offsets = np.arange(bl)
        for bi in range(n_boot):
            starts = rng.integers(0, max_start, size=n_blocks)
            idx = (starts[:, None] + offsets[None, :]).ravel()[:n_d]
            path = np.cumprod(1.0 + d_r[idx])
            b_tot[bi] = float(path[-1] - 1.0)
            peak = np.maximum.accumulate(np.concatenate(([1.0], path)))[1:]
            b_dd[bi] = float((path / np.maximum(peak, 1e-12) - 1.0).min())
        return {
            "status": "ok",
            "total_gross_ret_ci95": [round(float(np.percentile(b_tot, 2.5)), 5), round(float(np.percentile(b_tot, 97.5)), 5)],
            "max_dd_ci95": [round(float(np.percentile(b_dd, 2.5)), 5), round(float(np.percentile(b_dd, 97.5)), 5)],
        }

    bls = tuple(dict.fromkeys([int(block_len)] + [int(b) for b in block_lengths]))
    ci_by_bl: dict[str, dict[str, list[float]]] = {}
    st_by_bl: dict[str, str] = {}
    primary_res: dict[str, Any] = {"status": "insufficient_span"}
    for i_b, bl in enumerate(bls):
        res_b = _run_bl(bl, i_b * 97)
        st_by_bl[str(bl)] = str(res_b["status"])
        if res_b["status"] == "ok":
            ci_by_bl[str(bl)] = {
                "total_gross_ret_ci95": res_b["total_gross_ret_ci95"],
                "max_dd_ci95": res_b["max_dd_ci95"],
            }
        if bl == int(block_len):
            primary_res = res_b

    if primary_res["status"] != "ok":
        return {
            "block_len": int(block_len),
            "n_boot": 0,
            "status": "insufficient_span",
            "ci95_by_block": ci_by_bl,
            "status_by_block": st_by_bl,
        }
    return {
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "status": "ok",
        "total_gross_ret_ci95": primary_res["total_gross_ret_ci95"],
        "max_dd_ci95": primary_res["max_dd_ci95"],
        "ci95_by_block": ci_by_bl,
        "status_by_block": st_by_bl,
    }


def _paired_block_bootstrap_diff_ci(
    eq_strat: np.ndarray,
    eq_bench: np.ndarray,
    *,
    benchmark_name: str,
    block_len: int = 30,
    n_boot: int = 2000,
    block_lengths: tuple[int, ...] = (10, 20, 30, 60),
    seed: int = 42,
    conditional_note: str = "conditional_on_single_median_seed_path",
) -> dict[str, Any]:
    """Paired date-block bootstrap 95% CI for strategy minus benchmark equity paths.

    ``bootstrap_fraction_diff_gt_zero`` is the fraction of bootstrap resamples with positive
    total-return difference; it is a descriptive resampling summary, NOT a formal p-value.
    """
    a = np.asarray(eq_strat, dtype="float64")
    b = np.asarray(eq_bench, dtype="float64")
    if a.size != b.size or a.size < 10:
        return {
            "benchmark_name": benchmark_name,
            "conditional_note": conditional_note,
            "block_len": int(block_len),
            "n_boot": 0,
            "status": "insufficient_span",
            "ci95_by_block": {},
            "status_by_block": {},
        }
    dr_a = np.where(np.isfinite(np.diff(a) / np.maximum(a[:-1], 1e-12)), np.diff(a) / np.maximum(a[:-1], 1e-12), 0.0)
    dr_b = np.where(np.isfinite(np.diff(b) / np.maximum(b[:-1], 1e-12)), np.diff(b) / np.maximum(b[:-1], 1e-12), 0.0)
    n_d = int(dr_a.size)
    obs_diff_tot = float((a[-1] - 1.0) - (b[-1] - 1.0))
    obs_diff_mean_d = float(dr_a.mean() - dr_b.mean())

    def _run_bl(bl: int, s_off: int) -> dict[str, Any]:
        if bl <= 0 or n_d < bl * 2:
            return {"status": "insufficient_span"}
        rng = np.random.default_rng(seed + s_off)
        n_blocks = (n_d + bl - 1) // bl
        max_start = n_d - bl + 1
        d_tot = np.empty(n_boot, dtype="float64")
        d_mean = np.empty(n_boot, dtype="float64")
        offsets = np.arange(bl)
        for bi in range(n_boot):
            starts = rng.integers(0, max_start, size=n_blocks)
            idx = (starts[:, None] + offsets[None, :]).ravel()[:n_d]
            sa = dr_a[idx]
            sb = dr_b[idx]
            d_tot[bi] = float((np.prod(1.0 + sa) - 1.0) - (np.prod(1.0 + sb) - 1.0))
            d_mean[bi] = float(sa.mean() - sb.mean())
        return {
            "status": "ok",
            "diff_total_ret_ci95": [round(float(np.percentile(d_tot, 2.5)), 5), round(float(np.percentile(d_tot, 97.5)), 5)],
            "diff_mean_daily_ci95": [round(float(np.percentile(d_mean, 2.5)), 6), round(float(np.percentile(d_mean, 97.5)), 6)],
            "bootstrap_fraction_diff_gt_zero": round(float(np.mean(d_tot > 0.0)), 4),
        }

    bls = tuple(dict.fromkeys([int(block_len)] + [int(x) for x in block_lengths]))
    ci_by_bl: dict[str, dict[str, Any]] = {}
    st_by_bl: dict[str, str] = {}
    primary_res: dict[str, Any] = {"status": "insufficient_span"}
    for i_b, bl in enumerate(bls):
        res_b = _run_bl(bl, i_b * 131)
        st_by_bl[str(bl)] = str(res_b["status"])
        if res_b["status"] == "ok":
            ci_by_bl[str(bl)] = {
                "diff_total_ret_ci95": res_b["diff_total_ret_ci95"],
                "diff_mean_daily_ci95": res_b["diff_mean_daily_ci95"],
                "bootstrap_fraction_diff_gt_zero": res_b["bootstrap_fraction_diff_gt_zero"],
            }
        if bl == int(block_len):
            primary_res = res_b

    if primary_res["status"] != "ok":
        return {
            "benchmark_name": benchmark_name,
            "conditional_note": conditional_note,
            "observed_diff_total_ret": round(obs_diff_tot, 5),
            "observed_diff_mean_daily": round(obs_diff_mean_d, 6),
            "block_len": int(block_len),
            "n_boot": 0,
            "status": "insufficient_span",
            "ci95_by_block": ci_by_bl,
            "status_by_block": st_by_bl,
        }
    return {
        "benchmark_name": benchmark_name,
        "conditional_note": conditional_note,
        "observed_diff_total_ret": round(obs_diff_tot, 5),
        "observed_diff_mean_daily": round(obs_diff_mean_d, 6),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "status": "ok",
        "diff_total_ret_ci95": primary_res["diff_total_ret_ci95"],
        "diff_mean_daily_ci95": primary_res["diff_mean_daily_ci95"],
        "bootstrap_fraction_diff_gt_zero": primary_res["bootstrap_fraction_diff_gt_zero"],
        "ci95_by_block": ci_by_bl,
        "status_by_block": st_by_bl,
    }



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
    backend: str = "all",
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
    max_entry_session_gap: int = 1,
    n_folds: int = 4,
    top_k_daily: int = 5,
    max_slots: int = 10,
    crash_route_threshold: float = 0.45,
    seed: int = 42,
    record_paper: bool = False,
    paper_dir: str | Path = "reports/daily_monitor",
    show_progress: bool = True,
    _panel_override: pd.DataFrame | None = None,
    _sidx_to_date_override: dict[int, date] | None = None,
) -> dict[str, Any]:
    """Run expanding Purged Walk-Forward ML Alpha v4 (dual-track ledger, exclusion audit, 200-seed MTM, NAV bridge)."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    indiv_backends, include_ensemble, unavailable_errs = _resolve_backend_plan(backend)
    primary_backend = "ensemble" if include_ensemble else indiv_backends[0]
    models_to_eval = (["ensemble"] + indiv_backends) if include_ensemble else list(indiv_backends)

    est_total_steps = 6 + (n_folds * len(indiv_backends)) + len(indiv_backends) + 3
    pbar = ProgressBar(est_total_steps, "初始化 ML Alpha v4.1", enabled=show_progress)
    pbar.start()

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
        pbar.set(0, f"加载数据包并构建严格 XHKG 特征 ({bname})...", force=True)
        raw_panel = build_unified_surge_features(bdir)

    if raw_panel.empty:
        raise ValueError("Feature panel is empty")
    pbar.advance(1, f"构建因果市场状态与 48 项特征 ({len(raw_panel):,} 行)...", force=True)

    raw_panel = raw_panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
    regime_daily = compute_causal_market_regime(raw_panel)
    panel, feat_cols, missing_features = _enrich_ml_features(raw_panel, regime_daily, strict_feature_schema=False)
    regime_mask_all = np.array([c in MARKET_REGIME_FEATURES for c in feat_cols], dtype=bool)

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

    pbar.advance(1, f"计算日线诚实棘轮/吊灯标签 (严格 T+{max_entry_session_gap} 入场)...", force=True)
    ch_lbl = compute_ratchet_chandelier_exits(
        panel, sidx_to_date,
        horizon=horizon, initial_sl=initial_sl,
        ratchet_arm=ratchet_arm, ratchet_lock=ratchet_lock,
        trail_arm=trail_arm, trail_pct=trail_pct,
        max_entry_session_gap=max_entry_session_gap,
    )
    pbar.advance(1, f"计算固定三重障碍对照标签 (+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%)...", force=True)
    tb_all = compute_vectorized_triple_barrier_and_speed(
        panel, sidx_to_date,
        horizons=(horizon,), profit_take=fixed_pt, stop_loss=fixed_sl,
        eval_mask=pool_mask,
    )
    tb_lbl = tb_all[horizon]

    ch_status = ch_lbl["label_status"]
    ch_fw_status = ch_lbl["full_window_status"]
    is_comp_ch = (ch_status == STATUS_COMPLETE) & np.isfinite(ch_lbl["gross_return"])
    is_tail_censored = is_comp_ch & (ch_fw_status == "partial_after_exit")
    is_full_ch = is_comp_ch & ch_lbl["full_window_complete"]
    is_comp_tb = (tb_lbl["label_status"] == STATUS_COMPLETE) & np.isfinite(tb_lbl["gross_return"])
    # Exclude end-of-dataset right-censored partial_after_exit rows (fast stops only, timeouts invisible!).
    labeled_pool = pool_mask & is_comp_ch & (ch_fw_status != "partial_after_exit")

    delayed_resume_excluded_count = int((pool_mask & ch_lbl["delayed_resume_excluded"]).sum())
    tail_right_censored_excluded_count = int((pool_mask & is_tail_censored).sum())
    early_exit_post_halt_or_gap_retained_count = int((labeled_pool & (ch_fw_status == "gap_after_exit")).sum())
    early_exit_post_bad_bar_retained_count = int((labeled_pool & (ch_fw_status == "bad_bar_after_exit")).sum())
    early_exit_post_bad_retained_count = early_exit_post_halt_or_gap_retained_count + early_exit_post_bad_bar_retained_count
    pre_exit_gap_excluded_count = int((pool_mask & (ch_status == "suspended_or_gap_window")).sum())
    pre_exit_bad_bar_excluded_count = int((pool_mask & (ch_status == "bad_future_bar")).sum())
    entry_invalid_excluded_count = int((pool_mask & (ch_status == "entry_not_tradable_or_invalid")).sum())
    incomplete_window_excluded_count = int((pool_mask & (~labeled_pool) & (ch_status == STATUS_INCOMPLETE)).sum())
    insufficient_future_excluded_count = int((pool_mask & (ch_status == "insufficient_future_window")).sum())
    other_excluded_count = 0
    other_excluded_reasons: dict[str, int] = {}

    # Build stratified, strictly mutually exclusive & CLOSED pre-exit exclusion audit + halt-resume sensitivity table.
    board_vals = panel["board"].fillna("unknown").astype(str).to_numpy() if "board" in panel.columns else np.full(len(panel), "unknown", dtype=object)
    amt_tier = np.where(amt >= 10_000_000.0, "amt_>=10m", np.where(amt >= 3_000_000.0, "amt_3m_10m", "amt_1m_3m"))
    px_tier = np.where(rc >= 2.0, "px_>=2", np.where(rc >= 0.5, "px_0.5_2", "px_<0.5"))
    excl_groups: list[tuple[str, str, np.ndarray]] = [("overall", "all_pool", pool_mask)]
    for lbl_a in ("amt_1m_3m", "amt_3m_10m", "amt_>=10m"):
        excl_groups.append(("amount_tier", lbl_a, pool_mask & (amt_tier == lbl_a)))
    for lbl_p in ("px_<0.5", "px_0.5_2", "px_>=2"):
        excl_groups.append(("price_tier", lbl_p, pool_mask & (px_tier == lbl_p)))
    for bv in sorted(set(board_vals[pool_mask].tolist())):
        excl_groups.append(("board", str(bv), pool_mask & (board_vals == bv)))
    excl_rows: list[dict[str, Any]] = []
    ret_halt_arr = ch_lbl["gross_return_halt_resume"]
    halt_st_arr = ch_lbl["halt_resume_status"]
    ret_clean_arr = ch_lbl["gross_return"]
    for dim, seg, m_seg in excl_groups:
        tot_n = int(m_seg.sum())
        if tot_n == 0:
            continue
        inc_n = int((m_seg & labeled_pool).sum())
        rem_m = m_seg & (~labeled_pool)
        dly_m = rem_m & ch_lbl["delayed_resume_excluded"]
        rem_m = rem_m & (~dly_m)
        ent_m = rem_m & (ch_status == "entry_not_tradable_or_invalid")
        rem_m = rem_m & (~ent_m)
        pre_g_m = rem_m & (ch_status == "suspended_or_gap_window")
        rem_m = rem_m & (~pre_g_m)
        pre_b_m = rem_m & (ch_status == "bad_future_bar")
        rem_m = rem_m & (~pre_b_m)
        incomp_m = rem_m & (ch_status == STATUS_INCOMPLETE)
        rem_m = rem_m & (~incomp_m)
        insuf_m = rem_m & (ch_status == "insufficient_future_window")
        rem_m = rem_m & (~insuf_m)
        tc_m = rem_m & is_tail_censored
        rem_m = rem_m & (~tc_m)
        other_m = rem_m

        pre_g = int(pre_g_m.sum())
        pre_b = int(pre_b_m.sum())
        ent_bad = int(ent_m.sum())
        dly_n = int(dly_m.sum())
        incomp_n = int(incomp_m.sum())
        insuf_n = int(insuf_m.sum())
        tc_n = int(tc_m.sum())
        other_n = int(other_m.sum())
        if dim == "overall" and seg == "all_pool":
            other_excluded_count = other_n
            if other_n > 0:
                reason_vals = pd.Series(ch_status[other_m]).fillna("None").astype(str).value_counts().to_dict()
                other_excluded_reasons = {str(k): int(v) for k, v in reason_vals.items()}
            else:
                other_excluded_reasons = {}
        closure_diff = tot_n - (inc_n + pre_g + pre_b + ent_bad + dly_n + incomp_n + insuf_n + tc_n + other_n)
        if closure_diff != 0:
            raise AssertionError(f"Exclusion audit closure failed for {dim}/{seg}: diff={closure_diff}")

        res_n = int((m_seg & (halt_st_arr == "resumed_open_exit")).sum())
        unres_n = int((m_seg & (halt_st_arr == "still_halted_unobserved")).sum())
        cond_vals = ret_clean_arr[m_seg & labeled_pool]
        sens_mask = m_seg & (labeled_pool | (halt_st_arr == "resumed_open_exit")) & np.isfinite(ret_halt_arr)
        sens_vals = ret_halt_arr[sens_mask]
        res_only = ret_halt_arr[m_seg & (halt_st_arr == "resumed_open_exit") & np.isfinite(ret_halt_arr)]
        excl_rows.append({
            "dimension": dim,
            "segment": seg,
            "pool_rows": tot_n,
            "included_rows": inc_n,
            "pre_exit_gap_n": pre_g,
            "pre_exit_bad_bar_n": pre_b,
            "entry_invalid_n": ent_bad,
            "delayed_resume_n": dly_n,
            "incomplete_window_n": incomp_n,
            "insufficient_future_n": insuf_n,
            "tail_right_censored_n": tc_n,
            "other_excluded_n": other_n,
            "bucket_closure_diff": closure_diff,
            "pre_exit_data_excl_rate": float((pre_g + pre_b + ent_bad + dly_n) / tot_n),
            "total_excl_rate": float((tot_n - inc_n) / tot_n),
            "post_gap_retained_n": int((m_seg & labeled_pool & (ch_fw_status == "gap_after_exit")).sum()),
            "post_bad_retained_n": int((m_seg & labeled_pool & (ch_fw_status == "bad_bar_after_exit")).sum()),
            "resumed_halt_sensitivity_n": res_n,
            "still_halted_unobserved_n": unres_n,
            "strict_cond_gross_mean": float(np.nanmean(cond_vals)) if cond_vals.size else np.nan,
            "halt_resume_only_mean": float(np.nanmean(res_only)) if res_only.size else np.nan,
            "combined_sensitivity_gross_mean": float(np.nanmean(sens_vals)) if sens_vals.size else np.nan,
        })
    excl_audit_df = pd.DataFrame(excl_rows)
    exclusion_audit_closed_all = bool(
        not excl_audit_df.empty and (excl_audit_df["bucket_closure_diff"] == 0).all()
    )
    exclusion_audit_zero_other = bool(other_excluded_count == 0)

    unique_dates = sorted({d for d in panel.loc[labeled_pool, "trade_date"].tolist() if d is not None})
    folds = _build_expanding_folds(unique_dates, n_folds=n_folds, min_train_frac=0.45)

    pbar.total = max(pbar.current + 1, 6 + (len(folds) * len(indiv_backends)) + len(indiv_backends) + 3)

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
    y_mfe_exit_all = ch_lbl["mfe_until_exit"]
    y_mae_exit_all = ch_lbl["mae_until_exit"]
    y_mfe_full_all = ch_lbl["mfe_full_horizon"]
    y_mae_full_all = ch_lbl["mae_full_horizon"]
    full_ok_all = ch_lbl["full_window_complete"]
    full_status_all = ch_lbl["full_window_status"]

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
            pbar.advance(len(indiv_backends), f"跳过样本不足折 {fi}/{len(folds)}", force=True)
            continue

        prep = _FoldPreprocessor()
        X_tr = prep.fit_transform(X_all[tr_idx])
        X_te = prep.transform(X_all[te_idx])
        reg_mask_fold = regime_mask_all[prep.keep_mask] if prep.keep_mask is not None else regime_mask_all
        w_tr = _compute_sample_weights(codes[tr_idx], sidxs[tr_idx], tdates[tr_idx], horizon)
        cls_mask_tr = is_full_ch[tr_idx]
        te_dates = tdates[te_idx]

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
            "exit_price": ch_lbl["exit_price"][te_idx],
            "stock_code": codes[te_idx],
            "raw_close": rc[te_idx],
            "amount": amt[te_idx],
            "vr20_mean": vr20_m[te_idx],
            "ret_5d": ret5[te_idx],
            "range_20_prev": rng20[te_idx],
            "mkt_ew_ret_20d": pd.to_numeric(panel["mkt_ew_ret_20d"], errors="coerce").to_numpy(dtype="float64")[te_idx] if "mkt_ew_ret_20d" in panel.columns else np.full(te_idx.size, np.nan, dtype="float64"),
            "mkt_breadth_above_ma20": pd.to_numeric(panel["mkt_breadth_above_ma20"], errors="coerce").to_numpy(dtype="float64")[te_idx] if "mkt_breadth_above_ma20" in panel.columns else np.full(te_idx.size, np.nan, dtype="float64"),
            "chandelier_ret": y_ret_all[te_idx],
            "chandelier_hold": ch_lbl["holding_sessions"][te_idx],
            "chandelier_reason": ch_lbl["exit_reason"][te_idx],
            "full_window_complete": full_ok_all[te_idx],
            "full_window_status": full_status_all[te_idx],
            "fixed_tb_ret": np.where(is_comp_tb[te_idx], tb_lbl["gross_return"][te_idx], np.nan),
            "fixed_tb_hold": tb_hold_te,
            "mfe_until_exit": y_mfe_exit_all[te_idx],
            "mae_until_exit": y_mae_exit_all[te_idx],
            "mfe_full_horizon": y_mfe_full_all[te_idx],
            "mae_full_horizon": y_mae_full_all[te_idx],
            "mfe": y_mfe_full_all[te_idx],
            "mae": y_mae_full_all[te_idx],
            "y_surge_20": np.where(full_ok_all[te_idx], y_s20_all[te_idx].astype("float64"), np.nan),
            "y_surge_30": np.where(full_ok_all[te_idx], y_s30_all[te_idx].astype("float64"), np.nan),
            "y_crash_15": np.where(full_ok_all[te_idx], y_crash_all[te_idx].astype("float64"), np.nan),
            "is_rule_g": rule_g_mask[te_idx],
        })
        oos_base_frames.append(base_df)

        fold_model_scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for b_i, bname_run in enumerate(indiv_backends):
            pbar.set(pbar.current, f"折 {fi}/{len(folds)} 训练+置换评估 · {_backend_display_zh(bname_run)} ({tr_idx.size:,}→{te_idx.size:,})...", force=True)
            p_ret_te, p_s20_te, p_cr_te, imp_f = _fit_predict_heads(
                bname_run, X_tr, y_ret_all[tr_idx], y_s20_all[tr_idx], y_crash_all[tr_idx],
                w_tr, X_te, seed=seed + fi * 13 + b_i,
                cls_mask_tr=cls_mask_tr, y_ret_eval=y_ret_all[te_idx],
                eval_dates=te_dates, regime_mask=reg_mask_fold,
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
                "entry_route": np.where(p_cr_te >= crash_route_threshold, "启发式回踩提示(未自动执行C)", "T+1开盘+移动止盈"),
            }))
            pbar.advance(1, f"完成折 {fi}/{len(folds)} · {_backend_display_zh(bname_run)}", force=True)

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
                "entry_route": np.where(ens_cr >= crash_route_threshold, "启发式回踩提示(未自动执行C)", "T+1开盘+移动止盈"),
            }))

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
        ic_stats = _compute_daily_rank_ic_stats(p_ret_pri, y_ret_all[te_idx], te_dates, seed=seed + fi)

        frow: dict[str, Any] = {
            "fold": fi,
            "backend": primary_backend,
            "train_end": str(tr_end),
            "test_start": str(te_start),
            "test_end": str(te_end),
            "train_n": int(tr_idx.size),
            "test_n": int(te_idx.size),
            "topk_n": int(len(topk_df)),
            "rank_ic_spearman": ic_stats["daily_ic_mean"],
            "rank_ic_daily_mean": ic_stats["daily_ic_mean"],
            "rank_ic_daily_median": ic_stats["daily_ic_median"],
            "rank_ic_pos_rate": ic_stats["daily_ic_pos_rate"],
            "rank_ic_days_n": int(ic_stats["daily_ic_days_n"]),
            "rank_ic_ci95_lo": ic_stats["daily_ic_ci95_lo"],
            "rank_ic_ci95_hi": ic_stats["daily_ic_ci95_hi"],
            "rank_ic_pooled_spearman": ic_stats["pooled_spearman"],
            "topk_chandelier_gross_mean": topk_ch,
            "topk_fixed_tb_gross_mean": topk_tb,
            "topk_surge20_rate": float(np.nanmean(topk_df["y_surge_20"])) if not topk_df.empty and topk_df["y_surge_20"].notna().any() else np.nan,
            "topk_surge30_rate": float(np.nanmean(topk_df["y_surge_30"])) if not topk_df.empty and topk_df["y_surge_30"].notna().any() else np.nan,
            "pool_chandelier_gross_mean": base_ch,
            "rule_g_fixed_tb_gross_mean": g_tb,
            "excess_vs_pool_pp": (topk_ch - base_ch) if np.isfinite(topk_ch) else np.nan,
        }
        for m_name in models_to_eval:
            f_ic_m = _compute_daily_rank_ic_stats(fold_model_scores[m_name][0], y_ret_all[te_idx], te_dates, seed=seed + fi)
            frow[f"{m_name}_daily_ic"] = f_ic_m["daily_ic_mean"]
            if m_name != primary_backend:
                f_m = base_df.copy()
                f_m["sc"] = fold_model_scores[m_name][3]
                tk_m = f_m.sort_values(["signal_date", "sc"], ascending=[True, False]).groupby("signal_date", sort=False).head(top_k_daily)
                frow[f"{m_name}_chandelier_mean"] = float(tk_m["chandelier_ret"].mean()) if not tk_m.empty else np.nan
        fold_rows.append(frow)

    # Fit final models on ALL purged labeled rows to score latest trading day consensus signals.
    latest_preds = pd.DataFrame()
    latest_ledger_df = pd.DataFrame()
    if latest_pool_idx.size > 0 and np.flatnonzero(labeled_pool).size >= 30:
        all_tr_idx = np.flatnonzero(labeled_pool)
        cls_mask_all = is_full_ch[all_tr_idx]
        prep_f = _FoldPreprocessor()
        Xf_tr = prep_f.fit_transform(X_all[all_tr_idx])
        Xf_lat = prep_f.transform(X_all[latest_pool_idx])
        wf_tr = _compute_sample_weights(codes[all_tr_idx], sidxs[all_tr_idx], tdates[all_tr_idx], horizon)
        lat_models: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for b_i, bname_run in enumerate(indiv_backends):
            pbar.set(pbar.current, f"全量重训最新日打分 · {_backend_display_zh(bname_run)}...", force=True)
            pl_ret, pl_s20, pl_cr, _ = _fit_predict_heads(
                bname_run, Xf_tr, y_ret_all[all_tr_idx], y_s20_all[all_tr_idx], y_crash_all[all_tr_idx],
                wf_tr, Xf_lat, seed=seed + 100 + b_i, cls_mask_tr=cls_mask_all,
            )
            l_sc = _xs_zscore(pl_ret) + 0.60 * _xs_zscore(pl_s20) - 0.50 * _xs_zscore(pl_cr)
            lat_models[bname_run] = (pl_ret, pl_s20, pl_cr, l_sc)
            pbar.advance(1, f"完成最新日打分 · {_backend_display_zh(bname_run)}", force=True)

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
            "entry_route": np.where(p_cr_l >= crash_route_threshold, "启发式回踩提示(未自动执行C)", "T+1开盘+移动止盈"),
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
        latest_full = pd.DataFrame(lat_dict).sort_values("ml_alpha_score", ascending=False).reset_index(drop=True)
        latest_full["ml_rank"] = np.arange(1, len(latest_full) + 1)
        # Build FULL union of Ensemble Top-K and every backend's Top-K BEFORE Top-100 UI truncation!
        union_mask = latest_full["ml_rank"] <= max(1, int(top_k_daily))
        for bname_run in indiv_backends:
            rc_col = f"rank_{bname_run}"
            if rc_col in latest_full.columns:
                union_mask = union_mask | (pd.to_numeric(latest_full[rc_col], errors="coerce") <= max(1, int(top_k_daily)))
        latest_ledger_df = latest_full.loc[union_mask].reset_index(drop=True)
        latest_preds = latest_full.head(100).reset_index(drop=True)
    else:
        pbar.advance(len(indiv_backends), "跳过最新日打分", force=True)

    pbar.advance(1, "执行公平 MTM 组合回测与 200 种子随机基准...", force=True)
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
    all_daily_attr: list[pd.DataFrame] = []
    all_daily_pos_pnl: list[pd.DataFrame] = []
    liq_rows: list[dict[str, Any]] = []
    top10_mfe_recall_by_model: dict[str, float] = {}
    top10_real_recall_by_model: dict[str, float] = {}
    port_mfe_cap_by_model: dict[str, float] = {}
    port_real_cap_by_model: dict[str, float] = {}
    calibration_report: dict[str, dict[str, Any]] = {}
    random_baseline_200seed: dict[str, Any] = {}
    overall_daily_ic: dict[str, Any] = {}
    model_minus_rand_info: dict[str, dict[str, float | None]] = {}
    model_minus_rand_tb_info: dict[str, dict[str, float | None]] = {}
    random_baseline_200seed_fixed_tb: dict[str, Any] = {}
    random_baseline_200seed_rule_g_order_fixed_tb: dict[str, Any] = {}
    random_baseline_200seed_cap_matched_fixed_tb: dict[str, Any] = {}
    random_baseline_200seed_rule_g_topk_fixed_tb: dict[str, Any] = {}
    nav_bridge_audit: dict[str, dict[str, Any]] = {}
    portfolio_block_bootstrap: dict[str, dict[str, Any]] = {}
    paired_block_bootstrap_diff: dict[str, dict[str, Any]] = {}
    fixed_tb_label_audit: dict[str, dict[str, Any]] = {}
    rule_g_decomposed_comparison: dict[str, Any] = {}
    trade_dedup_audit: dict[str, Any] = {}
    market_regime_comparison: list[dict[str, Any]] = []
    ensemble_diagnostics: dict[str, Any] = {}

    if not oos_base.empty:
        min_oos_d = min(oos_base["signal_date"])
        max_exit_candidates = [d for d in oos_base["exit_date"].tolist() if d is not None and pd.notna(d)]
        max_tb_ex = [d for d in oos_base["fixed_tb_exit_date"].tolist() if d is not None and pd.notna(d)]
        max_oos_d = max(max_exit_candidates + max_tb_ex + list(oos_base["signal_date"].unique()))
        all_dates = sorted({d for d in panel["trade_date"].unique().tolist() if d is not None and min_oos_d <= d <= max_oos_d})

        # Overall daily XS Rank IC (multi-block CI: 5/10/20/30, conservative primary=30) & calibration.
        for m_name in models_to_eval:
            mdf = oos_by_model[m_name]
            if m_name == primary_backend:
                overall_daily_ic = _compute_daily_rank_ic_stats(
                    mdf["pred_chandelier_ret"].to_numpy(dtype="float64"),
                    mdf["chandelier_ret"].to_numpy(dtype="float64"),
                    mdf["signal_date"].to_numpy(dtype=object),
                    block_len=30,
                    block_lengths=(5, 10, 20, 30),
                    seed=seed,
                )
            full_sub = mdf[mdf["full_window_complete"]]
            calibration_report[m_name] = {
                "p_crash15": _binary_calibration_stats(
                    full_sub["y_crash_15"].to_numpy(dtype="float64"),
                    full_sub["pred_p_crash15"].to_numpy(dtype="float64"),
                    threshold=crash_route_threshold,
                ),
                "p_surge20": _binary_calibration_stats(
                    full_sub["y_surge_20"].to_numpy(dtype="float64"),
                    full_sub["pred_p_surge20"].to_numpy(dtype="float64"),
                    threshold=0.35,
                ),
            }

        # Distinguish Top-10 daily candidate tail recall vs TRUE executed portfolio tail capture.
        full_mfe_vals = oos_base["mfe_full_horizon"].to_numpy(dtype="float64")
        fin_mfe = full_mfe_vals[np.isfinite(full_mfe_vals)]
        mfe_p99 = float(np.percentile(fin_mfe, 99.0)) if fin_mfe.size else np.nan
        top1_mfe_tot = int(np.sum(fin_mfe >= mfe_p99)) if np.isfinite(mfe_p99) else 0

        ret_vals = oos_base["chandelier_ret"].to_numpy(dtype="float64")
        fin_ret = ret_vals[np.isfinite(ret_vals)]
        ret_p99 = float(np.percentile(fin_ret, 99.0)) if fin_ret.size else np.nan
        top1_ret_tot = int(np.sum(fin_ret >= ret_p99)) if np.isfinite(ret_p99) else 0

        topk_by_model: dict[str, pd.DataFrame] = {}
        top10_by_model: dict[str, pd.DataFrame] = {}
        for m_name in models_to_eval:
            ranked = oos_by_model[m_name].sort_values(["signal_date", "ml_alpha_score"], ascending=[True, False])
            topk_by_model[m_name] = ranked.groupby("signal_date", sort=False).head(top_k_daily)
            top10_by_model[m_name] = ranked.groupby("signal_date", sort=False).head(max(10, top_k_daily))
            if top1_mfe_tot > 0:
                mv = top10_by_model[m_name]["mfe_full_horizon"].to_numpy(dtype="float64")
                top10_mfe_recall_by_model[m_name] = float(np.sum(np.isfinite(mv) & (mv >= mfe_p99)) / top1_mfe_tot)
            if top1_ret_tot > 0:
                rv = top10_by_model[m_name]["chandelier_ret"].to_numpy(dtype="float64")
                top10_real_recall_by_model[m_name] = float(np.sum(np.isfinite(rv) & (rv >= ret_p99)) / top1_ret_tot)

        base_oos = oos_by_model[primary_backend]
        g_oos = base_oos[base_oos["is_rule_g"]].copy()
        g_topk = (
            g_oos.sort_values(["signal_date", "vr20_mean", "stock_code"], ascending=[True, False, True])
            .groupby("signal_date", sort=False)
            .head(top_k_daily)
            if not g_oos.empty
            else g_oos.iloc[0:0].copy()
        )
        g_valid_tb = (
            g_oos.dropna(subset=["fixed_tb_ret", "fixed_tb_hold", "signal_date"])
            if not g_oos.empty
            else g_oos.iloc[0:0].copy()
        )
        # Match FULL eligible Rule G candidate counts per day (pre-drop) so random baselines share the exact same timing!
        g_raw_daily_counts: dict[date, int] = (
            {d_k: int(cnt) for d_k, cnt in g_oos.dropna(subset=["signal_date"]).groupby("signal_date").size().items()}
            if not g_oos.empty
            else {}
        )
        g_tb_daily_counts: dict[date, int] = (
            {d_k: int(cnt) for d_k, cnt in g_valid_tb.groupby("signal_date").size().items()}
            if not g_valid_tb.empty
            else {}
        )

        # Build MTM close lookup covering entire OOS pool so 200-seed random distribution & liq tiers are exact.
        all_pool_codes = set(base_oos["stock_code"].astype(str).unique().tolist())
        mtm_closes = _build_mtm_closes(panel, all_pool_codes, min_oos_d)

        # All 200-seed random baselines use selection_timing="rank_topk_first_then_drop_invalid" to match ML/Rule G!
        random_baseline_200seed, med_rand_seed, rep_rand_tk, rand_all_rets = _simulate_random_mtm_distribution(
            base_oos, all_dates, mtm_closes,
            ret_col="chandelier_ret", hold_col="chandelier_hold", exit_date_col="exit_date",
            top_k_daily=top_k_daily, max_slots=max_slots, n_seeds=200, base_seed=seed + 1000,
            selection_timing="rank_topk_first_then_drop_invalid",
        )
        random_baseline_200seed_fixed_tb, med_rand_seed_tb, rep_rand_tk_tb, rand_all_rets_tb = _simulate_random_mtm_distribution(
            base_oos, all_dates, mtm_closes,
            ret_col="fixed_tb_ret", hold_col="fixed_tb_hold", exit_date_col="fixed_tb_exit_date",
            top_k_daily=top_k_daily, max_slots=max_slots, n_seeds=200, base_seed=seed + 2000,
            selection_timing="rank_topk_first_then_drop_invalid",
        )
        # Decomposed observational controls for Rule_G_FixedTB (full eligible queue, NO daily Top-5 cap):
        # 1) Inside Rule G pool with random order (isolates VR20 ranking vs Rule_G_FixedTB).
        random_baseline_200seed_rule_g_order_fixed_tb, med_g_ord_seed, rep_g_ord_tb, rand_g_ord_rets = _simulate_random_mtm_distribution(
            g_oos, all_dates, mtm_closes,
            ret_col="fixed_tb_ret", hold_col="fixed_tb_hold", exit_date_col="fixed_tb_exit_date",
            top_k_daily=top_k_daily, max_slots=max_slots, n_seeds=200, base_seed=seed + 3000,
            daily_cap_by_date=g_raw_daily_counts,
            selection_timing="rank_topk_first_then_drop_invalid",
        )
        # 2) Broad OOS pool matched to Rule G's exact daily candidate counts (compare vs Rule_G_Pool_Random_Order for PURE filter alpha,
        #    and vs Rule_G_FixedTB for COMBINED filter + VR20 ordering alpha).
        random_baseline_200seed_cap_matched_fixed_tb, med_cap_seed, rep_cap_tb, rand_cap_rets = _simulate_random_mtm_distribution(
            base_oos, all_dates, mtm_closes,
            ret_col="fixed_tb_ret", hold_col="fixed_tb_hold", exit_date_col="fixed_tb_exit_date",
            top_k_daily=top_k_daily, max_slots=max_slots, n_seeds=200, base_seed=seed + 4000,
            daily_cap_by_date=g_raw_daily_counts,
            selection_timing="rank_topk_first_then_drop_invalid",
        )
        # 3) Inside Rule G pool capped at daily Top-K random selection (isolates VR20 ordering alpha under Top-K cap).
        random_baseline_200seed_rule_g_topk_fixed_tb, med_g_tk_seed, rep_g_tk_tb, rand_g_tk_rets = _simulate_random_mtm_distribution(
            g_oos, all_dates, mtm_closes,
            ret_col="fixed_tb_ret", hold_col="fixed_tb_hold", exit_date_col="fixed_tb_exit_date",
            top_k_daily=top_k_daily, max_slots=max_slots, n_seeds=200, base_seed=seed + 5000,
            selection_timing="rank_topk_first_then_drop_invalid",
        )

        # Record Fixed-TB valid-label selection timing audit explicitly (shared by ML, Rule G, AND all random baselines).
        pool_tb_valid_n = int(base_oos[["fixed_tb_ret", "fixed_tb_hold", "signal_date"]].notna().all(axis=1).sum())

        def _tb_audit_row(sub_df: pd.DataFrame, p_tot: int, p_val: int) -> dict[str, Any]:
            tk_tot = int(len(sub_df))
            tk_val = int(sub_df[["fixed_tb_ret", "fixed_tb_hold", "signal_date"]].notna().all(axis=1).sum()) if tk_tot else 0
            return {
                "pool_total_n": p_tot,
                "pool_valid_n": p_val,
                "pool_invalid_n": int(p_tot - p_val),
                "topk_selected_n": tk_tot,
                "topk_valid_n": tk_val,
                "topk_skipped_invalid_n": int(tk_tot - tk_val),
            }

        fixed_tb_label_audit["ML_TopK_FixedTB"] = _tb_audit_row(topk_by_model[primary_backend], int(len(base_oos)), pool_tb_valid_n)
        if include_ensemble:
            for b_run in indiv_backends:
                fixed_tb_label_audit[f"{b_run}_TopK_FixedTB"] = _tb_audit_row(topk_by_model[b_run], int(len(base_oos)), pool_tb_valid_n)
        g_tb_valid_n = int(len(g_valid_tb))
        fixed_tb_label_audit["Rule_G_FixedTB"] = _tb_audit_row(g_oos, int(len(g_oos)), g_tb_valid_n)
        fixed_tb_label_audit["Rule_G_TopK_FixedTB"] = _tb_audit_row(g_topk, int(len(g_oos)), g_tb_valid_n)

        # Explicit deterministic Rule G tie-break: vr20_mean descending, stock_code ascending.
        specs: list[tuple[str, str, str, pd.DataFrame, str, str, str | None, str | None, str | None, str | None]] = []
        pri_lbl = _backend_display_zh(primary_backend)
        specs.append(("ML_TopK_Chandelier", primary_backend, f"{pri_lbl} Top{top_k_daily} + 移动止盈(无封顶)", topk_by_model[primary_backend], "chandelier_ret", "chandelier_hold", "ml_alpha_score", "stock_code", "exit_date", "exit_price"))
        specs.append(("ML_TopK_FixedTB", primary_backend, f"{pri_lbl} Top{top_k_daily} + 固定障碍(+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%)", topk_by_model[primary_backend], "fixed_tb_ret", "fixed_tb_hold", "ml_alpha_score", "stock_code", "fixed_tb_exit_date", None))
        if include_ensemble:
            for b_run in indiv_backends:
                b_lbl = _backend_display_zh(b_run)
                specs.append((f"{b_run}_TopK_Chandelier", b_run, f"{b_lbl} Top{top_k_daily} + 移动止盈(无封顶)", topk_by_model[b_run], "chandelier_ret", "chandelier_hold", "ml_alpha_score", "stock_code", "exit_date", "exit_price"))
                specs.append((f"{b_run}_TopK_FixedTB", b_run, f"{b_lbl} Top{top_k_daily} + 固定障碍(+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%)", topk_by_model[b_run], "fixed_tb_ret", "fixed_tb_hold", "ml_alpha_score", "stock_code", "fixed_tb_exit_date", None))
        specs.extend([
            ("Rule_G_Chandelier", "rule_g", "规则 G + 移动止盈(全量队列无Top-5截断, VR20排序)", g_oos, "chandelier_ret", "chandelier_hold", "vr20_mean", "stock_code", "exit_date", "exit_price"),
            ("Rule_G_FixedTB", "rule_g", f"规则 G + 固定障碍(+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%, 全量队列无Top-5截断, VR20排序)", g_oos, "fixed_tb_ret", "fixed_tb_hold", "vr20_mean", "stock_code", "fixed_tb_exit_date", None),
            ("Rule_G_TopK_Chandelier", "rule_g_topk", f"规则 G Top{top_k_daily} + 移动止盈(观测对照, VR20排序)", g_topk, "chandelier_ret", "chandelier_hold", "vr20_mean", "stock_code", "exit_date", "exit_price"),
            ("Rule_G_TopK_FixedTB", "rule_g_topk", f"规则 G Top{top_k_daily} + 固定障碍(+{int(fixed_pt*100)}%/{int(fixed_sl*100)}%, 观测对照, VR20排序)", g_topk, "fixed_tb_ret", "fixed_tb_hold", "vr20_mean", "stock_code", "fixed_tb_exit_date", None),
            ("Pool_Random_TopK_Chandelier", f"random_seed_{med_rand_seed}", f"随机等权中位种子(seed={med_rand_seed}) Top{top_k_daily} + 移动止盈(200种子精确重放)", rep_rand_tk, "chandelier_ret", "chandelier_hold", "_rand_sc", "stock_code", "exit_date", "exit_price"),
            ("Pool_Random_TopK_FixedTB", f"random_seed_{med_rand_seed_tb}", f"随机等权中位种子(seed={med_rand_seed_tb}) Top{top_k_daily} + 固定障碍(200种子精确重放)", rep_rand_tk_tb, "fixed_tb_ret", "fixed_tb_hold", "_rand_sc", "stock_code", "fixed_tb_exit_date", None),
            ("Rule_G_Pool_Random_Order_FixedTB", f"rule_g_order_seed_{med_g_ord_seed}", f"规则G池内随机排序中位种子(seed={med_g_ord_seed}) + 固定障碍(200种子精确重放)", rep_g_ord_tb, "fixed_tb_ret", "fixed_tb_hold", "_rand_sc", "stock_code", "fixed_tb_exit_date", None),
            ("Pool_Capacity_Matched_Random_FixedTB", f"cap_matched_seed_{med_cap_seed}", f"广义池等容量随机中位种子(seed={med_cap_seed}, 匹配RuleG日候选数) + 固定障碍(200种子精确重放)", rep_cap_tb, "fixed_tb_ret", "fixed_tb_hold", "_rand_sc", "stock_code", "fixed_tb_exit_date", None),
            ("Rule_G_Pool_Random_TopK_FixedTB", f"rule_g_topk_rand_seed_{med_g_tk_seed}", f"规则G池内随机Top{top_k_daily}中位种子(seed={med_g_tk_seed}) + 固定障碍(200种子精确重放)", rep_g_tk_tb, "fixed_tb_ret", "fixed_tb_hold", "_rand_sc", "stock_code", "fixed_tb_exit_date", None),
        ])

        eq_arrays_by_strategy: dict[str, np.ndarray] = {}
        stats_by_strategy: dict[str, dict[str, float]] = {}

        def _verify_full_replay(rb_dict: dict[str, Any], p_st: dict[str, float]) -> None:
            if not rb_dict:
                return
            d_ret = abs(float(p_st["total_gross_ret"]) - float(rb_dict["total_gross_ret_median_seed"]))
            d_dd = abs(float(p_st["max_dd"]) - float(rb_dict["max_dd_median_seed"]))
            d_shp = abs(float(p_st["sharpe_approx"]) - float(rb_dict["sharpe_median_seed"]))
            rb_dict["rep_seed_replay_abs_diff"] = round(d_ret, 12)
            rb_dict["rep_seed_replay_abs_diff_ret"] = round(d_ret, 12)
            rb_dict["rep_seed_replay_abs_diff_dd"] = round(d_dd, 12)
            rb_dict["rep_seed_replay_abs_diff_sharpe"] = round(d_shp, 12)
            rb_dict["rep_seed_replay_exact"] = bool(max(d_ret, d_dd, d_shp) < 1e-8)

        for s_idx_i, (key, m_src, lbl_zh, sub_df, rc_name, hc_name, sc_name, tb_name, ex_col, ex_px_col) in enumerate(specs):
            want_attr = key.endswith("_Chandelier") and key != "Pool_Random_TopK_Chandelier"
            want_pos = True
            sim_res = _simulate_slot_portfolio(
                sub_df, ret_col=rc_name, hold_col=hc_name,
                all_dates=all_dates, max_slots=max_slots, score_col=sc_name,
                tie_break_col=tb_name, mtm_closes=mtm_closes,
                entry_date_col="entry_date", exit_date_col=ex_col,
                entry_open_col="entry_open", exit_price_col=ex_px_col,
                model_source=m_src, return_trades=True,
                return_daily_attr=want_attr, return_daily_pos_pnl=want_pos,
            )
            idx_p = 3
            pstats, c_df, t_list = sim_res[0], sim_res[1], sim_res[2]
            stats_by_strategy[key] = pstats
            d_attr = sim_res[idx_p] if want_attr else []
            if want_attr:
                idx_p += 1
            d_pos = sim_res[idx_p] if want_pos else []

            # Verify exact median-seed FULL-PATH replay parity (return, max drawdown, Sharpe).
            if key == "Pool_Random_TopK_Chandelier":
                _verify_full_replay(random_baseline_200seed, pstats)
            elif key == "Pool_Random_TopK_FixedTB":
                _verify_full_replay(random_baseline_200seed_fixed_tb, pstats)
            elif key == "Rule_G_Pool_Random_Order_FixedTB":
                _verify_full_replay(random_baseline_200seed_rule_g_order_fixed_tb, pstats)
            elif key == "Pool_Capacity_Matched_Random_FixedTB":
                _verify_full_replay(random_baseline_200seed_cap_matched_fixed_tb, pstats)
            elif key == "Rule_G_Pool_Random_TopK_FixedTB":
                _verify_full_replay(random_baseline_200seed_rule_g_topk_fixed_tb, pstats)

            # Verify position-level NAV bridge identity for EVERY strategy.
            if not c_df.empty:
                eq_arr = c_df["equity"].to_numpy(dtype="float64")
                eq_arrays_by_strategy[key] = eq_arr
                nav_prev = np.concatenate([[1.0], eq_arr[:-1]])
                nav_delta = eq_arr - nav_prev
                nav_ret = nav_delta / np.maximum(nav_prev, 1e-12)
                d_val_map: dict[Any, float] = {}
                d_ret_map: dict[Any, float] = {}
                for pr in d_pos:
                    td_k = pr["trade_date"]
                    d_val_map[td_k] = d_val_map.get(td_k, 0.0) + float(pr["pnl_delta_val"])
                    d_ret_map[td_k] = d_ret_map.get(td_k, 0.0) + float(pr["pnl_contrib_ret"])
                tds_c = c_df["trade_date"].tolist()
                sum_val = np.array([d_val_map.get(td_k, 0.0) for td_k in tds_c], dtype="float64")
                sum_ret = np.array([d_ret_map.get(td_k, 0.0) for td_k in tds_c], dtype="float64")
                max_vd = float(np.max(np.abs(nav_delta - sum_val))) if tds_c else 0.0
                max_rd = float(np.max(np.abs(nav_ret - sum_ret))) if tds_c else 0.0
                esd = float(pstats.get("end_state_diff", 0.0))
                nav_bridge_audit[key] = {
                    "rows": int(len(d_pos)),
                    "max_abs_daily_val_diff": max_vd,
                    "max_abs_daily_ret_diff": max_rd,
                    "end_state_diff": esd,
                    "passed": bool(max_vd < 1e-8 and max_rd < 1e-8 and esd < 1e-8),
                }
                if key in {
                    "ML_TopK_Chandelier", "numpy_linear_TopK_Chandelier", "lightgbm_TopK_Chandelier", "sklearn_TopK_Chandelier",
                    "Rule_G_Chandelier", "Rule_G_TopK_Chandelier",
                    "ML_TopK_FixedTB", "numpy_linear_TopK_FixedTB", "lightgbm_TopK_FixedTB", "sklearn_TopK_FixedTB",
                    "Rule_G_FixedTB", "Rule_G_TopK_FixedTB",
                }:
                    portfolio_block_bootstrap[key] = _portfolio_block_bootstrap_ci(
                        eq_arr, block_len=30, n_boot=2000, block_lengths=(10, 20, 30, 60), seed=seed + 200 + s_idx_i,
                    )

            rob = _event_robustness_stats(sub_df[rc_name]) if not sub_df.empty else _event_robustness_stats(np.array([]))
            s20 = float(np.nanmean(sub_df["y_surge_20"])) if not sub_df.empty and sub_df["y_surge_20"].notna().any() else np.nan
            s30 = float(np.nanmean(sub_df["y_surge_30"])) if not sub_df.empty and sub_df["y_surge_30"].notna().any() else np.nan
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
                "surge_20_rate": s20,
                "surge_30_rate": s30,
                "portfolio_trades": pstats["trades"],
                "portfolio_total_gross_ret": pstats["total_gross_ret"],
                "portfolio_cagr_gross": pstats["cagr_gross"],
                "portfolio_max_dd": pstats["max_dd"],
                "portfolio_sharpe_approx": pstats["sharpe_approx"],
                "portfolio_win_rate": pstats["win_rate"],
                "mtm_applied": True,
            })
            if not c_df.empty:
                c_df = c_df.copy()
                c_df["strategy"] = key
                eq_curves.append(c_df)
            is_random_ctrl = (
                key.startswith("Pool_Random_")
                or key.startswith("Pool_Capacity_Matched_")
                or key.startswith("Rule_G_Pool_Random_")
            )
            if not is_random_ctrl:
                for t_rec in t_list:
                    t_rec["strategy"] = key
                    all_audit_trades.append(t_rec)
            if want_attr and d_attr:
                da_df = pd.DataFrame(d_attr)
                da_df["strategy"] = key
                all_daily_attr.append(da_df)
            if want_pos and d_pos:
                dp_df = pd.DataFrame(d_pos)
                dp_df["strategy"] = key
                all_daily_pos_pnl.append(dp_df)
            # True executed portfolio Top-1% capture (respecting Top-K, slots, cash, no duplicate holds).
            if key.endswith("_Chandelier") and key not in {"Pool_Random_TopK_Chandelier", "Rule_G_Chandelier", "Rule_G_TopK_Chandelier"}:
                m_lbl = primary_backend if key == "ML_TopK_Chandelier" else key.replace("_TopK_Chandelier", "")
                if t_list:
                    tr_mfe = np.array([float(x["mfe_full_horizon"]) if x.get("mfe_full_horizon") is not None and pd.notna(x.get("mfe_full_horizon")) else np.nan for x in t_list], dtype="float64")
                    tr_ret = np.array([float(x["gross_return"]) for x in t_list], dtype="float64")
                    if top1_mfe_tot > 0:
                        port_mfe_cap_by_model[m_lbl] = float(np.sum(np.isfinite(tr_mfe) & (tr_mfe >= mfe_p99)) / top1_mfe_tot)
                    if top1_ret_tot > 0:
                        port_real_cap_by_model[m_lbl] = float(np.sum(np.isfinite(tr_ret) & (tr_ret >= ret_p99)) / top1_ret_tot)
            # Compare total gross return against matched 200-seed random distribution percentiles.
            if random_baseline_200seed and key in {"ML_TopK_Chandelier", "numpy_linear_TopK_Chandelier", "lightgbm_TopK_Chandelier", "sklearn_TopK_Chandelier", "Rule_G_Chandelier", "Rule_G_TopK_Chandelier"}:
                rb = random_baseline_200seed
                emp_pct = float(np.mean(rand_all_rets <= float(pstats["total_gross_ret"]))) if rand_all_rets.size else np.nan
                model_minus_rand_info[key] = {
                    "empirical_percentile_vs_200seed": round(emp_pct, 4) if np.isfinite(emp_pct) else None,
                    "diff_vs_rand_median": round(float(pstats["total_gross_ret"] - rb["total_gross_ret_median"]), 5),
                    "diff_vs_rand_p95": round(float(pstats["total_gross_ret"] - rb["total_gross_ret_p95"]), 5),
                    "diff_vs_rand_p97_5": round(float(pstats["total_gross_ret"] - rb["total_gross_ret_p97_5"]), 5),
                }
            if random_baseline_200seed_fixed_tb and key in {"ML_TopK_FixedTB", "numpy_linear_TopK_FixedTB", "lightgbm_TopK_FixedTB", "sklearn_TopK_FixedTB", "Rule_G_FixedTB", "Rule_G_TopK_FixedTB"}:
                rb_tb = random_baseline_200seed_fixed_tb
                emp_pct_tb = float(np.mean(rand_all_rets_tb <= float(pstats["total_gross_ret"]))) if rand_all_rets_tb.size else np.nan
                model_minus_rand_tb_info[key] = {
                    "empirical_percentile_vs_200seed": round(emp_pct_tb, 4) if np.isfinite(emp_pct_tb) else None,
                    "diff_vs_rand_median": round(float(pstats["total_gross_ret"] - rb_tb["total_gross_ret_median"]), 5),
                    "diff_vs_rand_p95": round(float(pstats["total_gross_ret"] - rb_tb["total_gross_ret_p95"]), 5),
                    "diff_vs_rand_p97_5": round(float(pstats["total_gross_ret"] - rb_tb["total_gross_ret_p97_5"]), 5),
                }

        # Paired date-block bootstrap difference CIs (conditional on median-seed path(s)).
        paired_specs: list[tuple[str, str, str, str]] = [
            ("ML_TopK_Chandelier", "ML_TopK_Chandelier", "Pool_Random_TopK_Chandelier", "conditional_on_single_median_seed_path"),
            ("ML_TopK_FixedTB", "ML_TopK_FixedTB", "Pool_Random_TopK_FixedTB", "conditional_on_single_median_seed_path"),
            ("lightgbm_TopK_Chandelier", "lightgbm_TopK_Chandelier", "Pool_Random_TopK_Chandelier", "conditional_on_single_median_seed_path"),
            ("lightgbm_TopK_FixedTB", "lightgbm_TopK_FixedTB", "Pool_Random_TopK_FixedTB", "conditional_on_single_median_seed_path"),
            ("sklearn_TopK_Chandelier", "sklearn_TopK_Chandelier", "Pool_Random_TopK_Chandelier", "conditional_on_single_median_seed_path"),
            ("sklearn_TopK_FixedTB", "sklearn_TopK_FixedTB", "Pool_Random_TopK_FixedTB", "conditional_on_single_median_seed_path"),
            ("numpy_linear_TopK_Chandelier", "numpy_linear_TopK_Chandelier", "Pool_Random_TopK_Chandelier", "conditional_on_single_median_seed_path"),
            ("numpy_linear_TopK_FixedTB", "numpy_linear_TopK_FixedTB", "Pool_Random_TopK_FixedTB", "conditional_on_single_median_seed_path"),
            ("Rule_G_Chandelier", "Rule_G_Chandelier", "Pool_Random_TopK_Chandelier", "conditional_on_single_median_seed_path"),
            ("Rule_G_TopK_Chandelier", "Rule_G_TopK_Chandelier", "Pool_Random_TopK_Chandelier", "conditional_on_single_median_seed_path"),
            ("Rule_G_TopK_FixedTB", "Rule_G_TopK_FixedTB", "Pool_Random_TopK_FixedTB", "conditional_on_single_median_seed_path"),
            ("Rule_G_TopK_FixedTB_vs_g_random_topk", "Rule_G_TopK_FixedTB", "Rule_G_Pool_Random_TopK_FixedTB", "conditional_on_single_median_seed_path"),
            ("Rule_G_FixedTB", "Rule_G_FixedTB", "Pool_Capacity_Matched_Random_FixedTB", "conditional_on_single_median_seed_path"),
            ("Rule_G_FixedTB_vs_order_perm", "Rule_G_FixedTB", "Rule_G_Pool_Random_Order_FixedTB", "conditional_on_single_median_seed_path"),
            ("Rule_G_Filter_only_vs_cap_matched", "Rule_G_Pool_Random_Order_FixedTB", "Pool_Capacity_Matched_Random_FixedTB", "conditional_on_both_single_median_seed_paths"),
        ]
        for p_i, (out_k, s_k, b_k, cond_n) in enumerate(paired_specs):
            if s_k in eq_arrays_by_strategy and b_k in eq_arrays_by_strategy:
                paired_block_bootstrap_diff[out_k] = _paired_block_bootstrap_diff_ci(
                    eq_arrays_by_strategy[s_k],
                    eq_arrays_by_strategy[b_k],
                    benchmark_name=b_k,
                    block_len=30,
                    n_boot=2000,
                    block_lengths=(10, 20, 30, 60),
                    seed=seed + 600 + p_i,
                    conditional_note=cond_n,
                )

        def _vs_dist(ret_val: float | None, dist_d: dict[str, Any], all_rets: np.ndarray) -> dict[str, Any]:
            if ret_val is None or not dist_d or all_rets.size == 0:
                return {}
            ep = float(np.mean(all_rets <= float(ret_val)))
            return {
                "empirical_percentile_vs_200seed": round(ep, 4),
                "diff_vs_rand_median": round(float(ret_val - dist_d["total_gross_ret_median"]), 5),
                "diff_vs_rand_p95": round(float(ret_val - dist_d["total_gross_ret_p95"]), 5),
                "diff_vs_rand_p97_5": round(float(ret_val - dist_d["total_gross_ret_p97_5"]), 5),
            }

        g_ret_tb = stats_by_strategy.get("Rule_G_FixedTB", {}).get("total_gross_ret")
        gt_ret_tb = stats_by_strategy.get("Rule_G_TopK_FixedTB", {}).get("total_gross_ret")
        g_ord_med_ret = stats_by_strategy.get("Rule_G_Pool_Random_Order_FixedTB", {}).get("total_gross_ret")
        vr20_ord_full = _vs_dist(g_ret_tb, random_baseline_200seed_rule_g_order_fixed_tb, rand_g_ord_rets)
        combined_full = _vs_dist(g_ret_tb, random_baseline_200seed_cap_matched_fixed_tb, rand_cap_rets)
        filter_only_full = _vs_dist(g_ord_med_ret, random_baseline_200seed_cap_matched_fixed_tb, rand_cap_rets)
        if filter_only_full and rand_g_ord_rets.size and rand_cap_rets.size:
            filter_only_full["mean_200seed_diff"] = round(float(rand_g_ord_rets.mean() - rand_cap_rets.mean()), 5)
            filter_only_full["median_200seed_diff"] = round(float(np.median(rand_g_ord_rets) - np.median(rand_cap_rets)), 5)
        vr20_ord_topk = _vs_dist(gt_ret_tb, random_baseline_200seed_rule_g_topk_fixed_tb, rand_g_tk_rets)
        combined_topk = _vs_dist(gt_ret_tb, random_baseline_200seed_fixed_tb, rand_all_rets_tb)
        rule_g_decomposed_comparison = {
            "rule_g_queue_policy": "full_eligible_queue_no_daily_topk_cap",
            "rule_g_total_candidates": int(len(g_oos)),
            "rule_g_valid_fixed_tb_candidates": int(len(g_valid_tb)),
            "rule_g_max_daily_raw_candidates": int(max(g_raw_daily_counts.values())) if g_raw_daily_counts else 0,
            "rule_g_max_daily_valid_candidates": int(max(g_tb_daily_counts.values())) if g_tb_daily_counts else 0,
            "rule_g_fixed_tb_trades": int(stats_by_strategy.get("Rule_G_FixedTB", {}).get("trades", 0)),
            "rule_g_topk_fixed_tb_trades": int(stats_by_strategy.get("Rule_G_TopK_FixedTB", {}).get("trades", 0)),
            "vr20_ordering_alpha_full_queue": vr20_ord_full,
            "filter_alpha_pure_cap_matched": filter_only_full,
            "combined_rule_g_alpha_cap_matched": combined_full,
            "vr20_ordering_alpha_topk": vr20_ord_topk,
            "combined_rule_g_topk_vs_broad_topk": combined_topk,
            "rule_g_vs_order_perm": vr20_ord_full,
            "rule_g_vs_cap_matched": combined_full,
            "rule_g_topk_vs_broad_topk": combined_topk,
            "note": (
                "Clean 3-way decomposition (full queue, exact draw-first-then-drop-invalid timing): "
                "(1) VR20 ordering alpha = Rule_G_FixedTB vs Rule_G_Pool_Random_Order_FixedTB; "
                "(2) Pure filter alpha = Rule_G_Pool_Random_Order_FixedTB vs Pool_Capacity_Matched_Random_FixedTB; "
                "(3) Combined filter+ordering alpha = Rule_G_FixedTB vs Pool_Capacity_Matched_Random_FixedTB. "
                "Under daily Top-K cap, Rule_G_TopK_FixedTB vs Rule_G_Pool_Random_TopK_FixedTB isolates VR20 ordering."
            ),
        }

        # Causal market-regime stratification (using signal-date mkt_ew_ret_20d).
        mkt_r20 = pd.to_numeric(base_oos["mkt_ew_ret_20d"], errors="coerce").to_numpy(dtype="float64")
        reg_lbl = np.where(
            ~np.isfinite(mkt_r20), "unknown",
            np.where(mkt_r20 < -0.02, "bear_lt_-2pct", np.where(mkt_r20 > 0.02, "bull_gt_+2pct", "neutral_-2_+2pct")),
        )
        for rg_name in ("bear_lt_-2pct", "neutral_-2_+2pct", "bull_gt_+2pct"):
            rg_m = reg_lbl == rg_name
            if not rg_m.any():
                continue
            pool_rg_mean = float(np.nanmean(base_oos.loc[rg_m, "chandelier_ret"]))
            row_rg: dict[str, Any] = {
                "regime": rg_name,
                "pool_rows": int(rg_m.sum()),
                "pool_mean": round(pool_rg_mean, 5) if np.isfinite(pool_rg_mean) else None,
            }
            for m_k in models_to_eval:
                tk_rg = topk_by_model[m_k]
                tk_r20 = pd.to_numeric(tk_rg["mkt_ew_ret_20d"], errors="coerce").to_numpy(dtype="float64")
                if rg_name == "bear_lt_-2pct":
                    sm = np.isfinite(tk_r20) & (tk_r20 < -0.02)
                elif rg_name == "bull_gt_+2pct":
                    sm = np.isfinite(tk_r20) & (tk_r20 > 0.02)
                else:
                    sm = np.isfinite(tk_r20) & (tk_r20 >= -0.02) & (tk_r20 <= 0.02)
                mv_rg = float(np.nanmean(tk_rg.loc[sm, "chandelier_ret"])) if sm.any() else np.nan
                row_rg[f"{m_k}_n"] = int(sm.sum())
                row_rg[f"{m_k}_mean"] = round(mv_rg, 5) if np.isfinite(mv_rg) else None
            g_r20 = pd.to_numeric(g_oos["mkt_ew_ret_20d"], errors="coerce").to_numpy(dtype="float64")
            gm = (
                (np.isfinite(g_r20) & (g_r20 < -0.02)) if rg_name == "bear_lt_-2pct"
                else (np.isfinite(g_r20) & (g_r20 > 0.02)) if rg_name == "bull_gt_+2pct"
                else (np.isfinite(g_r20) & (g_r20 >= -0.02) & (g_r20 <= 0.02))
            )
            gv_rg = float(np.nanmean(g_oos.loc[gm, "chandelier_ret"])) if gm.any() else np.nan
            row_rg["rule_g_n"] = int(gm.sum())
            row_rg["rule_g_mean"] = round(gv_rg, 5) if np.isfinite(gv_rg) else None
            market_regime_comparison.append(row_rg)

        # Ensemble sub-model correlation, Top-K overlap, and leave-one-out MTM attribution.
        if include_ensemble and len(indiv_backends) >= 2:
            pred_corr: dict[str, dict[str, float | None]] = {}
            for a_m in indiv_backends:
                pred_corr[a_m] = {}
                sa = oos_by_model[a_m]["pred_chandelier_ret"].to_numpy(dtype="float64")
                for b_m in indiv_backends:
                    sb = oos_by_model[b_m]["pred_chandelier_ret"].to_numpy(dtype="float64")
                    c_ab = _spearman_corr_fast(sa, sb)
                    pred_corr[a_m][b_m] = round(float(c_ab), 4) if np.isfinite(c_ab) else None
            tk_sets: dict[str, set[tuple[Any, str]]] = {
                m_k: set(zip(topk_by_model[m_k]["signal_date"].tolist(), topk_by_model[m_k]["stock_code"].astype(str).tolist()))
                for m_k in models_to_eval
            }
            tk_sets["rule_g"] = set(zip(g_oos["signal_date"].tolist(), g_oos["stock_code"].astype(str).tolist()))
            overlap_mat: dict[str, dict[str, float]] = {}
            for a_k, sa_set in tk_sets.items():
                overlap_mat[a_k] = {
                    b_k: round(float(len(sa_set & sb_set) / max(1, len(sa_set))), 4)
                    for b_k, sb_set in tk_sets.items()
                }
            loo_mtm: dict[str, dict[str, float]] = {}
            for drop_m in indiv_backends:
                keep_ms = [m for m in indiv_backends if m != drop_m]
                if not keep_ms:
                    continue
                loo_df = base_oos.copy()
                loo_df["ml_alpha_score"] = np.mean(
                    [oos_by_model[km]["ml_alpha_score"].to_numpy(dtype="float64") for km in keep_ms],
                    axis=0,
                )
                loo_tk = loo_df.sort_values(["signal_date", "ml_alpha_score"], ascending=[True, False]).groupby("signal_date", sort=False).head(top_k_daily)
                ls, _ = _simulate_slot_portfolio(
                    loo_tk, ret_col="chandelier_ret", hold_col="chandelier_hold",
                    all_dates=all_dates, max_slots=max_slots, score_col="ml_alpha_score",
                    tie_break_col="stock_code", mtm_closes=mtm_closes,
                    entry_date_col="entry_date", exit_date_col="exit_date",
                    entry_open_col="entry_open", exit_price_col="exit_price",
                )
                loo_mtm[f"drop_{drop_m}"] = {
                    "kept_models": "+".join(keep_ms),
                    "trades": int(ls["trades"]),
                    "total_gross_ret": round(float(ls["total_gross_ret"]), 5),
                    "max_dd": round(float(ls["max_dd"]), 5),
                    "sharpe_approx": round(float(ls["sharpe_approx"]), 4),
                }
            ensemble_diagnostics = {
                "pred_corr_spearman": pred_corr,
                "topk_signal_overlap": overlap_mat,
                "leave_one_out_mtm": loo_mtm,
            }

        # Event-level summary across ALL pool rows (clearly marked non-portfolio).
        rob_pool = _event_robustness_stats(base_oos["chandelier_ret"])
        comp_rows.append({
            "strategy": "Pool_All_Event_Stats",
            "label_zh": "全流动池事件统计(非组合)",
            "signal_n": int(len(base_oos)),
            "event_gross_mean": rob_pool["mean"],
            "event_gross_median": rob_pool["median"],
            "event_gross_trim1_mean": rob_pool["trim1_mean"],
            "event_gross_trim5_mean": rob_pool["trim5_mean"],
            "win_rate_event": rob_pool["win_rate"],
            "p10_gross_ret": rob_pool["p10"],
            "p90_gross_ret": rob_pool["p90"],
            "max_single_trade_ret": rob_pool["max"],
            "min_single_trade_ret": rob_pool["min"],
            "surge_20_rate": float(np.nanmean(base_oos["y_surge_20"])) if base_oos["y_surge_20"].notna().any() else np.nan,
            "surge_30_rate": float(np.nanmean(base_oos["y_surge_30"])) if base_oos["y_surge_30"].notna().any() else np.nan,
            "portfolio_trades": 0,
            "portfolio_total_gross_ret": np.nan,
            "portfolio_cagr_gross": np.nan,
            "portfolio_max_dd": np.nan,
            "portfolio_sharpe_approx": np.nan,
            "portfolio_win_rate": np.nan,
            "mtm_applied": False,
        })

        # Liquidity tier robustness diagnostics (event stats + standalone MTM slot portfolio per tier!).
        pbar.advance(1, "生成流动性分层、完整逐股归因与排除率审计报告...", force=True)
        for tier_lbl, floor_hkd in LIQUIDITY_TIER_FLOORS:
            for m_name in models_to_eval:
                m_sub = oos_by_model[m_name]
                m_sub = m_sub[m_sub["amount"] >= floor_hkd]
                tk_sub = m_sub.sort_values(["signal_date", "ml_alpha_score"], ascending=[True, False]).groupby("signal_date", sort=False).head(top_k_daily)
                rob_c = _event_robustness_stats(tk_sub["chandelier_ret"]) if not tk_sub.empty else _event_robustness_stats(np.array([]))
                rob_t = _event_robustness_stats(tk_sub["fixed_tb_ret"]) if not tk_sub.empty else _event_robustness_stats(np.array([]))
                lp_stats, _ = _simulate_slot_portfolio(
                    tk_sub, ret_col="chandelier_ret", hold_col="chandelier_hold",
                    all_dates=all_dates, max_slots=max_slots, score_col="ml_alpha_score",
                    tie_break_col="stock_code", mtm_closes=mtm_closes,
                    entry_date_col="entry_date", exit_date_col="exit_date",
                    entry_open_col="entry_open",
                )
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
                    "surge_20_rate": float(np.nanmean(tk_sub["y_surge_20"])) if not tk_sub.empty and tk_sub["y_surge_20"].notna().any() else np.nan,
                    "surge_30_rate": float(np.nanmean(tk_sub["y_surge_30"])) if not tk_sub.empty and tk_sub["y_surge_30"].notna().any() else np.nan,
                    "portfolio_trades": lp_stats["trades"],
                    "portfolio_total_gross_ret": lp_stats["total_gross_ret"],
                    "portfolio_max_dd": lp_stats["max_dd"],
                    "portfolio_sharpe_approx": lp_stats["sharpe_approx"],
                })
            g_sub = g_oos[g_oos["amount"] >= floor_hkd]
            rob_gc = _event_robustness_stats(g_sub["chandelier_ret"]) if not g_sub.empty else _event_robustness_stats(np.array([]))
            rob_gt = _event_robustness_stats(g_sub["fixed_tb_ret"]) if not g_sub.empty else _event_robustness_stats(np.array([]))
            gp_stats, _ = _simulate_slot_portfolio(
                g_sub, ret_col="chandelier_ret", hold_col="chandelier_hold",
                all_dates=all_dates, max_slots=max_slots, score_col="vr20_mean",
                tie_break_col="stock_code", mtm_closes=mtm_closes,
                entry_date_col="entry_date", exit_date_col="exit_date",
                entry_open_col="entry_open",
            )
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
                "surge_20_rate": float(np.nanmean(g_sub["y_surge_20"])) if not g_sub.empty and g_sub["y_surge_20"].notna().any() else np.nan,
                "surge_30_rate": float(np.nanmean(g_sub["y_surge_30"])) if not g_sub.empty and g_sub["y_surge_30"].notna().any() else np.nan,
                "portfolio_trades": gp_stats["trades"],
                "portfolio_total_gross_ret": gp_stats["total_gross_ret"],
                "portfolio_max_dd": gp_stats["max_dd"],
                "portfolio_sharpe_approx": gp_stats["sharpe_approx"],
            })
    else:
        pbar.advance(1, "无可用 OOS 样本，跳过分层统计...", force=True)

    comp_df = pd.DataFrame(comp_rows)
    eq_df = pd.concat(eq_curves, ignore_index=True) if eq_curves else pd.DataFrame(columns=["trade_date", "equity", "active_slots", "strategy"])
    trades_df = pd.DataFrame(all_audit_trades)
    if not trades_df.empty:
        trades_df = trades_df.sort_values(["strategy", "portfolio_pnl_contrib"], ascending=[True, False]).reset_index(drop=True)
        pair_strats: dict[tuple[str, str], set[str]] = {}
        strat_pair_sets: dict[str, set[tuple[str, str]]] = {}
        for sd_v, sc_v, st_v in zip(
            trades_df["signal_date"].astype(str).tolist(),
            trades_df["stock_code"].astype(str).tolist(),
            trades_df["strategy"].astype(str).tolist(),
        ):
            pk = (sd_v, sc_v)
            pair_strats.setdefault(pk, set()).add(st_v)
            strat_pair_sets.setdefault(st_v, set()).add(pk)
        sorted_st = sorted(strat_pair_sets.keys())
        pw_ov: dict[str, dict[str, dict[str, Any]]] = {}
        for sa in sorted_st:
            set_a = strat_pair_sets[sa]
            pw_ov[sa] = {}
            for sb in sorted_st:
                set_b = strat_pair_sets[sb]
                inter_n = len(set_a & set_b)
                union_n = len(set_a | set_b)
                pw_ov[sa][sb] = {
                    "shared_pairs": int(inter_n),
                    "jaccard": round(float(inter_n / union_n), 4) if union_n else 0.0,
                    "pct_of_a": round(float(inter_n / len(set_a)), 4) if set_a else 0.0,
                }
        trade_dedup_audit = {
            "total_trade_rows": int(len(trades_df)),
            "unique_signal_code_pairs": int(len(pair_strats)),
            "pairs_in_2plus_strategies": int(sum(1 for ss in pair_strats.values() if len(ss) >= 2)),
            "strategies_included": sorted_st,
            "pairwise_trade_overlap": pw_ov,
        }
    else:
        trade_dedup_audit = {
            "total_trade_rows": 0,
            "unique_signal_code_pairs": 0,
            "pairs_in_2plus_strategies": 0,
            "strategies_included": [],
            "pairwise_trade_overlap": {},
        }
    attr_df = pd.concat(all_daily_attr, ignore_index=True) if all_daily_attr else pd.DataFrame(
        columns=["trade_date", "equity", "daily_ret", "active_slots", "realized_exits_n", "top_contrib_code", "top_contrib_pnl", "active_codes", "strategy"]
    )
    pos_pnl_df = pd.concat(all_daily_pos_pnl, ignore_index=True) if all_daily_pos_pnl else pd.DataFrame(
        columns=[
            "trade_date", "signal_date", "stock_code", "model_source", "entry_date", "exit_date",
            "entry_open", "exit_price", "exit_reason", "prev_val", "cur_val", "realized_exit_val",
            "pnl_delta_val", "pnl_contrib_ret", "portfolio_cash_end", "portfolio_open_val_end",
            "portfolio_nav_end", "is_exit_day", "mtm_data_status", "cost_model", "strategy",
        ]
    )
    liq_df = pd.DataFrame(liq_rows)

    # Unified within-date OOS permutation importance averaged across backends.
    imp_by_model: dict[str, np.ndarray] = {}
    imp_avg = np.zeros(len(feat_cols), dtype="float64")
    imp_models = 0
    for b_run in indiv_backends:
        if imp_counts[b_run] > 0:
            vec = imp_accums[b_run] / float(imp_counts[b_run])
            imp_by_model[b_run] = vec
            imp_avg += vec
            imp_models += 1
        else:
            imp_by_model[b_run] = np.zeros(len(feat_cols), dtype="float64")
    if imp_models > 0:
        imp_avg = imp_avg / float(imp_models)
    is_xs = np.array([c not in MARKET_REGIME_FEATURES for c in feat_cols], dtype=bool)
    xs_sum = float(imp_avg[is_xs].sum()) if is_xs.any() else 0.0
    xs_norm = np.where(is_xs, imp_avg / max(xs_sum, 1e-12), 0.0) if xs_sum > 0 else np.zeros(len(feat_cols), dtype="float64")
    imp_dict: dict[str, Any] = {
        "feature": feat_cols,
        "label_zh": [ML_FEATURE_LABELS_ZH.get(c, c) for c in feat_cols],
        "feature_scope": ["cross_sectional" if x else "market_regime" for x in is_xs],
        "importance_method": "within_date_xs_permutation_spearman",
        "importance": imp_avg,
        "xs_importance": xs_norm,
    }
    for b_run in indiv_backends:
        imp_dict[f"imp_{b_run}"] = imp_by_model[b_run]
    imp_df = pd.DataFrame(imp_dict).sort_values(["feature_scope", "importance"], ascending=[True, False]).reset_index(drop=True)

    _atomic_write_csv(comp_df, out_dir / "ml_model_comparison.csv")
    _atomic_write_csv(fold_df_out, out_dir / "ml_fold_metrics.csv")
    _atomic_write_csv(imp_df, out_dir / "ml_feature_importance.csv")
    _atomic_write_csv(latest_preds, out_dir / "ml_latest_signals.csv")
    _atomic_write_csv(eq_df, out_dir / "ml_equity_curve.csv")
    _atomic_write_csv(trades_df, out_dir / "ml_oos_trades.csv")
    _atomic_write_csv(attr_df, out_dir / "ml_daily_attribution.csv")
    _atomic_write_csv(pos_pnl_df, out_dir / "ml_daily_position_pnl.csv")
    _atomic_write_csv(excl_audit_df, out_dir / "ml_data_exclusion_audit.csv")
    _atomic_write_csv(liq_df, out_dir / "ml_liquidity_tiers.csv")

    paper_recorded_n = 0
    if record_paper and not latest_ledger_df.empty and _panel_override is None:
        from .daily_monitor import record_ml_signals_to_ledger

        paper_recorded_n = record_ml_signals_to_ledger(
            latest_ledger_df,
            bundle_dir=bundle_dir,
            output_dir=paper_dir,
            top_k=top_k_daily,
            horizon=horizon,
            profit_take=fixed_pt,
            stop_loss=fixed_sl,
            initial_sl=initial_sl,
            ratchet_arm=ratchet_arm,
            ratchet_lock=ratchet_lock,
            trail_arm=trail_arm,
            trail_pct=trail_pct,
            max_entry_session_gap=max_entry_session_gap,
            include_fixed_tb=True,
            refresh_summary=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    ch_row = comp_df[comp_df["strategy"] == "ML_TopK_Chandelier"]
    tb_row = comp_df[comp_df["strategy"] == "ML_TopK_FixedTB"]
    g_row = comp_df[comp_df["strategy"] == "Rule_G_FixedTB"]
    pri_t10_mfe = top10_mfe_recall_by_model.get(primary_backend, np.nan)
    pri_t10_real = top10_real_recall_by_model.get(primary_backend, np.nan)
    pri_port_mfe = port_mfe_cap_by_model.get(primary_backend, np.nan)
    pri_port_real = port_real_cap_by_model.get(primary_backend, np.nan)
    mean_daily_ic = overall_daily_ic.get("daily_ic_mean", np.nan)
    if (mean_daily_ic is None or not np.isfinite(mean_daily_ic)) and not fold_df_out.empty and fold_df_out["rank_ic_daily_mean"].notna().any():
        mean_daily_ic = float(fold_df_out["rank_ic_daily_mean"].mean())

    ic_sum_json: dict[str, Any] = {}
    for k, v in overall_daily_ic.items():
        if isinstance(v, dict):
            ic_sum_json[k] = v
        elif v is None or not np.isfinite(float(v)):
            ic_sum_json[k] = None
        else:
            ic_sum_json[k] = round(float(v), 5)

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
        "importance_method": "within_date_xs_permutation_spearman",
        "rule_g_sort_policy": "vr20_mean_desc_code_asc",
        "max_entry_session_gap": int(max_entry_session_gap),
        "delayed_resume_excluded_count": delayed_resume_excluded_count,
        "tail_right_censored_excluded_count": tail_right_censored_excluded_count,
        "early_exit_post_halt_or_gap_retained_count": early_exit_post_halt_or_gap_retained_count,
        "early_exit_post_bad_bar_retained_count": early_exit_post_bad_bar_retained_count,
        "early_exit_post_bad_retained_count": early_exit_post_bad_retained_count,
        "pre_exit_gap_excluded_count": pre_exit_gap_excluded_count,
        "pre_exit_bad_bar_excluded_count": pre_exit_bad_bar_excluded_count,
        "entry_invalid_excluded_count": entry_invalid_excluded_count,
        "incomplete_window_excluded_count": incomplete_window_excluded_count,
        "insufficient_future_excluded_count": insufficient_future_excluded_count,
        "other_excluded_count": other_excluded_count,
        "other_excluded_reasons": other_excluded_reasons,
        "exclusion_audit_closed_all": exclusion_audit_closed_all,
        "exclusion_audit_arithmetic_closed_all": exclusion_audit_closed_all,
        "exclusion_audit_zero_other": exclusion_audit_zero_other,
        "fixed_tb_selection_timing": "rank_topk_first_then_drop_invalid",
        "fixed_tb_label_audit": fixed_tb_label_audit,
        "trade_dedup_audit": trade_dedup_audit,
        "feature_count": int(len(feat_cols)),
        "expected_feature_count": int(len(ALLOWED_ML_FEATURES)),
        "missing_features": missing_features,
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
        "daily_position_pnl_rows": int(len(pos_pnl_df)),
        "paper_live_recorded_count": int(paper_recorded_n),
        "paper_ledger_union_count": int(len(latest_ledger_df)),
        "latest_signal_date": str(latest_date) if latest_date is not None else "",
        "latest_scored_count": int(len(latest_preds)),
        # Explicitly distinguish Top-10 daily candidate tail recall vs executed portfolio tail capture!
        "top10_daily_potential_mfe_tail_recall": None if not np.isfinite(pri_t10_mfe) else round(float(pri_t10_mfe), 5),
        "top10_daily_realized_tail_recall": None if not np.isfinite(pri_t10_real) else round(float(pri_t10_real), 5),
        "portfolio_top1pct_potential_mfe_capture_rate": None if not np.isfinite(pri_port_mfe) else round(float(pri_port_mfe), 5),
        "portfolio_top1pct_realized_capture_rate": None if not np.isfinite(pri_port_real) else round(float(pri_port_real), 5),
        "top1pct_surge_capture_rate": None if not np.isfinite(pri_port_real) else round(float(pri_port_real), 5),
        "top10_mfe_recall_by_model": {k: round(float(v), 5) for k, v in top10_mfe_recall_by_model.items() if np.isfinite(v)},
        "top10_realized_recall_by_model": {k: round(float(v), 5) for k, v in top10_real_recall_by_model.items() if np.isfinite(v)},
        "portfolio_realized_capture_by_model": {k: round(float(v), 5) for k, v in port_real_cap_by_model.items() if np.isfinite(v)},
        "ml_chandelier_event_gross": None if ch_row.empty or not np.isfinite(ch_row.iloc[0]["event_gross_mean"]) else float(ch_row.iloc[0]["event_gross_mean"]),
        "ml_chandelier_trim1_gross": None if ch_row.empty or not np.isfinite(ch_row.iloc[0]["event_gross_trim1_mean"]) else float(ch_row.iloc[0]["event_gross_trim1_mean"]),
        "ml_fixed_tb_event_gross": None if tb_row.empty or not np.isfinite(tb_row.iloc[0]["event_gross_mean"]) else float(tb_row.iloc[0]["event_gross_mean"]),
        "rule_g_fixed_tb_event_gross": None if g_row.empty or not np.isfinite(g_row.iloc[0]["event_gross_mean"]) else float(g_row.iloc[0]["event_gross_mean"]),
        "mean_rank_ic": None if mean_daily_ic is None or not np.isfinite(mean_daily_ic) else round(float(mean_daily_ic), 5),
        "daily_ic_summary": ic_sum_json,
        "random_baseline_200seed": random_baseline_200seed,
        "random_baseline_200seed_fixed_tb": random_baseline_200seed_fixed_tb,
        "random_baseline_200seed_rule_g_order_fixed_tb": random_baseline_200seed_rule_g_order_fixed_tb,
        "random_baseline_200seed_cap_matched_fixed_tb": random_baseline_200seed_cap_matched_fixed_tb,
        "random_baseline_200seed_rule_g_topk_fixed_tb": random_baseline_200seed_rule_g_topk_fixed_tb,
        "rule_g_decomposed_comparison": rule_g_decomposed_comparison,
        "model_minus_random_total_ret": model_minus_rand_info,
        "model_minus_random_fixed_tb": model_minus_rand_tb_info,
        "nav_bridge_audit": nav_bridge_audit,
        "nav_bridge_all_passed": bool(all(v["passed"] for v in nav_bridge_audit.values())) if nav_bridge_audit else True,
        "portfolio_block_bootstrap": portfolio_block_bootstrap,
        "paired_block_bootstrap_diff": paired_block_bootstrap_diff,
        "market_regime_comparison": market_regime_comparison,
        "ensemble_diagnostics": ensemble_diagnostics,
        "calibration": calibration_report,
        "elapsed_seconds": elapsed,
        "cost_model": "gross_only_zero_cost_mandate",
    }
    _atomic_write_text(out_dir / "ml_alpha_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))

    def _fp(v: Any, signed: bool = False) -> str:
        if v is None or pd.isna(v) or not np.isfinite(float(v)):
            return "—"
        return f"{float(v) * 100:+.2f}%" if signed else f"{float(v) * 100:.2f}%"

    def _f4(v: Any) -> str:
        if v is None or pd.isna(v) or not np.isfinite(float(v)):
            return "—"
        return f"{float(v):.4f}"

    ic_str = _f4(summary["mean_rank_ic"])
    bl_pri = overall_daily_ic.get("daily_ic_block_len_primary", 30)
    ic_ci = f"[{_f4(overall_daily_ic.get('daily_ic_ci95_lo'))}, {_f4(overall_daily_ic.get('daily_ic_ci95_hi'))}]"
    models_str = " + ".join(indiv_backends) + (" → ensemble" if include_ensemble else "")
    md = [
        f"# AI 多头暴涨预测 v4.1 一致性审计报告（`{primary_backend}`）",
        "",
        f"- 数据包：`{bname}` (`{policy_ver}` / `{summary['code_commit']}`) | 耗时：**{elapsed}s** | 实际运行模型：**{models_str}**",
        f"- 执行状态机：回测与前向台账共用 `src/hkrocket/research/exits.py::simulate_ratchet_chandelier_path` 单一内核 | NAV 桥全部通过：`{summary['nav_bridge_all_passed']}`（共 `{len(nav_bridge_audit)}` 组策略） | 排除审计桶算术闭合：`{exclusion_audit_closed_all}`（`other_excluded_n == 0`：`{exclusion_audit_zero_other}`）",
        f"- 特征契约：`{len(feat_cols)}/{len(ALLOWED_ML_FEATURES)}` 项因果特征 | 缺失特征：`{len(missing_features)}` | 重要性方法：`within_date_xs_permutation_spearman`",
        f"- 入场与样本口径：严格 `T+{max_entry_session_gap}` 开盘入场（排除延迟复牌 `{delayed_resume_excluded_count}` 条，退出前停牌/断档 `{pre_exit_gap_excluded_count}` 条，坏K `{pre_exit_bad_bar_excluded_count}` 条，窗未满 `{incomplete_window_excluded_count}` 条，尾部右删失 `partial_after_exit` 已剔除 `{tail_right_censored_excluded_count}` 条，其他 `{other_excluded_count}` 条）；真实历史退出后停牌保留 `{early_exit_post_halt_or_gap_retained_count}` 条、坏K保留 `{early_exit_post_bad_bar_retained_count}` 条",
        f"- 交易去重审计：审计交易总行 `{trade_dedup_audit['total_trade_rows']}` | 唯一 `(signal_date, stock_code)` `{trade_dedup_audit['unique_signal_code_pairs']}` | 跨 ≥2 策略重叠 `{trade_dedup_audit['pairs_in_2plus_strategies']}`",
        "- 净值与基准口径：全部组合曲线（含 5 组 200 种子精确重放中位随机代表曲线与流动性分层组合）统一采用 **逐日盯市（MTM, `tr_close / entry_open`）** | 规则 G 明确为 **全量合格队列（无每日 Top-5 截断，另附 `Rule_G_TopK_*` 观测对照）**，同日排序固定为 `vr20_mean_desc_code_asc` | ML / Rule G / 全部随机基准统一为 `rank_topk_first_then_drop_invalid`（先抽选再跳过无效标签） | **纯毛收益（忽略交易成本）**",
        f"- 样本外折数：**{len(fold_df_out)}** | **日均横截面 Rank IC：{ic_str}** (`block={bl_pri}` 95% 区块 CI `{ic_ci}`, 正 IC 日占比 `{_fp(overall_daily_ic.get('daily_ic_pos_rate'))}`, Pooled `{_f4(overall_daily_ic.get('pooled_spearman'))}`)",
        f"- 尾部捕获拆分：真实执行组合 Top-1% 捕获 **{_fp(summary['portfolio_top1pct_realized_capture_rate'])}**（潜在MFE **{_fp(summary['portfolio_top1pct_potential_mfe_capture_rate'])}**） | 每日 Top-10 候选池召回：潜在MFE **{_fp(summary['top10_daily_potential_mfe_tail_recall'])}** / 实际退出 **{_fp(summary['top10_daily_realized_tail_recall'])}**",
        "",
        "## 1. 全模型与公平 200 种子随机基准对比（MTM 统一口径）",
        "",
        "| 策略 | 信号数 | 单笔毛均 | 剔1%极值 | 单笔中位 | 冲+20%率 | 冲+30%率 | 交易数 | 累计毛利 | 年化毛利 | MTM回撤 | Sharpe |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in comp_df.iterrows():
        t_n = int(r["portfolio_trades"])
        tot_s = _fp(r["portfolio_total_gross_ret"], True) if t_n > 0 else "—"
        cagr_s = _fp(r["portfolio_cagr_gross"], True) if t_n > 0 else "—"
        dd_s = _fp(r["portfolio_max_dd"], True) if t_n > 0 else "—"
        shp_s = f"{float(r['portfolio_sharpe_approx']):.2f}" if t_n > 0 and pd.notna(r["portfolio_sharpe_approx"]) else "—"
        md.append(
            f"| {r['label_zh']} | {int(r['signal_n'])} | {_fp(r['event_gross_mean'], True)} "
            f"| {_fp(r['event_gross_trim1_mean'], True)} | {_fp(r['event_gross_median'], True)} "
            f"| {_fp(r['surge_20_rate'])} | {_fp(r['surge_30_rate'])} "
            f"| {t_n} | {tot_s} | {cagr_s} | {dd_s} | {shp_s} |"
        )
    for rb_lbl, rb_obj in (
        ("Chandelier Top-K", random_baseline_200seed),
        ("Fixed-TB Top-K", random_baseline_200seed_fixed_tb),
        ("Rule G 池内随机排序 Fixed-TB", random_baseline_200seed_rule_g_order_fixed_tb),
        ("广义池等容量随机(匹配RuleG日候选数) Fixed-TB", random_baseline_200seed_cap_matched_fixed_tb),
        ("Rule G 池内随机 Top-K Fixed-TB", random_baseline_200seed_rule_g_topk_fixed_tb),
    ):
        if rb_obj:
            rep_diff = rb_obj.get("rep_seed_replay_abs_diff")
            rep_dd = rb_obj.get("rep_seed_replay_abs_diff_dd")
            rep_sh = rb_obj.get("rep_seed_replay_abs_diff_sharpe")
            rep_s = f"ret={float(rep_diff):.2e}, dd={float(rep_dd or 0.0):.2e}, shp={float(rep_sh or 0.0):.2e}" if rep_diff is not None else "—"
            md.append(
                f"\n> **200 种子历史随机选股分布（{rb_lbl}）**（代表曲线 `seed={rb_obj['representative_median_seed']}`，全路径精确重放误差 `{rep_s}`，"
                f"均值成交 `{rb_obj.get('avg_valid_entries_per_seed', '—')}` 笔 / 抽中无效总计 `{rb_obj.get('total_skipped_invalid_drawn_mean', '—')}`（容量截断前遇到 `{rb_obj.get('skipped_invalid_before_slot_cap_mean', '—')}`） / 均值持仓槽 `{rb_obj.get('avg_active_slots_mean', '—')}`；**仅为同段历史样本内的随机选股分布，不是未来收益置信区间**）："
                f"累计毛利 `P2.5~P97.5` `{_fp(rb_obj['total_gross_ret_p2_5'], True)} ~ {_fp(rb_obj['total_gross_ret_p97_5'], True)}`（中位 `{_fp(rb_obj['total_gross_ret_median'], True)}`，`P95={_fp(rb_obj['total_gross_ret_p95'], True)}`，均值 `{_fp(rb_obj['total_gross_ret_mean'], True)}`），"
                f"最大回撤均值 `{_fp(rb_obj['max_dd_mean'], True)}`，Sharpe `P2.5~P97.5` `{rb_obj['sharpe_p2_5']:.2f} ~ {rb_obj['sharpe_p97_5']:.2f}`。"
            )
    if model_minus_rand_info or model_minus_rand_tb_info:
        md.extend(["", "| 策略 | 同口径200种子经验分位 | 减随机中位 | 减随机P95 | 区块b=30(n=2000)累计毛利95%CI | 区块b=30最大回撤95%CI | 配对差95%CI(基于单中位种子) |", "| --- | ---: | ---: | ---: | --- | --- | --- |"])
        for mk, mv in {**model_minus_rand_info, **model_minus_rand_tb_info}.items():
            bb = portfolio_block_bootstrap.get(mk, {})
            ret_ci_s = f"[{_fp(bb['total_gross_ret_ci95'][0], True)}, {_fp(bb['total_gross_ret_ci95'][1], True)}]" if bb.get("status") == "ok" else "跨度不足"
            dd_ci_s = f"[{_fp(bb['max_dd_ci95'][0], True)}, {_fp(bb['max_dd_ci95'][1], True)}]" if bb.get("status") == "ok" else "跨度不足"
            pd_ci = paired_block_bootstrap_diff.get(mk, {})
            pd_s = f"[{_fp(pd_ci['diff_total_ret_ci95'][0], True)}, {_fp(pd_ci['diff_total_ret_ci95'][1], True)}] (vs `{pd_ci.get('benchmark_name', '')}`)" if pd_ci.get("status") == "ok" else "—"
            ep_s = _fp(mv.get("empirical_percentile_vs_200seed"))
            md.append(
                f"| `{mk}` | {ep_s} | {_fp(mv.get('diff_vs_rand_median'), True)} | {_fp(mv.get('diff_vs_rand_p95'), True)} | {ret_ci_s} | {dd_ci_s} | {pd_s} |"
            )
    if rule_g_decomposed_comparison:
        rgd = rule_g_decomposed_comparison
        vo = rgd.get("vr20_ordering_alpha_full_queue") or {}
        vf = rgd.get("filter_alpha_pure_cap_matched") or {}
        vc = rgd.get("combined_rule_g_alpha_cap_matched") or {}
        vt_ord = rgd.get("vr20_ordering_alpha_topk") or {}
        po_ci = paired_block_bootstrap_diff.get("Rule_G_FixedTB_vs_order_perm", {})
        pf_ci = paired_block_bootstrap_diff.get("Rule_G_Filter_only_vs_cap_matched", {})
        pc_ci = paired_block_bootstrap_diff.get("Rule_G_FixedTB", {})
        pt_ci = paired_block_bootstrap_diff.get("Rule_G_TopK_FixedTB_vs_g_random_topk", {})

        def _fmt_pci(d_ci: dict[str, Any]) -> str:
            return f"[{_fp(d_ci['diff_total_ret_ci95'][0], True)}, {_fp(d_ci['diff_total_ret_ci95'][1], True)}]" if d_ci.get("status") == "ok" else "—"

        md.append(
            f"\n> **Rule G 三段纯净归因分解（Fixed-TB，统一 `rank_topk_first_then_drop_invalid` 时序；配对区间均条件于单个/双个中位种子路径，非全部 200 种子不确定性或正式假设检验 p 值）**："
            f"全量合格 `{rgd.get('rule_g_total_candidates', 0)}` 条（有效 `{rgd.get('rule_g_valid_fixed_tb_candidates', 0)}` 条，单日原始最多 `{rgd.get('rule_g_max_daily_raw_candidates', 0)}` 条，成交 `{rgd.get('rule_g_fixed_tb_trades', 0)}` 笔 vs Top-K 截断 `{rgd.get('rule_g_topk_fixed_tb_trades', 0)}` 笔）"
            f" | (1) **VR20 排序贡献（全量队列）**：分位 `{_fp(vo.get('empirical_percentile_vs_200seed'))}`，减中位 `{_fp(vo.get('diff_vs_rand_median'), True)}`，配对 95%CI `{_fmt_pci(po_ci)}`"
            f" | (2) **纯过滤贡献（池内随机排序 vs 广义池等容量随机）**：200 种子均值差 `{_fp(vf.get('mean_200seed_diff'), True)}`，配对 95%CI `{_fmt_pci(pf_ci)}`"
            f" | (3) **总体优势（过滤+排序）**：分位 `{_fp(vc.get('empirical_percentile_vs_200seed'))}`，减中位 `{_fp(vc.get('diff_vs_rand_median'), True)}`，配对 95%CI `{_fmt_pci(pc_ci)}`"
            f" | Top-K 截断下 **VR20 排序贡献**（vs 池内随机 Top-K）：分位 `{_fp(vt_ord.get('empirical_percentile_vs_200seed'))}`，减中位 `{_fp(vt_ord.get('diff_vs_rand_median'), True)}`，配对 95%CI `{_fmt_pci(pt_ci)}`。"
        )
    if overall_daily_ic.get("ci95_by_block"):
        cb_parts = [f"`b={bk}`: `[{_f4(bv[0])}, {_f4(bv[1])}]`" for bk, bv in overall_daily_ic["ci95_by_block"].items()]
        md.append(f"\n> Rank IC 多区块 Bootstrap 95% CI 敏感性：{' | '.join(cb_parts)}")
    if not liq_df.empty:
        md.extend(["", "## 2. 流动性分层稳健性（事件统计 + 分层独立 MTM 组合）", "", "| 门槛 | 模型 | 信号数 | 移动止盈毛均 | 剔1%极值 | 固定障碍毛均 | 组合累计毛利 | 组合回撤 | Sharpe |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for _, r in liq_df.iterrows():
            lt_n = int(r["portfolio_trades"]) if pd.notna(r.get("portfolio_trades")) else 0
            lt_shp_s = f"{float(r['portfolio_sharpe_approx']):.2f}" if (lt_n > 0 and pd.notna(r.get("portfolio_sharpe_approx"))) else "—"
            md.append(
                f"| `{r['liquidity_tier']}` | {r['model_zh']} | {int(r['signal_n'])} "
                f"| {_fp(r['chandelier_mean'], True)} | {_fp(r['chandelier_trim1_mean'], True)} "
                f"| {_fp(r['fixed_tb_mean'], True)} | {_fp(r.get('portfolio_total_gross_ret'), True) if lt_n > 0 else '—'} "
                f"| {_fp(r.get('portfolio_max_dd'), True) if lt_n > 0 else '—'} | {lt_shp_s} |"
            )
    if not excl_audit_df.empty:
        md.extend(["", "## 3. 退出前停牌/断档/坏K排除审计与复牌开盘敏感性（`ml_data_exclusion_audit.csv`，全桶互斥算术闭合，`other_excluded_n` 须实盘核验）", "", "| 维度 | 分层 | 池总行 | 纳入行 | 退前断档 | 退前坏K | 窗未满 | 尾部删失 | 其他 | 闭合差 | 退前排除率 | 总排除率 | 退后停牌保留 | 退后坏K保留 | 复牌敏感性n | 严格条件均值 | 复牌合并均值 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for _, r in excl_audit_df.iterrows():
            md.append(
                f"| `{r['dimension']}` | `{r['segment']}` | {int(r['pool_rows'])} | {int(r['included_rows'])} "
                f"| {int(r['pre_exit_gap_n'])} | {int(r['pre_exit_bad_bar_n'])} | {int(r['incomplete_window_n'])} | {int(r['tail_right_censored_n'])} "
                f"| {int(r['other_excluded_n'])} | {int(r['bucket_closure_diff'])} "
                f"| {_fp(r['pre_exit_data_excl_rate'])} | {_fp(r['total_excl_rate'])} | {int(r['post_gap_retained_n'])} | {int(r['post_bad_retained_n'])} "
                f"| {int(r['resumed_halt_sensitivity_n'])} | {_fp(r['strict_cond_gross_mean'], True)} | {_fp(r['combined_sensitivity_gross_mean'], True)} |"
            )
    if not attr_df.empty:
        pri_attr = attr_df[attr_df["strategy"] == "ML_TopK_Chandelier"]
        if not pri_attr.empty:
            md.extend(["", "## 4. 单日净值跳升归因 Top 10（完整逐股明细见 `ml_daily_position_pnl.csv`）", "", "| 日期 | 日涨跌 | 净值 | 持仓槽 | 当日平仓数 | 头号贡献股 | 贡献度 |", "| --- | ---: | ---: | ---: | ---: | --- | ---: |"])
            for _, r in pri_attr.nlargest(10, "daily_ret").iterrows():
                md.append(
                    f"| {r['trade_date']} | {_fp(r['daily_ret'], True)} | {float(r['equity']):.3f} | {int(r['active_slots'])} "
                    f"| {int(r['realized_exits_n'])} | `{r['top_contrib_code'] or '—'}` | {_fp(r['top_contrib_pnl'], True)} |"
                )
    if not trades_df.empty:
        pri_tr = trades_df[trades_df["strategy"] == "ML_TopK_Chandelier"]
        if not pri_tr.empty:
            md.extend(["", "## 5. 主模型前 10 大暴涨审计交易（含退出前MAE vs 全窗状态）", "", "| 代码 | 折 | 信号日 | 退出日 | 成交额 | 退出原因 | 单笔毛利 | 退出前MAE | 全窗状态 |", "| --- | ---: | --- | --- | ---: | --- | ---: | ---: | --- |"])
            for _, r in pri_tr.nlargest(10, "gross_return").iterrows():
                amt_v = float(r["amount"]) if pd.notna(r["amount"]) else 0.0
                md.append(
                    f"| `{r['stock_code']}` | {r.get('fold', '—')} | {r['signal_date']} | {r['exit_date']} "
                    f"| {amt_v/1e4:.0f}万 | `{r['exit_reason']}` | {_fp(r['gross_return'], True)} | {_fp(r['mae_until_exit'], True)} | `{r.get('full_window_status', '')}` |"
                )
    if calibration_report:
        md.extend(["", "## 6. `p_crash15` / `p_surge20` 概率校准诊断（启发式提示，非已执行回踩策略）", "", "| 模型 | 目标 | 样本n | 基准率 | Brier | 基准Brier | Skill分 | 高档n | 高档实际命中 | 低档实际命中 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for m_name, cal_d in calibration_report.items():
            for tgt in ("p_crash15", "p_surge20"):
                cd = cal_d.get(tgt, {})
                md.append(
                    f"| {m_name} | `{tgt}` | {cd.get('n', 0)} | {_fp(cd.get('base_rate'))} "
                    f"| {_f4(cd.get('brier'))} | {_f4(cd.get('brier_baseline'))} | {_f4(cd.get('brier_skill_score'))} "
                    f"| {cd.get('n_high', 0)} | {_fp(cd.get('actual_rate_high'))} | {_fp(cd.get('actual_rate_low'))} |"
                )
    xs_imp = imp_df[imp_df["feature_scope"] == "cross_sectional"].sort_values("xs_importance", ascending=False)
    md.extend(["", "## 7. 前 12 日内横截面置换选股特征（`within_date_xs_permutation_spearman`）", "", "| 特征 | 中文含义 | 统一选股权重 |", "| --- | --- | ---: |"])
    for _, r in xs_imp.head(12).iterrows():
        md.append(f"| `{r['feature']}` | {r['label_zh']} | {float(r['xs_importance']) * 100:.2f}% |")
    if market_regime_comparison:
        md.extend(["", "## 8. 市场状态分层对照（严格因果 `mkt_ew_ret_20d`）", "", "| 市场状态 | 池样本 | 全池毛均 | Ensemble | Ridge | LightGBM | 规则 G |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for rg_r in market_regime_comparison:
            md.append(
                f"| `{rg_r['regime']}` | {rg_r['pool_rows']} | {_fp(rg_r.get('pool_mean'), True)} "
                f"| {_fp(rg_r.get('ensemble_mean'), True)} | {_fp(rg_r.get('numpy_linear_mean'), True)} "
                f"| {_fp(rg_r.get('lightgbm_mean'), True)} | {_fp(rg_r.get('rule_g_mean'), True)} |"
            )
    if ensemble_diagnostics and ensemble_diagnostics.get("leave_one_out_mtm"):
        md.extend(["", "## 9. Ensemble 逐模型拆解（剔除单个子模型后的 OOS MTM 表现）", "", "| 消融方案 | 保留子模型 | 交易数 | 累计毛利 | MTM回撤 | Sharpe |", "| --- | --- | ---: | ---: | ---: | ---: |"])
        for lk, lv in ensemble_diagnostics["leave_one_out_mtm"].items():
            md.append(
                f"| `{lk}` | `{lv['kept_models']}` | {lv['trades']} | {_fp(lv['total_gross_ret'], True)} "
                f"| {_fp(lv['max_dd'], True)} | {lv['sharpe_approx']:.2f} |"
            )
    if unavailable_errs:
        md.extend(["", "## 10. 未启用的可选后端", ""])
        for bn, err_txt in unavailable_errs.items():
            md.append(f"- `{bn}`: {err_txt}")
    _atomic_write_text(out_dir / "ml_alpha_report.md", "\n".join(md) + "\n")
    pbar.finish(f"ML Alpha v4.1 完成！耗时 {elapsed}s · 日均 Rank IC={ic_str} · 审计交易 {len(trades_df)} 笔 · 持仓归因 {len(pos_pnl_df)} 行 · NAV桥={summary['nav_bridge_all_passed']}")

    return {
        "output_dir": str(out_dir),
        "summary": summary,
        "report_md": str(out_dir / "ml_alpha_report.md"),
        "latest_signals_csv": str(out_dir / "ml_latest_signals.csv"),
        "oos_trades_csv": str(out_dir / "ml_oos_trades.csv"),
        "daily_attribution_csv": str(out_dir / "ml_daily_attribution.csv"),
        "daily_position_pnl_csv": str(out_dir / "ml_daily_position_pnl.csv"),
        "data_exclusion_audit_csv": str(out_dir / "ml_data_exclusion_audit.csv"),
        "liquidity_tiers_csv": str(out_dir / "ml_liquidity_tiers.csv"),
    }


