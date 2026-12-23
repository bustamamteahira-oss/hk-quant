from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .validation import evaluate_surge_folds, generate_purged_walk_forward_splits

LOG = logging.getLogger(__name__)

STUDY_SCHEMA_VERSION = "2.0.0"

# Integer outcome codes matching src/hkrocket/labels/triple_barrier.py semantics.
OUTCOME_NOT_EVALUATED = 0
OUTCOME_UPPER_HIT = 1
OUTCOME_LOWER_HIT = 2
OUTCOME_AMBIGUOUS = 3
OUTCOME_TIMEOUT = 4

OUTCOME_NAMES = {
    OUTCOME_NOT_EVALUATED: "not_evaluated",
    OUTCOME_UPPER_HIT: "upper_hit",
    OUTCOME_LOWER_HIT: "lower_hit",
    OUTCOME_AMBIGUOUS: "ambiguous_same_day",
    OUTCOME_TIMEOUT: "timeout",
}

STATUS_COMPLETE = "complete_tr_verified"
STATUS_IMMATURE = "insufficient_future_window"
STATUS_GAP_ENTRY = "suspended_or_gap_entry"
STATUS_BAD_ENTRY = "entry_not_tradable_or_invalid"
STATUS_GAP_WINDOW = "suspended_or_gap_window"
STATUS_INCOMPLETE = "incomplete_window_coverage"
STATUS_BAD_FUTURE = "invalid_future_prices"

_REAL_TC_ACTIONS = (
    "dividend",
    "split",
    "consolidation",
    "bonus_or_rights",
    "rights_issue",
    "bonus_issue",
)

# Default interpretable Surge Score v1 weights (baseline hypothesis from Phase 2A-3).
DEFAULT_SCORE_WEIGHTS = {
    "amount": 0.30,
    "volume": 0.20,
    "price": 0.25,
    "breakout": 0.15,
    "persistence": 0.10,
}

# Phase 2A-4 volatility- & overextension-aware Surge Score v2 weights (fixed pre-specified hypothesis).
DEFAULT_SCORE_V2_WEIGHTS = {
    "breakout_40": 0.25,
    "volume_40": 0.20,
    "persistence": 0.20,
    "amount": 0.15,
    "calm_fresh": 0.20,
}


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def validate_bundle_dir(bundle_dir: str | Path) -> tuple[Path, dict]:
    """Validate and load a v1.0.0 HK market data product bundle manifest read-only."""
    bdir = Path(bundle_dir).resolve()
    manifest_path = bdir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Data product manifest not found: {manifest_path}. "
            "Run 'hkrocket export-data-product' first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_files = (
        "securities.parquet",
        "trading_calendar.parquet",
        "daily_bars_raw.parquet",
        "daily_bars_tr_verified.parquet",
        "corporate_actions.parquet",
    )
    missing = [f for f in required_files if not (bdir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Data product bundle {bdir} is missing required Parquet file(s): {missing}"
        )
    return bdir, manifest


def build_unified_surge_features(
    bundle_dir: Path,
    *,
    ca_proximity_sessions: int = 5,
    ca_forward_attr_sessions: int = 20,
    persist_multiplier: float = 1.5,
    save_features_path: Path | None = None,
) -> pd.DataFrame:
    """Compute strictly XHKG-session-indexed causal (<= signal_date) features from a v1.0.0 bundle.

    Phase 2A-4 window contract (fixes bar-count stretching across suspensions):
    - Every rolling lookback (``VR5/10/20/40``, ``AR5/10/20/40``, ``active_days_20``,
      ``high_max_10/20/40_prev``, ``range_20_prev``, ``rv_20_prev``, ``persist_amt_5d``) uses
      DuckDB ``RANGE BETWEEN ...`` on integer XHKG ``session_index`` — NEVER ``ROWS BETWEEN``.
    - Returns (``ret_1d/5d/10d/20d``) look up the exact prior XHKG session ``session_index - k``
      via ``RANGE BETWEEN k PRECEDING AND k PRECEDING``.
    - A feature is populated ONLY when all ``k`` prior XHKG sessions exist (``cnt == k``);
      partial/empty windows return ``NULL`` and are reported via ``cnt_v*`` and
      ``win_cov_20_status``.
    - Corporate-action proximity flags explicitly separate causal vs post-hoc diagnostics:
      - ``ca_prev_5s``: real CA in ``[session_index - N, session_index]`` (strictly causal).
      - ``near_ca_5s_posthoc``: real CA in ``[session_index - N, session_index + N]``
        (**post-hoc robustness diagnostic only; NEVER a live filter**).
      - ``ca_fwd_20s_posthoc``: real CA in ``[session_index - N, session_index + M]``
        (covers the forward evaluation window for ``raw`` vs ``tr_verified`` attribution).
    - Price-base discipline: ``raw`` feeds volume/amount/board_lot/liquidity; ``tr_verified``
      feeds returns/close_pos/breakouts/range_20_prev/rv_20_prev. Missing ``amount`` is never
      synthesized from ``close * volume``.
    """
    raw_p = _sql_quote(str(bundle_dir / "daily_bars_raw.parquet"))
    tr_p = _sql_quote(str(bundle_dir / "daily_bars_tr_verified.parquet"))
    sec_p = _sql_quote(str(bundle_dir / "securities.parquet"))
    cal_p = _sql_quote(str(bundle_dir / "trading_calendar.parquet"))
    ca_p = _sql_quote(str(bundle_dir / "corporate_actions.parquet"))
    tc_actions_sql = ", ".join(_sql_quote(a) for a in _REAL_TC_ACTIONS)
    ca_prox = int(ca_proximity_sessions)
    ca_fwd = int(ca_forward_attr_sessions)
    p_mult = float(persist_multiplier)

    con = duckdb.connect()
    try:
        query = f"""
        WITH cal AS (
            SELECT trade_date, CAST(session_index AS BIGINT) AS session_index
            FROM read_parquet({cal_p})
            WHERE exchange = 'XHKG'
        ),
        sec AS (
            SELECT stock_code, name, board, board_lot
            FROM read_parquet({sec_p})
        ),
        ca_events AS (
            SELECT DISTINCT ca.stock_code, cal.session_index AS ca_sidx
            FROM read_parquet({ca_p}) ca
            JOIN cal ON ca.ex_date = cal.trade_date
            WHERE (
                ca.provider_name = 'tencent_finance'
                AND ca.action_type IN ({tc_actions_sql})
                AND NOT (ca.action_type = 'bonus_or_rights' AND COALESCE(ca.description, '') LIKE '%回购%')
            ) OR (
                ca.provider_name = 'sina_finance'
                AND ca.action_type = 'qfq_factor'
            )
        ),
        joined AS (
            SELECT
                r.stock_code,
                r.trade_date,
                cal.session_index,
                sec.board,
                sec.board_lot,
                CAST(r.open AS DOUBLE) AS raw_open,
                CAST(r.high AS DOUBLE) AS raw_high,
                CAST(r.low AS DOUBLE) AS raw_low,
                CAST(r.close AS DOUBLE) AS raw_close,
                CAST(r.volume AS DOUBLE) AS volume,
                CAST(r.amount AS DOUBLE) AS amount,
                CAST(a.open AS DOUBLE) AS tr_open,
                CAST(a.high AS DOUBLE) AS tr_high,
                CAST(a.low AS DOUBLE) AS tr_low,
                CAST(a.close AS DOUBLE) AS tr_close
            FROM read_parquet({raw_p}) r
            JOIN read_parquet({tr_p}) a
              ON r.stock_code = a.stock_code AND r.trade_date = a.trade_date
            JOIN cal ON r.trade_date = cal.trade_date
            LEFT JOIN sec ON r.stock_code = sec.stock_code
            WHERE UPPER(COALESCE(r.currency, '')) = 'HKD'
              AND UPPER(COALESCE(a.currency, '')) = 'HKD'
        ),
        with_lags AS (
            SELECT
                *,
                session_index - LAG(session_index, 1) OVER w AS prev_gap_sessions,
                session_index - LAG(session_index, 20) OVER w AS prev_20_obs_span_sessions,
                MAX(tr_close) OVER (w RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING) AS tr_close_l1,
                MAX(tr_close) OVER (w RANGE BETWEEN 5 PRECEDING AND 5 PRECEDING) AS tr_close_l5,
                MAX(tr_close) OVER (w RANGE BETWEEN 10 PRECEDING AND 10 PRECEDING) AS tr_close_l10,
                MAX(tr_close) OVER (w RANGE BETWEEN 20 PRECEDING AND 20 PRECEDING) AS tr_close_l20
            FROM joined
            WINDOW w AS (PARTITION BY stock_code ORDER BY session_index)
        ),
        with_ret1 AS (
            SELECT
                *,
                CASE WHEN tr_close_l1 > 0 THEN tr_close / tr_close_l1 - 1.0 ELSE NULL END AS ret_1d
            FROM with_lags
        ),
        base_win AS (
            SELECT
                *,
                -- Strict XHKG session-index RANGE windows (never ROWS BETWEEN).
                COUNT(volume) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS cnt_v5,
                AVG(volume) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS vol_mean_5,
                MEDIAN(volume) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS vol_med_5,
                COUNT(volume) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_v10,
                AVG(volume) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS vol_mean_10,
                MEDIAN(volume) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS vol_med_10,
                COUNT(volume) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_v20,
                AVG(volume) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS vol_mean_20,
                MEDIAN(volume) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS vol_med_20,
                COUNT(volume) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_v40,
                AVG(volume) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS vol_mean_40,
                MEDIAN(volume) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS vol_med_40,
                COUNT(amount) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS cnt_a5,
                MEDIAN(amount) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS amt_med_5,
                COUNT(amount) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_a10,
                MEDIAN(amount) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS amt_med_10,
                COUNT(amount) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_a20,
                MEDIAN(amount) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS amt_med_20,
                COUNT(amount) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_a40,
                MEDIAN(amount) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS amt_med_40,
                SUM(CASE WHEN volume > 0 THEN 1 ELSE 0 END) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS active_days_20_raw,
                COUNT(tr_high) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_h10,
                MAX(tr_high) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS high_max_10_prev,
                COUNT(tr_high) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_h20,
                MAX(tr_high) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS high_max_20_prev,
                MIN(tr_low) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS low_min_20_prev,
                MEDIAN(tr_close) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS close_med_20_prev,
                COUNT(tr_high) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_h40,
                MAX(tr_high) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS high_max_40_prev,
                COUNT(ret_1d) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_ret20,
                STDDEV_SAMP(ret_1d) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS rv_20_raw
            FROM with_ret1
            WINDOW w AS (PARTITION BY stock_code ORDER BY session_index)
        ),
        with_flags AS (
            SELECT
                b.*,
                CASE
                    WHEN b.cnt_a20 = 20 AND b.amt_med_20 > 0 AND b.amount >= {p_mult} * b.amt_med_20 THEN 1
                    ELSE 0
                END AS is_high_amt_day
            FROM base_win b
        ),
        persisted AS (
            SELECT
                f.*,
                SUM(is_high_amt_day) OVER (
                    PARTITION BY stock_code ORDER BY session_index
                    RANGE BETWEEN 4 PRECEDING AND CURRENT ROW
                ) AS persist_amt_5d
            FROM with_flags f
        ),
        ca_flagged AS (
            SELECT
                p.stock_code,
                p.trade_date,
                COALESCE(BOOL_OR(c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index), FALSE) AS ca_prev_5s,
                COALESCE(BOOL_OR(c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index + {ca_prox}), FALSE) AS near_ca_5s_posthoc,
                COALESCE(BOOL_OR(c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index + {ca_fwd}), FALSE) AS ca_fwd_20s_posthoc
            FROM persisted p
            LEFT JOIN ca_events c
              ON p.stock_code = c.stock_code
             AND c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index + {ca_fwd}
            GROUP BY p.stock_code, p.trade_date
        )
        SELECT
            p.stock_code,
            p.trade_date,
            CAST(p.session_index AS INTEGER) AS session_index,
            p.board,
            CAST(p.board_lot AS DOUBLE) AS board_lot,
            p.raw_open,
            p.raw_high,
            p.raw_low,
            p.raw_close,
            p.raw_close * CAST(p.board_lot AS DOUBLE) AS board_lot_notional,
            p.volume,
            p.amount,
            p.tr_open,
            p.tr_high,
            p.tr_low,
            p.tr_close,
            CAST(p.prev_gap_sessions AS INTEGER) AS prev_gap_sessions,
            CAST(p.prev_20_obs_span_sessions AS INTEGER) AS prev_20_obs_span_sessions,
            COALESCE(p.prev_gap_sessions > 1, FALSE) AS is_post_resume,
            COALESCE(cf.ca_prev_5s, FALSE) AS ca_prev_5s,
            COALESCE(cf.near_ca_5s_posthoc, FALSE) AS near_ca_5s_posthoc,
            COALESCE(cf.ca_fwd_20s_posthoc, FALSE) AS ca_fwd_20s_posthoc,
            CAST(p.cnt_v5 AS INTEGER) AS cnt_v5,
            CAST(p.cnt_v10 AS INTEGER) AS cnt_v10,
            CAST(p.cnt_v20 AS INTEGER) AS cnt_v20,
            CAST(p.cnt_v40 AS INTEGER) AS cnt_v40,
            CASE
                WHEN p.cnt_v20 = 20 THEN 'full'
                WHEN p.cnt_v20 > 0 THEN 'partial'
                ELSE 'empty'
            END AS win_cov_20_status,
            CASE WHEN p.cnt_v20 = 20 THEN CAST(p.active_days_20_raw AS INTEGER) ELSE NULL END AS active_days_20,
            CASE WHEN p.cnt_a20 = 20 THEN p.amt_med_20 ELSE NULL END AS amount_median_20,
            CASE WHEN p.cnt_v5 = 5 THEN p.volume / NULLIF(p.vol_mean_5, 0) ELSE NULL END AS vr5_mean,
            CASE WHEN p.cnt_v5 = 5 THEN p.volume / NULLIF(p.vol_med_5, 0) ELSE NULL END AS vr5_med,
            CASE WHEN p.cnt_v10 = 10 THEN p.volume / NULLIF(p.vol_mean_10, 0) ELSE NULL END AS vr10_mean,
            CASE WHEN p.cnt_v10 = 10 THEN p.volume / NULLIF(p.vol_med_10, 0) ELSE NULL END AS vr10_med,
            CASE WHEN p.cnt_v20 = 20 THEN p.volume / NULLIF(p.vol_mean_20, 0) ELSE NULL END AS vr20_mean,
            CASE WHEN p.cnt_v20 = 20 THEN p.volume / NULLIF(p.vol_med_20, 0) ELSE NULL END AS vr20_med,
            CASE WHEN p.cnt_v40 = 40 THEN p.volume / NULLIF(p.vol_mean_40, 0) ELSE NULL END AS vr40_mean,
            CASE WHEN p.cnt_v40 = 40 THEN p.volume / NULLIF(p.vol_med_40, 0) ELSE NULL END AS vr40_med,
            CASE WHEN p.cnt_a5 = 5 THEN p.amount / NULLIF(p.amt_med_5, 0) ELSE NULL END AS ar5_med,
            CASE WHEN p.cnt_a10 = 10 THEN p.amount / NULLIF(p.amt_med_10, 0) ELSE NULL END AS ar10_med,
            CASE WHEN p.cnt_a20 = 20 THEN p.amount / NULLIF(p.amt_med_20, 0) ELSE NULL END AS ar20_med,
            CASE WHEN p.cnt_a40 = 40 THEN p.amount / NULLIF(p.amt_med_40, 0) ELSE NULL END AS ar40_med,
            p.ret_1d,
            CASE WHEN p.tr_close_l5 > 0 THEN p.tr_close / p.tr_close_l5 - 1.0 ELSE NULL END AS ret_5d,
            CASE WHEN p.tr_close_l10 > 0 THEN p.tr_close / p.tr_close_l10 - 1.0 ELSE NULL END AS ret_10d,
            CASE WHEN p.tr_close_l20 > 0 THEN p.tr_close / p.tr_close_l20 - 1.0 ELSE NULL END AS ret_20d,
            CASE WHEN p.cnt_ret20 = 20 THEN p.rv_20_raw ELSE NULL END AS rv_20_prev,
            CASE WHEN p.tr_high > p.tr_low THEN (p.tr_close - p.tr_low) / (p.tr_high - p.tr_low) ELSE NULL END AS close_pos,
            CASE WHEN p.cnt_h10 = 10 THEN p.high_max_10_prev ELSE NULL END AS high_max_10_prev,
            CASE WHEN p.cnt_h20 = 20 THEN p.high_max_20_prev ELSE NULL END AS high_max_20_prev,
            CASE WHEN p.cnt_h40 = 40 THEN p.high_max_40_prev ELSE NULL END AS high_max_40_prev,
            CASE WHEN p.cnt_h10 = 10 AND p.high_max_10_prev > 0 THEN p.tr_close > p.high_max_10_prev ELSE FALSE END AS breakout_10,
            CASE WHEN p.cnt_h20 = 20 AND p.high_max_20_prev > 0 THEN p.tr_close > p.high_max_20_prev ELSE FALSE END AS breakout_20,
            CASE WHEN p.cnt_h40 = 40 AND p.high_max_40_prev > 0 THEN p.tr_close > p.high_max_40_prev ELSE FALSE END AS breakout_40,
            CASE
                WHEN p.cnt_h20 = 20 AND p.close_med_20_prev > 0
                THEN (p.high_max_20_prev - p.low_min_20_prev) / p.close_med_20_prev
                ELSE NULL
            END AS range_20_prev,
            CAST(p.persist_amt_5d AS INTEGER) AS persist_amt_5d
        FROM persisted p
        LEFT JOIN ca_flagged cf ON p.stock_code = cf.stock_code AND p.trade_date = cf.trade_date
        ORDER BY p.stock_code, p.session_index
        """
        if save_features_path is not None:
            save_features_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = save_features_path.with_suffix(".parquet.tmp")
            if tmp.exists():
                tmp.unlink()
            con.execute(f"COPY ({query}) TO {_sql_quote(str(tmp))} (FORMAT PARQUET, COMPRESSION ZSTD)")
            tmp.replace(save_features_path)
            df = con.execute(f"SELECT * FROM read_parquet({_sql_quote(str(save_features_path))})").df()
        else:
            df = con.execute(query).df()
    finally:
        con.close()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    return df


def compute_vectorized_triple_barrier_and_speed(
    panel: pd.DataFrame,
    sidx_to_date: dict[int, date],
    *,
    horizons: tuple[int, ...] = (10, 20, 30),
    profit_take: float = 0.30,
    stop_loss: float = -0.15,
    max_entry_session_gap: int = 5,
    price_prefix: str = "tr_",
    complete_status: str = STATUS_COMPLETE,
) -> dict[int, dict[str, np.ndarray]]:
    """Vectorized gross (pre-cost) Triple-Barrier & speed labels matching ``triple_barrier.py``.

    Requires ``panel`` sorted by ``(stock_code, session_index)`` with strictly increasing
    XHKG ``session_index`` per security and ``min_window_coverage == 1.0`` (full session
    coverage). Models opening gap-through chronologically before ``ambiguous_same_day``.
    """
    pt = float(profit_take)
    sl = float(stop_loss)
    if pt <= 0.0:
        raise ValueError("profit_take must be > 0")
    if not (-1.0 < sl < 0.0):
        raise ValueError("stop_loss must be in (-1.0, 0.0)")

    n = len(panel)
    if n == 0:
        return {}

    codes = panel["stock_code"].astype(str).to_numpy()
    code_id = pd.factorize(codes, sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    opens = pd.to_numeric(panel[f"{price_prefix}open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(panel[f"{price_prefix}high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(panel[f"{price_prefix}low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(panel[f"{price_prefix}close"], errors="coerce").to_numpy(dtype="float64")
    vols = pd.to_numeric(panel["volume"], errors="coerce").to_numpy(dtype="float64")

    starts = np.r_[0, np.flatnonzero(code_id[1:] != code_id[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    stock_max_sidx = np.empty(n, dtype="int64")
    for s, e in zip(starts, ends):
        stock_max_sidx[s:e] = sidx[e - 1]

    has_next = np.zeros(n, dtype=bool)
    has_next[:-1] = code_id[1:] == code_id[:-1]
    next_sidx = np.full(n, -1, dtype="int64")
    next_sidx[:-1] = np.where(has_next[:-1], sidx[1:], -1)
    next_open = np.full(n, np.nan, dtype="float64")
    next_open[:-1] = np.where(has_next[:-1], opens[1:], np.nan)
    next_vol = np.full(n, np.nan, dtype="float64")
    next_vol[:-1] = np.where(has_next[:-1], vols[1:], np.nan)

    bar_valid = (
        np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes)
        & (opens > 0) & (highs > 0) & (lows > 0) & (closes > 0)
        & (highs >= lows)
    )

    results: dict[int, dict[str, np.ndarray]] = {}
    for horizon in sorted({int(h) for h in horizons}):
        if horizon <= 0:
            raise ValueError("horizons must be positive")
        target_end = next_sidx + horizon - 1
        immature = (~has_next) | (stock_max_sidx < target_end)

        win_end_sidx = np.where(immature, -1, target_end)
        statuses = np.full(n, STATUS_IMMATURE, dtype=object)

        gap_entry_fail = (~immature) & ((next_sidx - sidx) > max_entry_session_gap)
        statuses[gap_entry_fail] = STATUS_GAP_ENTRY

        entry_ok = np.isfinite(next_open) & (next_open > 0) & np.isfinite(next_vol) & (next_vol > 0)
        bad_entry = (~immature) & (~gap_entry_fail) & (~entry_ok)
        statuses[bad_entry] = STATUS_BAD_ENTRY

        full_cov = np.zeros(n, dtype=bool)
        if n > horizon:
            full_cov[:-horizon] = (
                (code_id[horizon:] == code_id[:-horizon])
                & (sidx[horizon:] == target_end[:-horizon])
            )
        gap_win = (~immature) & (~gap_entry_fail) & (~bad_entry) & (~full_cov)
        if gap_win.any():
            stock_ends = ends
            for idx in np.flatnonzero(gap_win):
                cid = int(code_id[idx])
                entry_pos = idx + 1
                e_sidx = int(sidx[entry_pos])
                t_end = int(target_end[idx])
                grp_end = int(stock_ends[cid])
                win_end_pos = int(np.searchsorted(sidx[entry_pos:grp_end], t_end, side="right")) + entry_pos
                if win_end_pos <= entry_pos:
                    statuses[idx] = STATUS_GAP_WINDOW
                    continue
                ws = sidx[entry_pos:win_end_pos]
                internal_gap = (
                    (len(ws) > 1 and bool((np.diff(ws) > max_entry_session_gap).any()))
                    or ((int(ws[0]) - e_sidx) > max_entry_session_gap)
                    or ((t_end - int(ws[-1])) > max_entry_session_gap)
                )
                if internal_gap:
                    statuses[idx] = STATUS_GAP_WINDOW
                elif not bool(bar_valid[entry_pos:win_end_pos].all()):
                    statuses[idx] = STATUS_BAD_FUTURE
                else:
                    statuses[idx] = STATUS_INCOMPLETE

        cand_mask = (~immature) & (~gap_entry_fail) & (~bad_entry) & full_cov
        cand_idx = np.flatnonzero(cand_mask)

        outcome_code = np.full(n, OUTCOME_NOT_EVALUATED, dtype="int8")
        barrier_label = np.full(n, np.nan, dtype="float64")
        upper_hit_any = np.zeros(n, dtype=bool)
        is_ambig = np.zeros(n, dtype=bool)
        gross_ret = np.full(n, np.nan, dtype="float64")
        mfe = np.full(n, np.nan, dtype="float64")
        mae = np.full(n, np.nan, dtype="float64")
        holding = np.full(n, np.nan, dtype="float64")

        hit_10_3d = np.full(n, np.nan, dtype="float64")
        hit_15_5d = np.full(n, np.nan, dtype="float64")
        hit_20_10d = np.full(n, np.nan, dtype="float64")

        if cand_idx.size > 0:
            prices_ok = np.ones(cand_idx.size, dtype=bool)
            for k in range(1, horizon + 1):
                prices_ok &= bar_valid[cand_idx + k]
            bad_future_idx = cand_idx[~prices_ok]
            statuses[bad_future_idx] = STATUS_BAD_FUTURE

            v_idx = cand_idx[prices_ok]
            if v_idx.size > 0:
                nv = v_idx.size
                e_px = next_open[v_idx]
                upper = e_px * (1.0 + pt)
                lower = e_px * (1.0 + sl)

                max_h = np.full(nv, -np.inf, dtype="float64")
                min_l = np.full(nv, np.inf, dtype="float64")
                u_any = np.zeros(nv, dtype=bool)
                amb = np.zeros(nv, dtype=bool)
                resolved = np.zeros(nv, dtype=bool)
                outc = np.full(nv, OUTCOME_TIMEOUT, dtype="int8")
                lbl = np.zeros(nv, dtype="float64")
                gret = np.full(nv, np.nan, dtype="float64")
                hs = np.full(nv, float(horizon), dtype="float64")

                max_h_3 = np.full(nv, -np.inf, dtype="float64")
                max_h_5 = np.full(nv, -np.inf, dtype="float64")
                max_h_10 = np.full(nv, -np.inf, dtype="float64")

                for k in range(1, horizon + 1):
                    o_k = opens[v_idx + k]
                    h_k = highs[v_idx + k]
                    l_k = lows[v_idx + k]

                    max_h = np.maximum(max_h, h_k)
                    min_l = np.minimum(min_l, l_k)
                    if k <= 3:
                        max_h_3 = np.maximum(max_h_3, h_k)
                    if k <= 5:
                        max_h_5 = np.maximum(max_h_5, h_k)
                    if k <= 10:
                        max_h_10 = np.maximum(max_h_10, h_k)

                    hit_up = h_k >= upper
                    hit_dn = l_k <= lower
                    u_any |= hit_up

                    active = ~resolved
                    if not active.any():
                        continue

                    if k > 1:
                        gap_up = active & (o_k >= upper)
                        if gap_up.any():
                            outc[gap_up] = OUTCOME_UPPER_HIT
                            lbl[gap_up] = 1.0
                            gret[gap_up] = o_k[gap_up] / e_px[gap_up] - 1.0
                            hs[gap_up] = float(k)
                            resolved[gap_up] = True
                            active = ~resolved

                        gap_dn = active & (o_k <= lower)
                        if gap_dn.any():
                            outc[gap_dn] = OUTCOME_LOWER_HIT
                            lbl[gap_dn] = 0.0
                            gret[gap_dn] = o_k[gap_dn] / e_px[gap_dn] - 1.0
                            hs[gap_dn] = float(k)
                            resolved[gap_dn] = True
                            active = ~resolved

                    both = active & hit_up & hit_dn
                    if both.any():
                        outc[both] = OUTCOME_AMBIGUOUS
                        lbl[both] = 0.0
                        amb[both] = True
                        gret[both] = sl
                        hs[both] = float(k)
                        resolved[both] = True
                        active = ~resolved

                    up_only = active & hit_up
                    if up_only.any():
                        outc[up_only] = OUTCOME_UPPER_HIT
                        lbl[up_only] = 1.0
                        gret[up_only] = pt
                        hs[up_only] = float(k)
                        resolved[up_only] = True
                        active = ~resolved

                    dn_only = active & hit_dn
                    if dn_only.any():
                        outc[dn_only] = OUTCOME_LOWER_HIT
                        lbl[dn_only] = 0.0
                        gret[dn_only] = sl
                        hs[dn_only] = float(k)
                        resolved[dn_only] = True

                still_open = ~resolved
                if still_open.any():
                    c_end = closes[v_idx[still_open] + horizon]
                    gret[still_open] = c_end / e_px[still_open] - 1.0

                statuses[v_idx] = complete_status
                outcome_code[v_idx] = outc
                barrier_label[v_idx] = lbl
                upper_hit_any[v_idx] = u_any
                is_ambig[v_idx] = amb
                gross_ret[v_idx] = gret
                mfe[v_idx] = max_h / e_px - 1.0
                mae[v_idx] = min_l / e_px - 1.0
                holding[v_idx] = hs

                if horizon >= 3:
                    hit_10_3d[v_idx] = (max_h_3 / e_px - 1.0 >= 0.10).astype("float64")
                if horizon >= 5:
                    hit_15_5d[v_idx] = (max_h_5 / e_px - 1.0 >= 0.15).astype("float64")
                if horizon >= 10:
                    hit_20_10d[v_idx] = (max_h_10 / e_px - 1.0 >= 0.20).astype("float64")

        win_end_dates = np.array(
            [sidx_to_date.get(int(x)) if x >= 0 else None for x in win_end_sidx],
            dtype=object,
        )
        results[horizon] = {
            "window_end_date": win_end_dates,
            "label_status": statuses,
            "outcome_code": outcome_code,
            "barrier_label": barrier_label,
            "upper_hit_any": upper_hit_any,
            "is_ambiguous": is_ambig,
            "gross_return": gross_ret,
            "mfe": mfe,
            "mae": mae,
            "holding_sessions": holding,
            "hit_10pct_3d": hit_10_3d,
            "hit_15pct_5d": hit_15_5d,
            "hit_20pct_10d": hit_20_10d,
        }
    return results


def deduplicate_causal_mask(
    code_id: np.ndarray,
    sidx: np.ndarray,
    raw_mask: np.ndarray,
    cooldown_sessions: int,
) -> np.ndarray:
    """Strictly causal per-security cooldown deduplication on sorted ``(code_id, sidx)``."""
    n = len(raw_mask)
    if cooldown_sessions <= 1 or not raw_mask.any():
        return raw_mask.copy()
    fire_idx = np.flatnonzero(raw_mask)
    kept = np.zeros(n, dtype=bool)
    last_code = -1
    last_sidx = -10**9
    for idx in fire_idx:
        c = int(code_id[idx])
        s = int(sidx[idx])
        if c != last_code or (s - last_sidx) >= cooldown_sessions:
            kept[idx] = True
            last_code = c
            last_sidx = s
    return kept


def compute_surge_scores(
    panel: pd.DataFrame,
    *,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute Surge Score v1 (same-date percentile ranks) WITHOUT silent zero-filling.

    Any row missing any of the 5 component groups receives ``surge_score = NaN`` and
    ``score_is_complete = False`` so incomplete rows are never misread as low-scoring stocks.
    """
    w = weights if weights is not None else DEFAULT_SCORE_WEIGHTS
    dates = panel["trade_date"]

    def _pct_raw(series: pd.Series) -> pd.Series:
        num = pd.to_numeric(series, errors="coerce")
        return num.groupby(dates).rank(pct=True, method="average")

    ar_s = 0.5 * _pct_raw(panel["ar20_med"]) + 0.5 * _pct_raw(panel["amount"])
    vol_s = 0.5 * _pct_raw(panel["vr20_mean"]) + 0.5 * _pct_raw(panel["vr20_med"])
    px_s = 0.5 * _pct_raw(panel["ret_5d"]) + 0.5 * _pct_raw(panel["ret_20d"])

    b10_ratio = pd.to_numeric(panel["tr_close"], errors="coerce") / pd.to_numeric(
        panel["high_max_10_prev"], errors="coerce"
    ).replace(0, np.nan)
    b20_ratio = pd.to_numeric(panel["tr_close"], errors="coerce") / pd.to_numeric(
        panel["high_max_20_prev"], errors="coerce"
    ).replace(0, np.nan)
    brk_s = 0.5 * _pct_raw(b10_ratio) + 0.5 * _pct_raw(b20_ratio)
    per_s = _pct_raw(panel["persist_amt_5d"])

    comps = pd.DataFrame({
        "s_amount": ar_s.to_numpy(dtype="float64"),
        "s_volume": vol_s.to_numpy(dtype="float64"),
        "s_price": px_s.to_numpy(dtype="float64"),
        "s_breakout": brk_s.to_numpy(dtype="float64"),
        "s_persistence": per_s.to_numpy(dtype="float64"),
    }, index=panel.index)
    valid_cnt = comps.notna().sum(axis=1).to_numpy(dtype="int8")
    is_complete = valid_cnt == 5
    score = (
        w["amount"] * comps["s_amount"]
        + w["volume"] * comps["s_volume"]
        + w["price"] * comps["s_price"]
        + w["breakout"] * comps["s_breakout"]
        + w["persistence"] * comps["s_persistence"]
    ).where(is_complete, np.nan)

    out = comps.copy()
    out["score_valid_components"] = valid_cnt
    out["score_is_complete"] = is_complete
    out["surge_score"] = score.to_numpy(dtype="float64")
    eligible = is_complete & panel["active_days_20"].notna().to_numpy() & (
        pd.to_numeric(panel["amount"], errors="coerce").to_numpy(dtype="float64") > 0
    )
    out["surge_rank"] = (
        out["surge_score"].where(eligible, np.nan).groupby(dates).rank(ascending=False, method="first").to_numpy(dtype="float64")
    )
    return out


def compute_surge_scores_v2(
    panel: pd.DataFrame,
    *,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute Phase 2A-4 anti-chasing, volatility-aware Surge Score v2 (strictly same-date)."""
    w = weights if weights is not None else DEFAULT_SCORE_V2_WEIGHTS
    dates = panel["trade_date"]

    def _pct_raw(series: pd.Series) -> pd.Series:
        num = pd.to_numeric(series, errors="coerce")
        return num.groupby(dates).rank(pct=True, method="average")

    b40_ratio = pd.to_numeric(panel["tr_close"], errors="coerce") / pd.to_numeric(
        panel["high_max_40_prev"], errors="coerce"
    ).replace(0, np.nan)
    s_brk40 = _pct_raw(b40_ratio)
    s_vr40 = _pct_raw(panel["vr40_mean"])
    s_per = _pct_raw(panel["persist_amt_5d"])
    s_amt = _pct_raw(panel["amount"])
    # Penalize extreme 5d overextension and extreme prior 20-session realized volatility.
    s_calm_fresh = 0.5 * (1.0 - _pct_raw(panel["ret_5d"])) + 0.5 * (1.0 - _pct_raw(panel["rv_20_prev"]))

    comps = pd.DataFrame({
        "s2_breakout_40": s_brk40.to_numpy(dtype="float64"),
        "s2_volume_40": s_vr40.to_numpy(dtype="float64"),
        "s2_persistence": s_per.to_numpy(dtype="float64"),
        "s2_amount": s_amt.to_numpy(dtype="float64"),
        "s2_calm_fresh": s_calm_fresh.to_numpy(dtype="float64"),
    }, index=panel.index)
    valid_cnt = comps.notna().sum(axis=1).to_numpy(dtype="int8")
    is_complete = valid_cnt == 5
    score_v2 = (
        w["breakout_40"] * comps["s2_breakout_40"]
        + w["volume_40"] * comps["s2_volume_40"]
        + w["persistence"] * comps["s2_persistence"]
        + w["amount"] * comps["s2_amount"]
        + w["calm_fresh"] * comps["s2_calm_fresh"]
    ).where(is_complete, np.nan)

    out = comps.copy()
    out["score_v2_valid_components"] = valid_cnt
    out["score_v2_is_complete"] = is_complete
    out["surge_score_v2"] = score_v2.to_numpy(dtype="float64")
    return out


def compute_raw_vs_tr_attribution(
    panel: pd.DataFrame,
    tr_ld: dict[str, np.ndarray],
    sidx_to_date: dict[int, date],
    *,
    horizon: int,
    profit_take: float,
    stop_loss: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare exact Triple-Barrier outcomes on ``raw`` vs ``tr_verified`` OHLC."""
    raw_res = compute_vectorized_triple_barrier_and_speed(
        panel,
        sidx_to_date,
        horizons=(horizon,),
        profit_take=profit_take,
        stop_loss=stop_loss,
        price_prefix="raw_",
        complete_status="complete_raw_unadjusted",
    )[horizon]

    tr_ok = tr_ld["label_status"] == STATUS_COMPLETE
    raw_ok = raw_res["label_status"] == "complete_raw_unadjusted"
    common = tr_ok & raw_ok
    near_ca_fwd = panel["ca_fwd_20s_posthoc"].to_numpy(dtype=bool)
    codes = panel["stock_code"].astype(str).to_numpy()

    def _slice_row(label: str, mask: np.ndarray) -> dict:
        n_rows = int(mask.sum())
        if n_rows == 0:
            return {
                "slice": label, "common_complete_rows": 0,
                "raw_only_complete_rows": int((raw_ok & (~tr_ok)).sum()),
                "tr_only_complete_rows": int((tr_ok & (~raw_ok)).sum()),
                "raw_upper_hit_rate": np.nan, "tr_upper_hit_rate": np.nan,
                "raw_lower_hit_rate": np.nan, "tr_lower_hit_rate": np.nan,
                "raw_gross_return_mean": np.nan, "tr_gross_return_mean": np.nan,
                "outcome_flip_count": 0, "outcome_flip_rate": np.nan,
                "label_flip_count": 0, "label_flip_rate": np.nan,
            }
        flips = raw_res["outcome_code"][mask] != tr_ld["outcome_code"][mask]
        lbl_flips = raw_res["barrier_label"][mask] != tr_ld["barrier_label"][mask]
        return {
            "slice": label,
            "common_complete_rows": n_rows,
            "raw_only_complete_rows": int((raw_ok & (~tr_ok)).sum()),
            "tr_only_complete_rows": int((tr_ok & (~raw_ok)).sum()),
            "raw_upper_hit_rate": float(np.mean(raw_res["barrier_label"][mask])),
            "tr_upper_hit_rate": float(np.mean(tr_ld["barrier_label"][mask])),
            "raw_lower_hit_rate": float(np.mean(raw_res["outcome_code"][mask] == OUTCOME_LOWER_HIT)),
            "tr_lower_hit_rate": float(np.mean(tr_ld["outcome_code"][mask] == OUTCOME_LOWER_HIT)),
            "raw_gross_return_mean": float(np.nanmean(raw_res["gross_return"][mask])),
            "tr_gross_return_mean": float(np.nanmean(tr_ld["gross_return"][mask])),
            "outcome_flip_count": int(flips.sum()),
            "outcome_flip_rate": float(np.mean(flips)),
            "label_flip_count": int(lbl_flips.sum()),
            "label_flip_rate": float(np.mean(lbl_flips)),
        }

    attr_df = pd.DataFrame([
        _slice_row("all_common_complete", common),
        _slice_row("ca_window_20s_posthoc", common & near_ca_fwd),
        _slice_row("far_from_ca_posthoc", common & (~near_ca_fwd)),
    ])
    all_flips = common & (raw_res["outcome_code"] != tr_ld["outcome_code"])
    if all_flips.any():
        flip_df = (
            pd.DataFrame({"stock_code": codes[all_flips], "in_ca_window": near_ca_fwd[all_flips]})
            .groupby("stock_code", as_index=False)
            .agg(outcome_flip_rows=("in_ca_window", "count"), ca_window_flip_rows=("in_ca_window", "sum"))
            .sort_values("outcome_flip_rows", ascending=False)
            .head(30)
        )
    else:
        flip_df = pd.DataFrame(columns=["stock_code", "outcome_flip_rows", "ca_window_flip_rows"])
    return attr_df, flip_df


def _summarize_mask(
    name: str,
    mask_raw: np.ndarray,
    code_id: np.ndarray,
    sidx: np.ndarray,
    lbl_dict: dict[str, np.ndarray],
    *,
    cooldown_sessions: int,
    base_upper_rate: float,
    months_span: float,
    profit_take: float,
    stop_loss: float,
    extra: dict | None = None,
) -> dict:
    dedup = deduplicate_causal_mask(code_id, sidx, mask_raw, cooldown_sessions)
    sig_n = int(dedup.sum())
    valid_mask = dedup & (lbl_dict["label_status"] == STATUS_COMPLETE)
    valid_n = int(valid_mask.sum())
    incomp_n = sig_n - valid_n
    cov = (valid_n / float(sig_n)) if sig_n > 0 else np.nan
    row = {
        "rule": name,
        "raw_trigger_rows": int(mask_raw.sum()),
        "signal_count": sig_n,
        "signals_per_month": (sig_n / months_span) if months_span > 0 else np.nan,
        "valid_label_count": valid_n,
        "incomplete_count": incomp_n,
        "valid_label_coverage": cov,
        "baseline_upper_rate": base_upper_rate,
    }
    if valid_n > 0:
        lbl = lbl_dict["barrier_label"][valid_mask]
        outc = lbl_dict["outcome_code"][valid_mask]
        gret = lbl_dict["gross_return"][valid_mask]
        u_rate = float(np.mean(lbl))
        l_rate = float(np.mean(outc == OUTCOME_LOWER_HIT))
        t_mask = outc == OUTCOME_TIMEOUT
        ul_sum = u_rate + l_rate
        row.update({
            "upper_hit_rate": u_rate,
            "upper_hit_any_rate": float(np.mean(lbl_dict["upper_hit_any"][valid_mask])),
            "lower_hit_rate": l_rate,
            "ambiguous_rate": float(np.mean(outc == OUTCOME_AMBIGUOUS)),
            "timeout_rate": float(np.mean(t_mask)),
            "u_over_ul": (u_rate / ul_sum) if ul_sum > 0 else np.nan,
            "barrier_ev_proxy": profit_take * u_rate + stop_loss * l_rate,
            "gross_return_mean": float(np.nanmean(gret)),
            "gross_return_median": float(np.nanmedian(gret)),
            "timeout_return_mean": float(np.nanmean(gret[t_mask])) if t_mask.any() else np.nan,
            "lift_vs_baseline": (u_rate / base_upper_rate) if (np.isfinite(base_upper_rate) and base_upper_rate > 0) else np.nan,
            "mfe_median": float(np.nanmedian(lbl_dict["mfe"][valid_mask])),
            "mae_median": float(np.nanmedian(lbl_dict["mae"][valid_mask])),
            "holding_sessions_median": float(np.nanmedian(lbl_dict["holding_sessions"][valid_mask])),
            "hit_10pct_3d_rate": float(np.nanmean(lbl_dict["hit_10pct_3d"][valid_mask])) if np.isfinite(lbl_dict["hit_10pct_3d"][valid_mask]).any() else np.nan,
            "hit_15pct_5d_rate": float(np.nanmean(lbl_dict["hit_15pct_5d"][valid_mask])) if np.isfinite(lbl_dict["hit_15pct_5d"][valid_mask]).any() else np.nan,
            "hit_20pct_10d_rate": float(np.nanmean(lbl_dict["hit_20pct_10d"][valid_mask])) if np.isfinite(lbl_dict["hit_20pct_10d"][valid_mask]).any() else np.nan,
        })
    else:
        row.update({
            "upper_hit_rate": np.nan, "upper_hit_any_rate": np.nan,
            "lower_hit_rate": np.nan, "ambiguous_rate": np.nan, "timeout_rate": np.nan,
            "u_over_ul": np.nan, "barrier_ev_proxy": np.nan,
            "gross_return_mean": np.nan, "gross_return_median": np.nan, "timeout_return_mean": np.nan,
            "lift_vs_baseline": np.nan, "mfe_median": np.nan, "mae_median": np.nan,
            "holding_sessions_median": np.nan, "hit_10pct_3d_rate": np.nan,
            "hit_15pct_5d_rate": np.nan, "hit_20pct_10d_rate": np.nan,
        })
    if extra:
        row.update(extra)
    return row


def run_surge_study(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path = "reports/phase2a4_surge_study",
    horizons: tuple[int, ...] = (10, 20, 30),
    primary_horizon: int = 20,
    profit_take: float = 0.30,
    stop_loss: float = -0.15,
    cooldown_sessions: int = 10,
    ca_proximity_sessions: int = 5,
    n_splits: int = 4,
    min_train_sessions: int = 250,
    test_sessions: int = 120,
    embargo_sessions: int = 20,
    save_features: bool = False,
) -> dict:
    """Run Phase 2A-4 gross upside-surge research suite on a v1.0.0 Parquet bundle."""
    bdir, manifest = validate_bundle_dir(bundle_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if primary_horizon not in horizons:
        horizons = tuple(sorted(set(horizons) | {primary_horizon}))

    feat_path = out_dir / "surge_features.parquet" if save_features else None
    LOG.info("Building strict XHKG session-window causal features from %s ...", bdir)
    panel = build_unified_surge_features(
        bdir,
        ca_proximity_sessions=ca_proximity_sessions,
        ca_forward_attr_sessions=primary_horizon,
        save_features_path=feat_path,
    )
    if panel.empty:
        raise ValueError(f"No joined HKD raw + tr_verified rows found in {bdir}")

    cal_df = pd.read_parquet(bdir / "trading_calendar.parquet")
    cal_df = cal_df[cal_df["exchange"] == "XHKG"].sort_values("session_index")
    cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
    sidx_to_date = dict(zip(cal_df["session_index"].astype(int), cal_df["trade_date"]))
    all_sessions = cal_df["trade_date"].tolist()

    LOG.info(
        "Computing vectorized Triple-Barrier (%s, +%d%% / %d%%) and speed metrics on %d rows ...",
        horizons, round(profit_take * 100), round(stop_loss * 100), len(panel),
    )
    tb_by_h = compute_vectorized_triple_barrier_and_speed(
        panel,
        sidx_to_date,
        horizons=horizons,
        profit_take=profit_take,
        stop_loss=stop_loss,
    )
    p_ld = tb_by_h[primary_horizon]

    # Window-coverage diagnostics (explicitly exposes rows dropped by strict XHKG RANGE windows).
    win_cov_rows = []
    for k in (5, 10, 20, 40):
        cnt_arr = panel[f"cnt_v{k}"].to_numpy(dtype="int64")
        win_cov_rows.append({
            "lookback_xhkg_sessions": k,
            "total_rows": int(len(panel)),
            "full_window_rows": int((cnt_arr == k).sum()),
            "partial_window_rows": int(((cnt_arr > 0) & (cnt_arr < k)).sum()),
            "empty_window_rows": int((cnt_arr == 0).sum()),
            "full_window_rate": float((cnt_arr == k).mean()),
        })
    pd.DataFrame(win_cov_rows).to_csv(out_dir / "window_coverage_diagnostics.csv", index=False)

    # Real raw vs tr_verified Triple-Barrier attribution (separate from coverage status counts).
    LOG.info("Computing raw vs tr_verified outcome attribution (h=%d) ...", primary_horizon)
    attr_df, flip_sec_df = compute_raw_vs_tr_attribution(
        panel, p_ld, sidx_to_date,
        horizon=primary_horizon, profit_take=profit_take, stop_loss=stop_loss,
    )
    attr_df.to_csv(out_dir / "raw_vs_tr_attribution.csv", index=False)
    flip_sec_df.to_csv(out_dir / "raw_vs_tr_flip_securities.csv", index=False)

    codes = panel["stock_code"].astype(str).to_numpy()
    code_id = pd.factorize(codes, sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    years = pd.to_datetime(panel["trade_date"]).dt.year.to_numpy(dtype="int32")
    unique_sessions = int(panel["session_index"].nunique())
    months_span = max(unique_sessions / 21.0, 1.0)

    amt = panel["amount"].to_numpy(dtype="float64")
    act20 = pd.to_numeric(panel["active_days_20"], errors="coerce").to_numpy(dtype="float64")
    amt_med20 = panel["amount_median_20"].to_numpy(dtype="float64")
    raw_c = panel["raw_close"].to_numpy(dtype="float64")
    cpos = panel["close_pos"].to_numpy(dtype="float64")
    rng20 = panel["range_20_prev"].to_numpy(dtype="float64")
    rv20 = panel["rv_20_prev"].to_numpy(dtype="float64")
    ret5 = panel["ret_5d"].to_numpy(dtype="float64")
    pers5 = pd.to_numeric(panel["persist_amt_5d"], errors="coerce").to_numpy(dtype="float64")
    brk10 = panel["breakout_10"].to_numpy(dtype=bool)
    brk20 = panel["breakout_20"].to_numpy(dtype=bool)
    brk40 = panel["breakout_40"].to_numpy(dtype=bool)
    high10 = panel["high_max_10_prev"].to_numpy(dtype="float64")
    tr_c = panel["tr_close"].to_numpy(dtype="float64")
    ca_prev = panel["ca_prev_5s"].to_numpy(dtype=bool)
    near_ca_posthoc = panel["near_ca_5s_posthoc"].to_numpy(dtype=bool)
    post_res = panel["is_post_resume"].to_numpy(dtype=bool)
    clean_posthoc_ok = (~near_ca_posthoc) & (~post_res)

    vr20_m = panel["vr20_mean"].to_numpy(dtype="float64")
    ar20 = panel["ar20_med"].to_numpy(dtype="float64")

    # Strict complete-component Surge Score v1 & v2 (no silent 0-fill).
    scores_df = compute_surge_scores(panel)
    scores_v2_df = compute_surge_scores_v2(panel)
    s1_complete = scores_df["score_is_complete"].to_numpy(dtype=bool)
    s2_complete = scores_v2_df["score_v2_is_complete"].to_numpy(dtype=bool)

    liq_10 = np.isfinite(act20) & (act20 >= 10)
    raw_ge_010 = np.isfinite(raw_c) & (raw_c >= 0.10)
    near_brk10 = np.isfinite(high10) & (high10 > 0) & (tr_c >= 0.95 * high10)

    def _core_masks(z_hkd: float = 1_000_000.0) -> dict[str, np.ndarray]:
        liq_z = liq_10 & (amt >= z_hkd)
        a = liq_z & (vr20_m >= 2.0)
        b = a & (ar20 >= 2.0)
        c20 = b & brk20 & (cpos >= 0.70)
        d_a2i = b & (rng20 <= 0.30) & (cpos >= 0.70) & near_brk10 & (pers5 >= 2)

        s1_pool = liq_z & s1_complete
        s1_rank = (
            scores_df["surge_score"]
            .where(s1_pool, np.nan)
            .groupby(panel["trade_date"])
            .rank(ascending=False, method="first")
            .to_numpy(dtype="float64")
        )
        e_top20 = s1_pool & (s1_rank <= 20)

        # Phase 2A-4 challengers (raw_close >= 0.10 excludes < 0.10 HKD noise tier).
        f_pvb40 = liq_z & raw_ge_010 & (vr20_m >= 2.0) & brk40 & (cpos >= 0.70)
        g_hybrid = (
            f_pvb40
            & (pers5 >= 3)
            & (rng20 <= 0.40)
            & np.isfinite(ret5) & (ret5 <= 0.35)
        )
        s2_pool = liq_z & raw_ge_010 & s2_complete
        s2_rank = (
            scores_v2_df["surge_score_v2"]
            .where(s2_pool, np.nan)
            .groupby(panel["trade_date"])
            .rank(ascending=False, method="first")
            .to_numpy(dtype="float64")
        )
        h_s2_top20 = s2_pool & (s2_rank <= 20)

        return {
            "A_VAS_VR20_AMT": a,
            "B_VAS_VR20_AR20_AMT": b,
            "C_PVB_20D": c20,
            "D_A2I_RNG30_P2": d_a2i,
            "E_SURGE_SCORE_TOP20": e_top20,
            "F_PVB_40D_CLEAN": f_pvb40,
            "G_HYBRID_FRESH_IGNITION": g_hybrid,
            "H_SURGE_SCORE_V2_TOP20": h_s2_top20,
        }

    core_masks = _core_masks(1_000_000.0)
    common_extra = {"profit_take": profit_take, "stop_loss": stop_loss}

    # 1. Progressive Ablation A..H across horizons (all vs post-hoc ex_ca_resume diagnostic).
    ablation_rows: list[dict] = []
    for h in horizons:
        ld = tb_by_h[h]
        for scope_name, scope_mask in (
            ("all", np.ones(len(panel), dtype=bool)),
            ("ex_ca_resume_posthoc", clean_posthoc_ok),
        ):
            base_valid = scope_mask & (ld["label_status"] == STATUS_COMPLETE)
            base_rate = float(np.mean(ld["barrier_label"][base_valid])) if base_valid.any() else np.nan
            for rule_name, m in core_masks.items():
                ablation_rows.append(
                    _summarize_mask(
                        rule_name, m & scope_mask, code_id, sidx, ld,
                        cooldown_sessions=cooldown_sessions, base_upper_rate=base_rate,
                        months_span=months_span, **common_extra,
                        extra={
                            "horizon": h, "scope": scope_name, "z_hkd": 1_000_000,
                            "active_days_min": 10,
                            "scope_note": "posthoc_diagnostic_only" if "posthoc" in scope_name else "causal_universe",
                        },
                    )
                )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "ablation_abcd.csv", index=False)

    p_base_valid = p_ld["label_status"] == STATUS_COMPLETE
    p_base_rate = float(np.mean(p_ld["barrier_label"][p_base_valid])) if p_base_valid.any() else np.nan
    grid_extra_base = {"evaluation_scope": "exploratory_in_sample_full_period"}

    # 2. Exploratory In-Sample Parameter Grids (explicitly tagged exploratory_in_sample_full_period).
    vas_rows: list[dict] = []
    for x in (5, 10, 20, 40):
        vr_mean_arr = panel[f"vr{x}_mean"].to_numpy(dtype="float64")
        vr_med_arr = panel[f"vr{x}_med"].to_numpy(dtype="float64")
        ar_arr = panel[f"ar{x}_med"].to_numpy(dtype="float64")
        if x == 20:
            for z in (300_000, 500_000, 1_000_000, 3_000_000, 5_000_000, 10_000_000):
                for y in (1.5, 2.0, 3.0, 4.0, 5.0):
                    for ar_t in (1.5, 2.0, 3.0):
                        m = liq_10 & (amt >= z) & (vr_mean_arr >= y) & (ar_arr >= ar_t)
                        vas_rows.append(_summarize_mask(
                            f"VAS_x20_mean_y{y}_ar{ar_t}_z{z//1000}k",
                            m, code_id, sidx, p_ld,
                            cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate,
                            months_span=months_span, **common_extra,
                            extra={**grid_extra_base, "lookback": x, "vr_mode": "mean", "vr_min": y, "ar_min": ar_t, "z_hkd": z, "active_days_min": 10},
                        ))
            for ad_min in (8, 10, 15):
                for vr_mode, vr_arr in (("mean", vr_mean_arr), ("median", vr_med_arr)):
                    for y in (2.0, 3.0, 5.0):
                        m = np.isfinite(act20) & (act20 >= ad_min) & (amt >= 1_000_000) & (vr_arr >= y) & (ar_arr >= 2.0)
                        vas_rows.append(_summarize_mask(
                            f"VAS_x20_{vr_mode}_y{y}_ar2.0_z1000k_ad{ad_min}",
                            m, code_id, sidx, p_ld,
                            cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate,
                            months_span=months_span, **common_extra,
                            extra={**grid_extra_base, "lookback": x, "vr_mode": vr_mode, "vr_min": y, "ar_min": 2.0, "z_hkd": 1_000_000, "active_days_min": ad_min},
                        ))
        else:
            for y in (2.0, 3.0, 5.0):
                for z in (500_000, 1_000_000, 3_000_000):
                    m = liq_10 & (amt >= z) & (vr_mean_arr >= y) & (ar_arr >= 2.0)
                    vas_rows.append(_summarize_mask(
                        f"VAS_x{x}_mean_y{y}_ar2.0_z{z//1000}k",
                        m, code_id, sidx, p_ld,
                        cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate,
                        months_span=months_span, **common_extra,
                        extra={**grid_extra_base, "lookback": x, "vr_mode": "mean", "vr_min": y, "ar_min": 2.0, "z_hkd": z, "active_days_min": 10},
                    ))
    pd.DataFrame(vas_rows).to_csv(out_dir / "parameter_grid_vas.csv", index=False)

    pvb_rows: list[dict] = []
    for brk_d, brk_arr in ((10, brk10), (20, brk20), (40, brk40)):
        for z in (500_000, 1_000_000, 3_000_000, 5_000_000):
            for cp_min in (0.5, 0.7, 0.8):
                m = liq_10 & (amt >= z) & (vr20_m >= 2.0) & (ar20 >= 2.0) & brk_arr & (cpos >= cp_min)
                pvb_rows.append(_summarize_mask(
                    f"PVB_b{brk_d}_cp{cp_min}_z{z//1000}k",
                    m, code_id, sidx, p_ld,
                    cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate,
                    months_span=months_span, **common_extra,
                    extra={**grid_extra_base, "breakout_days": brk_d, "close_pos_min": cp_min, "z_hkd": z},
                ))
    pd.DataFrame(pvb_rows).to_csv(out_dir / "parameter_grid_pvb.csv", index=False)

    a2i_rows: list[dict] = []
    for rmax in (0.20, 0.30, 0.40):
        for pmin in (1, 2, 3):
            for z in (500_000, 1_000_000, 3_000_000):
                m = liq_10 & (amt >= z) & (vr20_m >= 2.0) & (ar20 >= 2.0) & (rng20 <= rmax) & (cpos >= 0.70) & near_brk10 & (pers5 >= pmin)
                a2i_rows.append(_summarize_mask(
                    f"A2I_r{rmax}_p{pmin}_z{z//1000}k",
                    m, code_id, sidx, p_ld,
                    cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate,
                    months_span=months_span, **common_extra,
                    extra={**grid_extra_base, "range_20_max": rmax, "persist_5d_min": pmin, "z_hkd": z},
                ))
    pd.DataFrame(a2i_rows).to_csv(out_dir / "parameter_grid_a2i.csv", index=False)

    # 3. Surge Score v1 & v2 Top K (only complete-component rows enter ranking).
    score_rows: list[dict] = []
    for score_ver, sc_series, sc_ok in (
        ("v1", scores_df["surge_score"], s1_complete),
        ("v2", scores_v2_df["surge_score_v2"], s2_complete),
    ):
        for scope_name, scope_mask in (("all", np.ones(len(panel), dtype=bool)), ("ex_ca_resume_posthoc", clean_posthoc_ok)):
            s_base_valid = scope_mask & p_base_valid
            s_base_rate = float(np.mean(p_ld["barrier_label"][s_base_valid])) if s_base_valid.any() else np.nan
            pools = (
                [("unfiltered_liq10", liq_10), ("amt_ge_1m_liq10", liq_10 & (amt >= 1_000_000))]
                if score_ver == "v1"
                else [("amt_ge_1m_liq10_raw010", liq_10 & (amt >= 1_000_000) & raw_ge_010)]
            )
            for z_label, z_mask in pools:
                pool_mask = z_mask & scope_mask & sc_ok
                pool_rank = (
                    sc_series.where(pool_mask, np.nan)
                    .groupby(panel["trade_date"])
                    .rank(ascending=False, method="first")
                    .to_numpy(dtype="float64")
                )
                for top_k in (10, 20, 50):
                    score_rows.append(_summarize_mask(
                        f"SurgeScore_{score_ver}_Top{top_k}_{z_label}",
                        pool_mask & (pool_rank <= top_k), code_id, sidx, p_ld,
                        cooldown_sessions=cooldown_sessions, base_upper_rate=s_base_rate,
                        months_span=months_span, **common_extra,
                        extra={"score_version": score_ver, "top_k": top_k, "filter": z_label, "scope": scope_name},
                    ))
    pd.DataFrame(score_rows).to_csv(out_dir / "surge_score_topk.csv", index=False)

    # 4. Yearly Stability (A..H at Z=1M, primary horizon).
    yearly_rows: list[dict] = []
    for yr in sorted(np.unique(years).tolist()):
        ymask = years == yr
        y_months = max(len(np.unique(sidx[ymask])) / 21.0, 1.0 / 21.0)
        y_base = float(np.mean(p_ld["barrier_label"][ymask & p_base_valid])) if (ymask & p_base_valid).any() else np.nan
        for rule_name, m in core_masks.items():
            yearly_rows.append(_summarize_mask(
                rule_name, m & ymask, code_id, sidx, p_ld,
                cooldown_sessions=cooldown_sessions, base_upper_rate=y_base,
                months_span=y_months, **common_extra,
                extra={"year": int(yr), "horizon": primary_horizon},
            ))
    pd.DataFrame(yearly_rows).to_csv(out_dir / "yearly_stability.csv", index=False)

    # 5. Liquidity & raw_close tier diagnostics (strictly on raw amount/close).
    liq_rows: list[dict] = []
    amt_bins = [
        ("amt_med20_<100k", np.isfinite(amt_med20) & (amt_med20 < 100_000)),
        ("amt_med20_100k_500k", (amt_med20 >= 100_000) & (amt_med20 < 500_000)),
        ("amt_med20_500k_1m", (amt_med20 >= 500_000) & (amt_med20 < 1_000_000)),
        ("amt_med20_1m_3m", (amt_med20 >= 1_000_000) & (amt_med20 < 3_000_000)),
        ("amt_med20_3m_10m", (amt_med20 >= 3_000_000) & (amt_med20 < 10_000_000)),
        ("amt_med20_>=10m", amt_med20 >= 10_000_000),
        ("raw_close_<0.10", np.isfinite(raw_c) & (raw_c < 0.10)),
        ("raw_close_0.10_0.50", (raw_c >= 0.10) & (raw_c < 0.50)),
        ("raw_close_0.50_1.00", (raw_c >= 0.50) & (raw_c < 1.00)),
        ("raw_close_1.00_5.00", (raw_c >= 1.00) & (raw_c < 5.00)),
        ("raw_close_>=5.00", raw_c >= 5.00),
    ]
    for tier_name, tmask in amt_bins:
        b_m = tmask & p_base_valid
        b_rate = float(np.mean(p_ld["barrier_label"][b_m])) if b_m.any() else np.nan
        liq_rows.append(_summarize_mask(
            f"B_VAS_in_{tier_name}", core_masks["B_VAS_VR20_AR20_AMT"] & tmask,
            code_id, sidx, p_ld,
            cooldown_sessions=cooldown_sessions, base_upper_rate=b_rate,
            months_span=months_span, **common_extra,
            extra={"tier": tier_name, "tier_baseline_upper_rate": b_rate},
        ))
    pd.DataFrame(liq_rows).to_csv(out_dir / "liquidity_tier_diagnostics.csv", index=False)

    # 6. Realized volatility (rv_20_prev) stratified baseline & rule comparison (de-confounds vol chasing).
    rv_rows: list[dict] = []
    rv_bins = [
        ("rv20_<2%", np.isfinite(rv20) & (rv20 < 0.02)),
        ("rv20_2%_4%", (rv20 >= 0.02) & (rv20 < 0.04)),
        ("rv20_4%_6%", (rv20 >= 0.04) & (rv20 < 0.06)),
        ("rv20_6%_10%", (rv20 >= 0.06) & (rv20 < 0.10)),
        ("rv20_>=10%", rv20 >= 0.10),
    ]
    for rv_tier, rmask in rv_bins:
        rb_m = rmask & p_base_valid
        rb_rate = float(np.mean(p_ld["barrier_label"][rb_m])) if rb_m.any() else np.nan
        for rule_name in ("C_PVB_20D", "D_A2I_RNG30_P2", "E_SURGE_SCORE_TOP20", "F_PVB_40D_CLEAN", "G_HYBRID_FRESH_IGNITION", "H_SURGE_SCORE_V2_TOP20"):
            rv_rows.append(_summarize_mask(
                rule_name, core_masks[rule_name] & rmask,
                code_id, sidx, p_ld,
                cooldown_sessions=cooldown_sessions, base_upper_rate=rb_rate,
                months_span=months_span, **common_extra,
                extra={"rv20_tier": rv_tier, "tier_baseline_upper_rate": rb_rate},
            ))
    pd.DataFrame(rv_rows).to_csv(out_dir / "rv_20_tier_diagnostics.csv", index=False)

    # 7. Strictly-Forward Purged Walk-Forward on FIXED core rules A..H (separate from exploratory grids).
    wf_base = pd.DataFrame({
        "stock_code": codes,
        "signal_date": panel["trade_date"].to_numpy(),
        "window_end_date": p_ld["window_end_date"],
        "label_status": p_ld["label_status"],
        "barrier_label": p_ld["barrier_label"],
        "barrier_outcome": [OUTCOME_NAMES[int(x)] for x in p_ld["outcome_code"]],
        "upper_hit_any": p_ld["upper_hit_any"],
        "gross_return": p_ld["gross_return"],
        "mfe": p_ld["mfe"],
        "mae": p_ld["mae"],
        "holding_sessions": p_ld["holding_sessions"],
    })
    eligible_sidx = sidx[pd.notna(p_ld["window_end_date"])]
    avail_span = int(eligible_sidx.max() - eligible_sidx.min() + 1) if eligible_sidx.size > 0 else 0
    wf_frames: list[pd.DataFrame] = []
    if avail_span >= (min_train_sessions + test_sessions * n_splits):
        eff_train, eff_test, eff_splits = min_train_sessions, test_sessions, n_splits
    elif avail_span >= 60:
        eff_splits = min(n_splits, 2)
        eff_test = max(20, avail_span // (eff_splits + 2))
        eff_train = max(20, avail_span - eff_splits * eff_test)
    else:
        eff_splits = 0
        eff_train = eff_test = 0

    if eff_splits > 0:
        folds = generate_purged_walk_forward_splits(
            wf_base, all_sessions,
            n_splits=eff_splits, min_train_sessions=eff_train,
            test_sessions=eff_test, embargo_sessions=embargo_sessions, expanding=True,
        )
        for rule_name, m in core_masks.items():
            dedup = deduplicate_causal_mask(code_id, sidx, m, cooldown_sessions)
            wf_base["signal_triggered"] = dedup
            fres = evaluate_surge_folds(wf_base, folds)
            # Attach exact realized gross_return, u_over_ul, and barrier_ev_proxy per fold.
            ul_vals, ev_vals, gm_vals, gmed_vals, tm_vals = [], [], [], [], []
            for fold in folds:
                te_idx = fold.test_indices
                vm = dedup[te_idx] & (p_ld["label_status"][te_idx] == STATUS_COMPLETE)
                if vm.any():
                    g_sl = p_ld["gross_return"][te_idx][vm]
                    o_sl = p_ld["outcome_code"][te_idx][vm]
                    u_r = float(np.mean(p_ld["barrier_label"][te_idx][vm]))
                    l_r = float(np.mean(o_sl == OUTCOME_LOWER_HIT))
                    ul_vals.append(u_r / (u_r + l_r) if (u_r + l_r) > 0 else np.nan)
                    ev_vals.append(profit_take * u_r + stop_loss * l_r)
                    gm_vals.append(float(np.nanmean(g_sl)))
                    gmed_vals.append(float(np.nanmedian(g_sl)))
                    t_sl = o_sl == OUTCOME_TIMEOUT
                    tm_vals.append(float(np.nanmean(g_sl[t_sl])) if t_sl.any() else np.nan)
                else:
                    ul_vals.append(np.nan)
                    ev_vals.append(np.nan)
                    gm_vals.append(np.nan)
                    gmed_vals.append(np.nan)
                    tm_vals.append(np.nan)
            fres.insert(0, "rule", rule_name)
            fres["evaluation_scope"] = "fixed_rule_walk_forward_oos"
            fres["test_u_over_ul"] = ul_vals
            fres["test_barrier_ev_proxy"] = ev_vals
            fres["test_gross_return_mean"] = gm_vals
            fres["test_gross_return_median"] = gmed_vals
            fres["test_timeout_return_mean"] = tm_vals
            wf_frames.append(fres)
    wf_df = pd.concat(wf_frames, ignore_index=True) if wf_frames else pd.DataFrame()
    wf_df.to_csv(out_dir / "walk_forward_comparison.csv", index=False)

    # 8. Latest-session Top 50 preview + FULL-MARKET uncapped candidate pool (strictly causal tags).
    latest_date = panel["trade_date"].max()
    latest_mask = (panel["trade_date"] == latest_date).to_numpy()
    base_latest = panel.loc[latest_mask, [
        "stock_code", "trade_date", "board", "raw_close", "board_lot_notional", "amount",
        "active_days_20", "win_cov_20_status", "vr20_mean", "vr20_med", "vr40_mean", "ar20_med",
        "ret_5d", "ret_20d", "rv_20_prev", "close_pos", "breakout_10", "breakout_20", "breakout_40",
        "range_20_prev", "persist_amt_5d", "ca_prev_5s", "near_ca_5s_posthoc", "is_post_resume",
    ]].copy()
    base_latest["surge_score"] = scores_df.loc[latest_mask, "surge_score"].to_numpy()
    base_latest["surge_rank"] = scores_df.loc[latest_mask, "surge_rank"].to_numpy()
    base_latest["score_valid_components"] = scores_df.loc[latest_mask, "score_valid_components"].to_numpy()
    base_latest["score_is_complete"] = scores_df.loc[latest_mask, "score_is_complete"].to_numpy()
    base_latest["surge_score_v2"] = scores_v2_df.loc[latest_mask, "surge_score_v2"].to_numpy()
    base_latest["score_v2_is_complete"] = scores_v2_df.loc[latest_mask, "score_v2_is_complete"].to_numpy()
    for rule_name, m in core_masks.items():
        base_latest[rule_name] = m[latest_mask]
    base_latest.sort_values("surge_rank", na_position="last").head(50).to_csv(
        out_dir / "latest_signals_preview.csv", index=False
    )
    cand_any = (
        base_latest["C_PVB_20D"] | base_latest["D_A2I_RNG30_P2"]
        | base_latest["F_PVB_40D_CLEAN"] | base_latest["G_HYBRID_FRESH_IGNITION"]
        | base_latest["H_SURGE_SCORE_V2_TOP20"]
    )
    full_cands = base_latest.loc[cand_any].sort_values(
        ["G_HYBRID_FRESH_IGNITION", "F_PVB_40D_CLEAN", "surge_score_v2", "surge_score"],
        ascending=[False, False, False, False],
        na_position="last",
    )
    full_cands.to_csv(out_dir / "latest_candidates_full_market.csv", index=False)

    # 9. Honest filename for tr_verified_coverage status counts (NOT raw vs tr performance attribution).
    cov_path = bdir / "tr_verified_coverage.parquet"
    cov_summary_md = ""
    if cov_path.exists():
        cov_df = pd.read_parquet(cov_path)
        cov_counts = cov_df["tr_status"].value_counts().reset_index()
        cov_counts.columns = ["tr_status", "securities"]
        cov_counts.to_csv(out_dir / "tr_verified_status_counts.csv", index=False)
        cov_summary_md = "\n".join(
            f"- `{r['tr_status']}`: **{int(r['securities'])}** securities"
            for _, r in cov_counts.iterrows()
        )

    def _md_table(df: pd.DataFrame, cols: list[str]) -> str:
        if df.empty:
            return "_No rows._"
        sub = df[cols].copy()
        for c in sub.columns:
            if "lift" in c or c.endswith("_per_month"):
                sub[c] = sub[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "n/a")
            elif c.endswith("_rate") or c.endswith("_coverage") or c.endswith("_mean") or c == "u_over_ul" or c == "test_u_over_ul":
                if "return_mean" in c or "ret_mean" in c or "ev_proxy" in c:
                    sub[c] = sub[c].map(lambda v: f"{v*100:+.2f}%" if pd.notna(v) else "n/a")
                else:
                    sub[c] = sub[c].map(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "n/a")
            elif "ev_proxy" in c or (c.endswith("_median") and "holding" not in c):
                sub[c] = sub[c].map(lambda v: f"{v*100:+.2f}%" if pd.notna(v) else "n/a")
        header = "| " + " | ".join(sub.columns) + " |"
        sep = "| " + " | ".join("---" for _ in sub.columns) + " |"
        body = ["| " + " | ".join(str(x) for x in r) + " |" for r in sub.itertuples(index=False, name=None)]
        return "\n".join([header, sep, *body])

    primary_abl = ablation_df[(ablation_df["horizon"] == primary_horizon) & (ablation_df["scope"] == "all")]
    abl_cols = [
        "rule", "signal_count", "signals_per_month", "upper_hit_rate", "upper_hit_any_rate",
        "lower_hit_rate", "u_over_ul", "barrier_ev_proxy", "gross_return_mean", "timeout_return_mean",
        "lift_vs_baseline", "hit_10pct_3d_rate", "holding_sessions_median",
    ]
    wf_summary = (
        wf_df.groupby("rule", as_index=False).agg(
            folds=("fold_id", "count"),
            signals=("test_valid_label_count", "sum"),
            upper_hit_mean=("test_upper_hit_rate", "mean"),
            lower_hit_mean=("test_lower_hit_rate", "mean"),
            u_over_ul_mean=("test_u_over_ul", "mean"),
            gross_ret_mean=("test_gross_return_mean", "mean"),
            lift_mean=("lift_vs_train_baseline", "mean"),
            immature_excluded=("excluded_immature_count", "max"),
        )
        if not wf_df.empty
        else pd.DataFrame()
    )
    win20_full_pct = float((panel["cnt_v20"] == 20).mean() * 100.0)
    win40_full_pct = float((panel["cnt_v40"] == 40).mean() * 100.0)
    report_lines = [
        "# Phase 2A-4 Gross Upside-Surge Research Report (Strict XHKG Session Windows)",
        "",
        f"- Study schema: `{STUDY_SCHEMA_VERSION}` | Data bundle: `{bdir.name}` (schema `{manifest.get('schema_version')}`, policy `{manifest.get('policy_version')}`)",
        f"- Joined HKD `raw` + `tr_verified` rows: **{len(panel):,}** across **{panel['stock_code'].nunique():,}** securities (`{panel['trade_date'].min()}` ~ `{panel['trade_date'].max()}`)",
        f"- Strict XHKG `RANGE BETWEEN` lookback full-coverage rate: 20-session = **{win20_full_pct:.2f}%**, 40-session = **{win40_full_pct:.2f}%**",
        f"- Missingness guard: SurgeScore v1 incomplete rows = **{int((~s1_complete).sum()):,}** (never zero-filled); SurgeScore v2 incomplete = **{int((~s2_complete).sum()):,}**",
        f"- Corporate-action flags: causal `ca_prev_5s` = **{(ca_prev.mean()*100):.2f}%** | **post-hoc diagnostic** `near_ca_5s_posthoc` = **{(near_ca_posthoc.mean()*100):.2f}%** | `is_post_resume` = **{(post_res.mean()*100):.2f}%**",
        f"- Primary Triple-Barrier: `horizon={primary_horizon}`, `profit_take=+{profit_take*100:.0f}%`, `stop_loss={stop_loss*100:.0f}%`, `cooldown={cooldown_sessions}` XHKG sessions, **gross / no trading costs**",
        f"- Primary baseline (`h={primary_horizon}`, valid complete labels): **{int(p_base_valid.sum()):,}** rows, `upper_hit_rate = {p_base_rate*100:.2f}%`",
        "",
        "## 1. Core Rules A–H (`scope=all`, Primary Horizon)",
        "",
        _md_table(primary_abl, abl_cols),
        "",
        "## 2. Fixed-Rule Purged Walk-Forward OOS Summary (`embargo_applied=False`)",
        "",
        _md_table(wf_summary, list(wf_summary.columns)) if not wf_summary.empty else "_Session span too short for walk-forward folds._",
        "",
        "## 3. Real `raw` vs `tr_verified` Triple-Barrier Attribution (`h=20`)",
        "",
        _md_table(attr_df, ["slice", "common_complete_rows", "raw_upper_hit_rate", "tr_upper_hit_rate", "raw_gross_return_mean", "tr_gross_return_mean", "outcome_flip_count", "outcome_flip_rate"]),
        "",
        "## 4. `tr_verified` Per-Security Coverage Status Counts (`tr_verified_status_counts.csv`)",
        "",
        cov_summary_md or "_No tr_verified_coverage.parquet in bundle._",
        "",
        "## 5. Latest-Session Full-Market Candidates",
        "",
        f"- Date: `{latest_date}` | Full-market uncapped rows passing any of `C`/`D`/`F`/`G`/`H`: **{len(full_cands):,}** (`latest_candidates_full_market.csv`)",
        "",
        "## Known Evidence Boundaries",
        "",
        "- `ex_ca_resume_posthoc` uses future `ca_sidx` (`±5s`) and is strictly a **post-hoc robustness diagnostic**, never a live filter.",
        "- `parameter_grid_*.csv` are tagged `exploratory_in_sample_full_period`; only `walk_forward_comparison.csv` evaluates fixed rules out-of-sample.",
        "- `delisting_status_available: false` (`current_survivors_backfill` — survivorship bias).",
        "- All returns are **gross price path moves without trading costs, stamp duty, levies, or slippage**.",
    ]
    report_path = out_dir / "surge_study_latest.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary = {
        "study_schema_version": STUDY_SCHEMA_VERSION,
        "bundle_dir": str(bdir),
        "output_dir": str(out_dir),
        "report_path": str(report_path),
        "rows": int(len(panel)),
        "securities": int(panel["stock_code"].nunique()),
        "primary_horizon": primary_horizon,
        "baseline_upper_hit_rate": p_base_rate,
        "walk_forward_folds": int(eff_splits),
        "latest_full_candidates": int(len(full_cands)),
        "win20_full_rate": float((panel["cnt_v20"] == 20).mean()),
        "win40_full_rate": float((panel["cnt_v40"] == 40).mean()),
        "s1_incomplete_rows": int((~s1_complete).sum()),
        "s2_incomplete_rows": int((~s2_complete).sum()),
    }
    LOG.info("Completed Phase 2A-4 surge study: %s", summary)
    return summary
