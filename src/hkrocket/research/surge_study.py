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

# Default interpretable Surge Score weights (research hypothesis, to be verified OOS).
DEFAULT_SCORE_WEIGHTS = {
    "amount": 0.30,
    "volume": 0.20,
    "price": 0.25,
    "breakout": 0.15,
    "persistence": 0.10,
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
    persist_multiplier: float = 1.5,
    save_features_path: Path | None = None,
) -> pd.DataFrame:
    """Compute strictly causal (<= signal_date) surge features from a v1.0.0 Parquet bundle.

    Price-base discipline:
    - ``raw`` bars feed volume ratios (VR5/10/20/40 mean & median), amount ratios (AR5/10/20/40
      median), exact HKD ``amount``, ``active_days_20``, ``board_lot_notional``, and liquidity
      tiers. Missing ``amount`` is never synthesized from ``close * volume``.
    - ``tr_verified`` bars feed returns (1/5/10/20d), ``close_pos``, breakouts (10/20/40d),
      and lagged consolidation range (``range_20_prev``).
    - Windows require full prior observation count so warm-up bars return NULL instead of
      noisy partial-window ratios.
    """
    raw_p = _sql_quote(str(bundle_dir / "daily_bars_raw.parquet"))
    tr_p = _sql_quote(str(bundle_dir / "daily_bars_tr_verified.parquet"))
    sec_p = _sql_quote(str(bundle_dir / "securities.parquet"))
    cal_p = _sql_quote(str(bundle_dir / "trading_calendar.parquet"))
    ca_p = _sql_quote(str(bundle_dir / "corporate_actions.parquet"))
    tc_actions_sql = ", ".join(_sql_quote(a) for a in _REAL_TC_ACTIONS)
    ca_prox = int(ca_proximity_sessions)
    p_mult = float(persist_multiplier)

    con = duckdb.connect()
    try:
        query = f"""
        WITH cal AS (
            SELECT trade_date, session_index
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
        base_win AS (
            SELECT
                *,
                session_index - LAG(session_index, 1) OVER w AS prev_gap_sessions,
                session_index - LAG(session_index, 20) OVER w AS prev_20_span_sessions,
                COUNT(volume) OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS cnt_v5,
                AVG(volume) OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS vol_mean_5,
                MEDIAN(volume) OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS vol_med_5,
                COUNT(volume) OVER (w ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_v10,
                AVG(volume) OVER (w ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS vol_mean_10,
                MEDIAN(volume) OVER (w ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS vol_med_10,
                COUNT(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_v20,
                AVG(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS vol_mean_20,
                MEDIAN(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS vol_med_20,
                COUNT(volume) OVER (w ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_v40,
                AVG(volume) OVER (w ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS vol_mean_40,
                MEDIAN(volume) OVER (w ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS vol_med_40,
                COUNT(amount) OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS cnt_a5,
                MEDIAN(amount) OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS amt_med_5,
                COUNT(amount) OVER (w ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_a10,
                MEDIAN(amount) OVER (w ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS amt_med_10,
                COUNT(amount) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_a20,
                MEDIAN(amount) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS amt_med_20,
                COUNT(amount) OVER (w ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_a40,
                MEDIAN(amount) OVER (w ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS amt_med_40,
                SUM(CASE WHEN volume > 0 THEN 1 ELSE 0 END) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS active_days_20_raw,
                COUNT(tr_high) OVER (w ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_h10,
                MAX(tr_high) OVER (w ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS high_max_10_prev,
                COUNT(tr_high) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_h20,
                MAX(tr_high) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS high_max_20_prev,
                MIN(tr_low) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS low_min_20_prev,
                MEDIAN(tr_close) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS close_med_20_prev,
                COUNT(tr_high) OVER (w ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_h40,
                MAX(tr_high) OVER (w ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS high_max_40_prev,
                LAG(tr_close, 1) OVER w AS tr_close_l1,
                LAG(tr_close, 5) OVER w AS tr_close_l5,
                LAG(tr_close, 10) OVER w AS tr_close_l10,
                LAG(tr_close, 20) OVER w AS tr_close_l20
            FROM joined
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
                    ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
                ) AS persist_amt_5d
            FROM with_flags f
        ),
        ca_flagged AS (
            SELECT
                p.stock_code,
                p.trade_date,
                COALESCE(BOOL_OR(ABS(p.session_index - c.ca_sidx) <= {ca_prox}), FALSE) AS near_ca_5s
            FROM persisted p
            LEFT JOIN ca_events c
              ON p.stock_code = c.stock_code
             AND c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index + {ca_prox}
            GROUP BY p.stock_code, p.trade_date
        )
        SELECT
            p.stock_code,
            p.trade_date,
            CAST(p.session_index AS INTEGER) AS session_index,
            p.board,
            CAST(p.board_lot AS DOUBLE) AS board_lot,
            p.raw_close,
            p.raw_close * CAST(p.board_lot AS DOUBLE) AS board_lot_notional,
            p.volume,
            p.amount,
            p.tr_open,
            p.tr_high,
            p.tr_low,
            p.tr_close,
            CAST(p.prev_gap_sessions AS INTEGER) AS prev_gap_sessions,
            CAST(p.prev_20_span_sessions AS INTEGER) AS prev_20_span_sessions,
            COALESCE(p.prev_gap_sessions > 1, FALSE) AS is_post_resume,
            COALESCE(cf.near_ca_5s, FALSE) AS near_ca_5s,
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
            CASE WHEN p.tr_close_l1 > 0 THEN p.tr_close / p.tr_close_l1 - 1.0 ELSE NULL END AS ret_1d,
            CASE WHEN p.tr_close_l5 > 0 THEN p.tr_close / p.tr_close_l5 - 1.0 ELSE NULL END AS ret_5d,
            CASE WHEN p.tr_close_l10 > 0 THEN p.tr_close / p.tr_close_l10 - 1.0 ELSE NULL END AS ret_10d,
            CASE WHEN p.tr_close_l20 > 0 THEN p.tr_close / p.tr_close_l20 - 1.0 ELSE NULL END AS ret_20d,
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
    opens = pd.to_numeric(panel["tr_open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(panel["tr_high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(panel["tr_low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(panel["tr_close"], errors="coerce").to_numpy(dtype="float64")
    vols = pd.to_numeric(panel["volume"], errors="coerce").to_numpy(dtype="float64")

    # Compute per-security max session_index via vectorized group bounds.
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

        # Full coverage (min_window_coverage == 1.0) on strictly increasing integer sidx
        # means offset +horizon belongs to the same security and equals next_sidx + horizon - 1.
        full_cov = np.zeros(n, dtype=bool)
        if n > horizon:
            full_cov[:-horizon] = (
                (code_id[horizon:] == code_id[:-horizon])
                & (sidx[horizon:] == target_end[:-horizon])
            )
        gap_win = (~immature) & (~gap_entry_fail) & (~bad_entry) & (~full_cov)
        if gap_win.any():
            # Classify sparse incomplete windows identically to triple_barrier.py.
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

                statuses[v_idx] = STATUS_COMPLETE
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
    """Compute strictly cross-sectional (same-date) percentile-ranked Surge Score (Algorithm D)."""
    w = weights if weights is not None else DEFAULT_SCORE_WEIGHTS
    dates = panel["trade_date"]

    def _pct(series: pd.Series) -> pd.Series:
        num = pd.to_numeric(series, errors="coerce")
        return num.groupby(dates).rank(pct=True, method="average").fillna(0.0)

    ar_s = 0.5 * _pct(panel["ar20_med"]) + 0.5 * _pct(panel["amount"])
    vol_s = 0.5 * _pct(panel["vr20_mean"]) + 0.5 * _pct(panel["vr20_med"])
    px_s = 0.5 * _pct(panel["ret_5d"]) + 0.5 * _pct(panel["ret_20d"])

    b10_ratio = pd.to_numeric(panel["tr_close"], errors="coerce") / pd.to_numeric(
        panel["high_max_10_prev"], errors="coerce"
    ).replace(0, np.nan)
    b20_ratio = pd.to_numeric(panel["tr_close"], errors="coerce") / pd.to_numeric(
        panel["high_max_20_prev"], errors="coerce"
    ).replace(0, np.nan)
    brk_s = 0.5 * _pct(b10_ratio) + 0.5 * _pct(b20_ratio)
    per_s = _pct(panel["persist_amt_5d"])

    score = (
        w["amount"] * ar_s
        + w["volume"] * vol_s
        + w["price"] * px_s
        + w["breakout"] * brk_s
        + w["persistence"] * per_s
    )
    out = pd.DataFrame({
        "s_amount": ar_s.to_numpy(dtype="float64"),
        "s_volume": vol_s.to_numpy(dtype="float64"),
        "s_price": px_s.to_numpy(dtype="float64"),
        "s_breakout": brk_s.to_numpy(dtype="float64"),
        "s_persistence": per_s.to_numpy(dtype="float64"),
        "surge_score": score.to_numpy(dtype="float64"),
    }, index=panel.index)
    # Daily rank within date (1 = highest score) on rows with full 20-day baseline.
    eligible = panel["active_days_20"].notna() & panel["amount"].notna() & (panel["amount"] > 0)
    rank_vals = out["surge_score"].where(eligible, np.nan).groupby(dates).rank(ascending=False, method="first")
    out["surge_rank"] = rank_vals.to_numpy(dtype="float64")
    return out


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
        u_rate = float(np.mean(lbl))
        u_any = float(np.mean(lbl_dict["upper_hit_any"][valid_mask]))
        row.update({
            "upper_hit_rate": u_rate,
            "upper_hit_any_rate": u_any,
            "lower_hit_rate": float(np.mean(outc == OUTCOME_LOWER_HIT)),
            "ambiguous_rate": float(np.mean(outc == OUTCOME_AMBIGUOUS)),
            "timeout_rate": float(np.mean(outc == OUTCOME_TIMEOUT)),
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
    output_dir: str | Path = "reports/phase2a3_surge_study",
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
    """Run the full Phase 2A-3 gross upside-surge research suite on a v1.0.0 Parquet bundle."""
    bdir, manifest = validate_bundle_dir(bundle_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if primary_horizon not in horizons:
        horizons = tuple(sorted(set(horizons) | {primary_horizon}))

    feat_path = out_dir / "surge_features.parquet" if save_features else None
    LOG.info("Building strictly causal surge features from %s ...", bdir)
    panel = build_unified_surge_features(
        bdir,
        ca_proximity_sessions=ca_proximity_sessions,
        save_features_path=feat_path,
    )
    if panel.empty:
        raise ValueError(f"No joined HKD raw + tr_verified rows found in {bdir}")

    cal_df = pd.read_parquet(bdir / "trading_calendar.parquet")
    cal_df = cal_df[cal_df["exchange"] == "XHKG"].sort_values("session_index")
    cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
    sidx_to_date = dict(zip(cal_df["session_index"].astype(int), cal_df["trade_date"]))
    all_sessions = cal_df["trade_date"].tolist()

    LOG.info("Computing vectorized Triple-Barrier (%s, +%d%% / %d%%) and speed metrics on %d rows ...",
             horizons, round(profit_take * 100), round(stop_loss * 100), len(panel))
    tb_by_h = compute_vectorized_triple_barrier_and_speed(
        panel,
        sidx_to_date,
        horizons=horizons,
        profit_take=profit_take,
        stop_loss=stop_loss,
    )

    codes = panel["stock_code"].astype(str).to_numpy()
    code_id = pd.factorize(codes, sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    years = pd.to_datetime(panel["trade_date"]).dt.year.to_numpy(dtype="int32")
    unique_sessions = int(panel["session_index"].nunique())
    months_span = max(unique_sessions / 21.0, 1.0)

    # Vectorized feature arrays for fast rule evaluation.
    amt = panel["amount"].to_numpy(dtype="float64")
    act20 = pd.to_numeric(panel["active_days_20"], errors="coerce").to_numpy(dtype="float64")
    amt_med20 = panel["amount_median_20"].to_numpy(dtype="float64")
    raw_c = panel["raw_close"].to_numpy(dtype="float64")
    cpos = panel["close_pos"].to_numpy(dtype="float64")
    rng20 = panel["range_20_prev"].to_numpy(dtype="float64")
    pers5 = pd.to_numeric(panel["persist_amt_5d"], errors="coerce").to_numpy(dtype="float64")
    brk10 = panel["breakout_10"].to_numpy(dtype=bool)
    brk20 = panel["breakout_20"].to_numpy(dtype=bool)
    brk40 = panel["breakout_40"].to_numpy(dtype=bool)
    high10 = panel["high_max_10_prev"].to_numpy(dtype="float64")
    tr_c = panel["tr_close"].to_numpy(dtype="float64")
    near_ca = panel["near_ca_5s"].to_numpy(dtype=bool)
    post_res = panel["is_post_resume"].to_numpy(dtype=bool)
    clean_ok = (~near_ca) & (~post_res)

    vr20_m = panel["vr20_mean"].to_numpy(dtype="float64")
    ar20 = panel["ar20_med"].to_numpy(dtype="float64")

    # Compute Algorithm D: cross-sectional Surge Score (strictly same-date ranks).
    scores_df = compute_surge_scores(panel)

    # Base liquid universe masks (raw amount + active_days_20 only, NO qfq price cutoff).
    liq_10 = np.isfinite(act20) & (act20 >= 10)
    near_brk10 = np.isfinite(high10) & (high10 > 0) & (tr_c >= 0.95 * high10)

    def _core_masks(z_hkd: float = 1_000_000.0) -> dict[str, np.ndarray]:
        liq_z = liq_10 & (amt >= z_hkd)
        a = liq_z & (vr20_m >= 2.0)
        b = a & (ar20 >= 2.0)
        c20 = b & brk20 & (cpos >= 0.70)
        d_a2i = b & (rng20 <= 0.30) & (cpos >= 0.70) & near_brk10 & (pers5 >= 2)
        liq_rank = (
            scores_df["surge_score"]
            .where(liq_z, np.nan)
            .groupby(panel["trade_date"])
            .rank(ascending=False, method="first")
            .to_numpy(dtype="float64")
        )
        s_top20 = liq_z & (liq_rank <= 20)
        return {
            "A_VAS_VR20_AMT": a,
            "B_VAS_VR20_AR20_AMT": b,
            "C_PVB_20D": c20,
            "D_A2I_RNG30_P2": d_a2i,
            "E_SURGE_SCORE_TOP20": s_top20,
        }

    # 1. Progressive Ablation A/B/C/D + SurgeScore Top 20 across all horizons (all & ex_ca_resume).
    ablation_rows: list[dict] = []
    core_masks = _core_masks(1_000_000.0)
    for h in horizons:
        ld = tb_by_h[h]
        for scope_name, scope_mask in (("all", np.ones(len(panel), dtype=bool)), ("ex_ca_resume", clean_ok)):
            base_valid = scope_mask & (ld["label_status"] == STATUS_COMPLETE)
            base_rate = float(np.mean(ld["barrier_label"][base_valid])) if base_valid.any() else np.nan
            for rule_name, m in core_masks.items():
                ablation_rows.append(
                    _summarize_mask(
                        rule_name,
                        m & scope_mask,
                        code_id,
                        sidx,
                        ld,
                        cooldown_sessions=cooldown_sessions,
                        base_upper_rate=base_rate,
                        months_span=months_span,
                        extra={"horizon": h, "scope": scope_name, "z_hkd": 1_000_000, "active_days_min": 10},
                    )
                )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "ablation_abcd.csv", index=False)

    # Primary horizon baseline for parameter grids.
    p_ld = tb_by_h[primary_horizon]
    p_base_valid = p_ld["label_status"] == STATUS_COMPLETE
    p_base_rate = float(np.mean(p_ld["barrier_label"][p_base_valid])) if p_base_valid.any() else np.nan

    # 2. Parameter Grid: VAS (lookback x, mean vs median VR, y, AR, Z, active_days_20).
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
                            cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate, months_span=months_span,
                            extra={"lookback": x, "vr_mode": "mean", "vr_min": y, "ar_min": ar_t, "z_hkd": z, "active_days_min": 10},
                        ))
            # Median VR vs Mean VR + active_days_20 sweep at Z=1M, AR>=2.0.
            for ad_min in (8, 10, 15):
                for vr_mode, vr_arr in (("mean", vr_mean_arr), ("median", vr_med_arr)):
                    for y in (2.0, 3.0, 5.0):
                        m = np.isfinite(act20) & (act20 >= ad_min) & (amt >= 1_000_000) & (vr_arr >= y) & (ar_arr >= 2.0)
                        vas_rows.append(_summarize_mask(
                            f"VAS_x20_{vr_mode}_y{y}_ar2.0_z1000k_ad{ad_min}",
                            m, code_id, sidx, p_ld,
                            cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate, months_span=months_span,
                            extra={"lookback": x, "vr_mode": vr_mode, "vr_min": y, "ar_min": 2.0, "z_hkd": 1_000_000, "active_days_min": ad_min},
                        ))
        else:
            for y in (2.0, 3.0, 5.0):
                for z in (500_000, 1_000_000, 3_000_000):
                    m = liq_10 & (amt >= z) & (vr_mean_arr >= y) & (ar_arr >= 2.0)
                    vas_rows.append(_summarize_mask(
                        f"VAS_x{x}_mean_y{y}_ar2.0_z{z//1000}k",
                        m, code_id, sidx, p_ld,
                        cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate, months_span=months_span,
                        extra={"lookback": x, "vr_mode": "mean", "vr_min": y, "ar_min": 2.0, "z_hkd": z, "active_days_min": 10},
                    ))
    pd.DataFrame(vas_rows).to_csv(out_dir / "parameter_grid_vas.csv", index=False)

    # 3. Parameter Grid: PVB (breakout 10/20/40, Z, close_pos).
    pvb_rows: list[dict] = []
    for brk_d, brk_arr in ((10, brk10), (20, brk20), (40, brk40)):
        for z in (500_000, 1_000_000, 3_000_000, 5_000_000):
            for cp_min in (0.5, 0.7, 0.8):
                m = liq_10 & (amt >= z) & (vr20_m >= 2.0) & (ar20 >= 2.0) & brk_arr & (cpos >= cp_min)
                pvb_rows.append(_summarize_mask(
                    f"PVB_b{brk_d}_cp{cp_min}_z{z//1000}k",
                    m, code_id, sidx, p_ld,
                    cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate, months_span=months_span,
                    extra={"breakout_days": brk_d, "close_pos_min": cp_min, "z_hkd": z},
                ))
    pd.DataFrame(pvb_rows).to_csv(out_dir / "parameter_grid_pvb.csv", index=False)

    # 4. Parameter Grid: A2I (range_20_prev max, persist_amt_5d min, Z).
    a2i_rows: list[dict] = []
    for rmax in (0.20, 0.30, 0.40):
        for pmin in (1, 2, 3):
            for z in (500_000, 1_000_000, 3_000_000):
                m = liq_10 & (amt >= z) & (vr20_m >= 2.0) & (ar20 >= 2.0) & (rng20 <= rmax) & (cpos >= 0.70) & near_brk10 & (pers5 >= pmin)
                a2i_rows.append(_summarize_mask(
                    f"A2I_r{rmax}_p{pmin}_z{z//1000}k",
                    m, code_id, sidx, p_ld,
                    cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate, months_span=months_span,
                    extra={"range_20_max": rmax, "persist_5d_min": pmin, "z_hkd": z},
                ))
    pd.DataFrame(a2i_rows).to_csv(out_dir / "parameter_grid_a2i.csv", index=False)

    # 5. Algorithm D: Surge Score Top K (10 / 20 / 50), ranked within the target filter pool.
    score_rows: list[dict] = []
    for scope_name, scope_mask in (("all", np.ones(len(panel), dtype=bool)), ("ex_ca_resume", clean_ok)):
        s_base_valid = scope_mask & p_base_valid
        s_base_rate = float(np.mean(p_ld["barrier_label"][s_base_valid])) if s_base_valid.any() else np.nan
        for z_label, z_mask in (("unfiltered_liq10", liq_10), ("amt_ge_1m_liq10", liq_10 & (amt >= 1_000_000))):
            pool_mask = z_mask & scope_mask
            pool_rank = (
                scores_df["surge_score"]
                .where(pool_mask, np.nan)
                .groupby(panel["trade_date"])
                .rank(ascending=False, method="first")
                .to_numpy(dtype="float64")
            )
            for top_k in (10, 20, 50):
                m = pool_mask & (pool_rank <= top_k)
                score_rows.append(_summarize_mask(
                    f"SurgeScore_Top{top_k}_{z_label}",
                    m, code_id, sidx, p_ld,
                    cooldown_sessions=cooldown_sessions, base_upper_rate=s_base_rate, months_span=months_span,
                    extra={"top_k": top_k, "filter": z_label, "scope": scope_name},
                ))
    score_df = pd.DataFrame(score_rows)
    score_df.to_csv(out_dir / "surge_score_topk.csv", index=False)

    # 6. Yearly Stability (A/B/C/D/E at Z=1M, primary horizon).
    yearly_rows: list[dict] = []
    for yr in sorted(np.unique(years).tolist()):
        ymask = years == yr
        y_months = max(len(np.unique(sidx[ymask])) / 21.0, 1.0 / 21.0)
        y_base = float(np.mean(p_ld["barrier_label"][ymask & p_base_valid])) if (ymask & p_base_valid).any() else np.nan
        for rule_name, m in core_masks.items():
            yearly_rows.append(_summarize_mask(
                rule_name, m & ymask, code_id, sidx, p_ld,
                cooldown_sessions=cooldown_sessions, base_upper_rate=y_base, months_span=y_months,
                extra={"year": int(yr), "horizon": primary_horizon},
            ))
    yearly_df = pd.DataFrame(yearly_rows)
    yearly_df.to_csv(out_dir / "yearly_stability.csv", index=False)

    # 7. Diagnostics: Liquidity tiers (amount_median_20 & raw_close buckets — NEVER qfq prices).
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
            f"B_VAS_in_{tier_name}",
            core_masks["B_VAS_VR20_AR20_AMT"] & tmask,
            code_id, sidx, p_ld,
            cooldown_sessions=cooldown_sessions, base_upper_rate=b_rate, months_span=months_span,
            extra={"tier": tier_name, "tier_baseline_upper_rate": b_rate},
        ))
    pd.DataFrame(liq_rows).to_csv(out_dir / "liquidity_tier_diagnostics.csv", index=False)

    # 8. Strictly-Forward Purged Walk-Forward using hkrocket.research.validation directly.
    wf_base = pd.DataFrame({
        "stock_code": codes,
        "signal_date": panel["trade_date"].to_numpy(),
        "window_end_date": p_ld["window_end_date"],
        "label_status": p_ld["label_status"],
        "barrier_label": p_ld["barrier_label"],
        "barrier_outcome": [OUTCOME_NAMES[int(x)] for x in p_ld["outcome_code"]],
        "upper_hit_any": p_ld["upper_hit_any"],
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
            wf_base,
            all_sessions,
            n_splits=eff_splits,
            min_train_sessions=eff_train,
            test_sessions=eff_test,
            embargo_sessions=embargo_sessions,
            expanding=True,
        )
        for rule_name, m in core_masks.items():
            dedup = deduplicate_causal_mask(code_id, sidx, m, cooldown_sessions)
            wf_base["signal_triggered"] = dedup
            fres = evaluate_surge_folds(wf_base, folds)
            fres.insert(0, "rule", rule_name)
            wf_frames.append(fres)
    wf_df = pd.concat(wf_frames, ignore_index=True) if wf_frames else pd.DataFrame()
    wf_df.to_csv(out_dir / "walk_forward_comparison.csv", index=False)

    # 9. Latest-session Top 50 preview for immediate inspection.
    latest_date = panel["trade_date"].max()
    latest_mask = (panel["trade_date"] == latest_date).to_numpy()
    preview = panel.loc[latest_mask, [
        "stock_code", "trade_date", "board", "raw_close", "board_lot_notional", "amount",
        "active_days_20", "vr20_mean", "vr20_med", "ar20_med", "ret_5d", "ret_20d",
        "close_pos", "breakout_10", "breakout_20", "range_20_prev", "persist_amt_5d",
        "near_ca_5s", "is_post_resume",
    ]].copy()
    for col in ("surge_score", "surge_rank"):
        preview[col] = scores_df.loc[latest_mask, col].to_numpy()
    for rule_name, m in core_masks.items():
        preview[rule_name] = m[latest_mask]
    preview = preview.sort_values("surge_rank", na_position="last").head(50)
    preview.to_csv(out_dir / "latest_signals_preview.csv", index=False)

    # 10. Optional tr_verified coverage diagnostic copied alongside study outputs.
    cov_path = bdir / "tr_verified_coverage.parquet"
    cov_summary_md = ""
    if cov_path.exists():
        cov_df = pd.read_parquet(cov_path)
        cov_counts = cov_df["tr_status"].value_counts().reset_index()
        cov_counts.columns = ["tr_status", "securities"]
        cov_counts.to_csv(out_dir / "raw_vs_tr_diff_summary.csv", index=False)
        cov_summary_md = "\n".join(
            f"- `{r['tr_status']}`: **{int(r['securities'])}** securities"
            for _, r in cov_counts.iterrows()
        )

    # 11. Markdown Executive Report.
    def _md_table(df: pd.DataFrame, cols: list[str]) -> str:
        if df.empty:
            return "_No rows._"
        sub = df[cols].copy()
        for c in sub.columns:
            if "lift" in c or c.endswith("_per_month"):
                sub[c] = sub[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "n/a")
            elif c.endswith("_rate") or c.endswith("_coverage") or c.endswith("_mean"):
                sub[c] = sub[c].map(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "n/a")
            elif c.endswith("_median") and "holding" not in c:
                sub[c] = sub[c].map(lambda v: f"{v*100:+.2f}%" if pd.notna(v) else "n/a")
        header = "| " + " | ".join(sub.columns) + " |"
        sep = "| " + " | ".join("---" for _ in sub.columns) + " |"
        body = ["| " + " | ".join(str(x) for x in r) + " |" for r in sub.itertuples(index=False, name=None)]
        return "\n".join([header, sep, *body])

    primary_abl = ablation_df[ablation_df["horizon"] == primary_horizon]
    abl_cols = [
        "scope", "rule", "signal_count", "signals_per_month", "valid_label_coverage",
        "upper_hit_rate", "upper_hit_any_rate", "lower_hit_rate", "timeout_rate",
        "lift_vs_baseline", "hit_10pct_3d_rate", "hit_15pct_5d_rate", "hit_20pct_10d_rate",
        "mfe_median", "mae_median", "holding_sessions_median",
    ]
    wf_summary = (
        wf_df.groupby("rule", as_index=False).agg(
            folds=("fold_id", "count"),
            signals=("test_valid_label_count", "sum"),
            upper_hit_mean=("test_upper_hit_rate", "mean"),
            upper_hit_any_mean=("test_upper_hit_any_rate", "mean"),
            lift_mean=("lift_vs_train_baseline", "mean"),
            immature_excluded=("excluded_immature_count", "max"),
        )
        if not wf_df.empty
        else pd.DataFrame()
    )
    report_lines = [
        "# Phase 2A-3 Gross Upside-Surge Research Report",
        "",
        f"- Data product bundle: `{bdir.name}` (schema `{manifest.get('schema_version')}`, policy `{manifest.get('policy_version')}`)",
        f"- Joined HKD `raw` + `tr_verified` rows: **{len(panel):,}** across **{panel['stock_code'].nunique():,}** securities (`{panel['trade_date'].min()}` ~ `{panel['trade_date'].max()}`)",
        f"- Primary Triple-Barrier: `horizon={primary_horizon}`, `profit_take=+{profit_take*100:.0f}%`, `stop_loss={stop_loss*100:.0f}%`, `cooldown={cooldown_sessions}` XHKG sessions, **gross / no trading costs**",
        f"- Corporate action proximity flag: `±{ca_proximity_sessions}` XHKG sessions (`near_ca_5s` rate = **{(near_ca.mean()*100):.2f}%**); post-resume flag (`is_post_resume` rate = **{(post_res.mean()*100):.2f}%**)",
        f"- Primary baseline (`h={primary_horizon}`, valid complete labels): **{int(p_base_valid.sum()):,}** rows, `upper_hit_rate = {p_base_rate*100:.2f}%`",
        "",
        "## 1. Progressive Ablation A / B / C / D / SurgeScore (Primary Horizon)",
        "",
        _md_table(primary_abl, abl_cols),
        "",
        "## 2. Purged Walk-Forward Summary (Strictly Forward, `embargo_applied=False`)",
        "",
        _md_table(wf_summary, list(wf_summary.columns)) if not wf_summary.empty else "_Session span too short for walk-forward folds._",
        "",
        "## 3. Data Quality & Coverage (`tr_verified_coverage.parquet`)",
        "",
        cov_summary_md or "_No tr_verified_coverage.parquet in bundle._",
        "",
        "## 4. Output CSV Files",
        "",
        "- `ablation_abcd.csv` — Progressive A/B/C/D & SurgeScore Top 20 across horizons `(10, 20, 30)` and `all` vs `ex_ca_resume`",
        "- `parameter_grid_vas.csv` — Lookback `5/10/20/40`, mean vs median `VR`, `AR`, `Z (300k..10M)`, `active_days_20 (8/10/15)`",
        "- `parameter_grid_pvb.csv` — Breakout `10/20/40`, `close_pos`, `Z`",
        "- `parameter_grid_a2i.csv` — `range_20_prev`, `persist_amt_5d`, `Z`",
        "- `surge_score_topk.csv` — Daily cross-sectional SurgeScore `Top 10/20/50`",
        "- `yearly_stability.csv` — Per-year stability across A/B/C/D/E",
        "- `liquidity_tier_diagnostics.csv` — `amount_median_20` & **`raw_close`** bucket diagnostics",
        "- `walk_forward_comparison.csv` — Fold-by-fold Purged Walk-Forward metrics",
        "- `latest_signals_preview.csv` — Top 50 latest-session candidates",
        "",
        "## Known Evidence Boundaries",
        "",
        "- `delisting_status_available: false` (`current_survivors_backfill` — survivorship bias makes long-run upside rates optimistic).",
        "- All metrics are **gross price path moves without trading costs, stamp duty, levies, or slippage**.",
        "- `timeout` exits at last valid bar close; quiet interior `volume == 0` bars are not blocked (only entry requires `volume > 0`).",
        "- Do not interpret full-sample parameter grid peaks as optimal; select parameters only on training folds and verify on `walk_forward_comparison.csv` + `yearly_stability.csv`.",
    ]
    report_path = out_dir / "surge_study_latest.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary = {
        "bundle_dir": str(bdir),
        "output_dir": str(out_dir),
        "report_path": str(report_path),
        "rows": int(len(panel)),
        "securities": int(panel["stock_code"].nunique()),
        "primary_horizon": primary_horizon,
        "baseline_upper_hit_rate": p_base_rate,
        "walk_forward_folds": int(eff_splits),
        "ablation_rows": int(len(ablation_df)),
        "vas_grid_rows": int(len(vas_rows)),
        "pvb_grid_rows": int(len(pvb_rows)),
        "a2i_grid_rows": int(len(a2i_rows)),
    }
    LOG.info("Completed Phase 2A-3 surge study: %s", summary)
    return summary
