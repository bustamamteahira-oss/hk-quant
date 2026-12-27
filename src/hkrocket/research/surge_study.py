from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..progress import ProgressBar
from .validation import evaluate_surge_folds, generate_purged_walk_forward_splits

LOG = logging.getLogger(__name__)

STUDY_SCHEMA_VERSION = "2.1.0"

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
STATUS_INVALID_BARRIER = "invalid_barrier_params"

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

# Phase 2A-5 in-pool ignition ranker weights (applied strictly inside F_CALM_POOL).
DEFAULT_IGNITION_RANK_WEIGHTS = {
    "tightness": 0.30,
    "persistence": 0.25,
    "freshness": 0.25,
    "volume_40": 0.20,
}


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def validate_bundle_dir(
    bundle_dir: str | Path,
    *,
    verify_sha256: bool = True,
    require_ordinary_only: bool = True,
) -> tuple[Path, dict]:
    """Validate and load a v1.0.0 HK market data product bundle manifest fail-closed."""
    import re

    bdir = Path(bundle_dir).resolve()
    manifest_path = bdir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Data product manifest not found: {manifest_path}. "
            "Run 'hkrocket export-data-product' first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Bundle manifest {manifest_path} must be a JSON object")
    if require_ordinary_only and manifest.get("ordinary_only") is not True:
        raise ValueError(
            f"Data product bundle {bdir} has ordinary_only={manifest.get('ordinary_only')!r} "
            "(must be JSON boolean true); refusing non-ordinary universe unless explicitly allowed."
        )
    required_table_files: dict[str, str] = {
        "securities": "securities.parquet",
        "trading_calendar": "trading_calendar.parquet",
        "daily_bars_raw": "daily_bars_raw.parquet",
        "daily_bars_tr_verified": "daily_bars_tr_verified.parquet",
        "corporate_actions": "corporate_actions.parquet",
    }
    missing = [f for f in required_table_files.values() if not (bdir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Data product bundle {bdir} is missing required Parquet file(s): {missing}"
        )
    if verify_sha256:
        hex64 = re.compile(r"^[0-9a-fA-F]{64}$")
        tables = manifest.get("tables")
        if not isinstance(tables, dict) or not tables:
            raise ValueError(f"Bundle manifest {manifest_path} lacks 'tables' SHA256 metadata")
        missing_tables = [t for t in required_table_files if t not in tables]
        if missing_tables:
            raise ValueError(
                f"Bundle manifest {manifest_path} is missing required table SHA256 entries: {missing_tables}"
            )
        seen_files: dict[str, str] = {}
        for tname, meta in tables.items():
            if not isinstance(meta, dict):
                raise ValueError(f"Bundle manifest table entry '{tname}' must be an object")
            fname = meta.get("file")
            exp_sha = meta.get("sha256")
            if not isinstance(fname, str) or not fname.strip() or Path(fname).name != fname:
                raise ValueError(f"Bundle manifest table '{tname}' has missing or invalid filename: {fname!r}")
            if fname in seen_files:
                raise ValueError(
                    f"Bundle manifest table '{tname}' reuses filename {fname!r} already mapped to '{seen_files[fname]}'"
                )
            seen_files[fname] = tname
            if tname in required_table_files and fname != required_table_files[tname]:
                raise ValueError(
                    f"Bundle manifest table '{tname}' must reference {required_table_files[tname]!r}, got {fname!r}"
                )
            if not isinstance(exp_sha, str) or not hex64.match(exp_sha.strip()):
                raise ValueError(
                    f"Bundle manifest table '{tname}' ({fname}) has missing or invalid 64-hex sha256: {exp_sha!r}"
                )
            fpath = bdir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Bundle table '{tname}' listed in manifest is missing: {fpath}")
            if not fpath.is_file():
                raise ValueError(f"Bundle table '{tname}' path is not a regular file: {fpath}")
            actual_sha = _sha256_file(fpath)
            if actual_sha.lower() != exp_sha.strip().lower():
                raise ValueError(
                    f"Bundle SHA256 mismatch for {fname} ({tname}): expected {exp_sha}, got {actual_sha}"
                )
    return bdir, manifest


def build_unified_surge_features(
    bundle_dir: Path,
    *,
    ca_proximity_sessions: int = 5,
    ca_forward_attr_sessions: int = 20,
    persist_multiplier: float = 1.5,
    min_trade_date: date | None = None,
    save_features_path: Path | None = None,
) -> pd.DataFrame:
    """Compute strictly XHKG-session-indexed causal (<= signal_date) features from a v1.0.0 bundle.

    Phase 2A-4/2A-5 window contract (fixes bar-count stretching across suspensions):
    - Every rolling lookback (``VR5/10/20/40``, ``AR5/10/20/40``, ``active_days_20``,
      ``high_max_10/20/40_prev``, ``range_20_prev``, ``rv_20_prev``, ``persist_amt_5d``,
      ``tr_close_ma20_cur``) uses DuckDB ``RANGE BETWEEN ...`` on integer XHKG ``session_index``
      — NEVER ``ROWS BETWEEN``.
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
    - Optional ``min_trade_date`` pushes a date lower bound into Parquet scans so daily
      monitoring can evaluate the latest tail in seconds with identical feature formulas.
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
    date_filter_sql = ""
    if min_trade_date is not None:
        d_lit = _sql_quote(min_trade_date.isoformat())
        date_filter_sql = (
            f"\n              AND r.trade_date >= DATE {d_lit}"
            f"\n              AND a.trade_date >= DATE {d_lit}"
        )

    con = duckdb.connect()
    try:
        sec_cols = {
            str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({sec_p})").fetchall()
        }
        raw_cols = {
            str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({raw_p})").fetchall()
        }
        sec_it_sel = ", instrument_type" if "instrument_type" in sec_cols else ""
        joined_it_sel = ",\n                sec.instrument_type" if "instrument_type" in sec_cols else ""
        final_it_sel = ",\n            p.instrument_type" if "instrument_type" in sec_cols else ""
        joined_prov_sel = ",\n                r.provider_used" if "provider_used" in raw_cols else ""
        final_prov_sel = ",\n            p.provider_used" if "provider_used" in raw_cols else ""
        query = f"""
        WITH cal AS (
            SELECT trade_date, CAST(session_index AS BIGINT) AS session_index
            FROM read_parquet({cal_p})
            WHERE exchange = 'XHKG'
        ),
        sec AS (
            SELECT stock_code, name, board, board_lot{sec_it_sel}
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
                sec.board_lot{joined_it_sel}{joined_prov_sel},
                CAST(r.open AS DOUBLE) AS raw_open,
                CAST(r.high AS DOUBLE) AS raw_high,
                CAST(r.low AS DOUBLE) AS raw_low,
                CAST(r.close AS DOUBLE) AS raw_close,
                CAST(r.volume AS DOUBLE) AS volume,
                CASE
                    WHEN CAST(a.close AS DOUBLE) > 0 AND CAST(r.close AS DOUBLE) > 0
                    THEN CAST(r.volume AS DOUBLE) * (CAST(r.close AS DOUBLE) / CAST(a.close AS DOUBLE))
                    ELSE CAST(r.volume AS DOUBLE)
                END AS adj_vol,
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
              AND UPPER(COALESCE(a.currency, '')) = 'HKD'{date_filter_sql}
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
                CASE WHEN tr_close_l1 > 0 THEN tr_close / tr_close_l1 - 1.0 ELSE NULL END AS ret_1d,
                CASE
                    WHEN tr_high > tr_low AND amount > 0
                    THEN ((2.0 * tr_close - tr_high - tr_low) / (tr_high - tr_low)) * amount
                    ELSE NULL
                END AS clv_amt
            FROM with_lags
        ),
        base_win AS (
            SELECT
                *,
                -- Strict XHKG session-index RANGE windows (never ROWS BETWEEN).
                COUNT(volume) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS cnt_v5,
                AVG(volume) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS vol_mean_5,
                MEDIAN(volume) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS vol_med_5,
                AVG(adj_vol) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS adj_vol_mean_5,
                COUNT(volume) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_v10,
                AVG(volume) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS vol_mean_10,
                MEDIAN(volume) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS vol_med_10,
                COUNT(volume) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_v20,
                AVG(volume) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS vol_mean_20,
                MEDIAN(volume) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS vol_med_20,
                AVG(adj_vol) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS adj_vol_mean_20,
                COUNT(volume) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_v40,
                AVG(volume) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS vol_mean_40,
                MEDIAN(volume) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS vol_med_40,
                COUNT(amount) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS cnt_a5,
                MEDIAN(amount) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS amt_med_5,
                COUNT(amount) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_a10,
                MEDIAN(amount) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS amt_med_10,
                COUNT(amount) OVER (w RANGE BETWEEN 9 PRECEDING AND CURRENT ROW) AS cnt_a10_cur,
                SUM(amount) OVER (w RANGE BETWEEN 9 PRECEDING AND CURRENT ROW) AS tot_amt_10d,
                SUM(CASE WHEN ret_1d > 0 THEN amount ELSE 0.0 END) OVER (w RANGE BETWEEN 9 PRECEDING AND CURRENT ROW) AS up_amt_10d,
                SUM(clv_amt) OVER (w RANGE BETWEEN 9 PRECEDING AND CURRENT ROW) AS sum_clv_amt_10d,
                COUNT(amount) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_a20,
                MEDIAN(amount) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS amt_med_20,
                COUNT(amount) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_a40,
                MEDIAN(amount) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS amt_med_40,
                SUM(CASE WHEN volume > 0 THEN 1 ELSE 0 END) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS active_days_20_raw,
                COUNT(tr_high) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS cnt_h5,
                MAX(tr_high) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS high_max_5_prev,
                MIN(tr_low) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS low_min_5_prev,
                MEDIAN(tr_close) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS close_med_5_prev,
                COUNT(tr_high) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS cnt_h10,
                MAX(tr_high) OVER (w RANGE BETWEEN 10 PRECEDING AND 1 PRECEDING) AS high_max_10_prev,
                COUNT(tr_high) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS cnt_h20,
                MAX(tr_high) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS high_max_20_prev,
                MIN(tr_low) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS low_min_20_prev,
                MEDIAN(tr_close) OVER (w RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING) AS close_med_20_prev,
                COUNT(tr_high) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS cnt_h40,
                MAX(tr_high) OVER (w RANGE BETWEEN 40 PRECEDING AND 1 PRECEDING) AS high_max_40_prev,
                COUNT(tr_high) OVER (w RANGE BETWEEN 120 PRECEDING AND 1 PRECEDING) AS cnt_h120,
                MAX(tr_high) OVER (w RANGE BETWEEN 120 PRECEDING AND 1 PRECEDING) AS high_max_120_prev,
                COUNT(tr_close) OVER (w RANGE BETWEEN 19 PRECEDING AND CURRENT ROW) AS cnt_c20,
                AVG(tr_close) OVER (w RANGE BETWEEN 19 PRECEDING AND CURRENT ROW) AS tr_close_ma20_cur,
                COUNT(tr_close) OVER (w RANGE BETWEEN 59 PRECEDING AND CURRENT ROW) AS cnt_c60,
                AVG(tr_close) OVER (w RANGE BETWEEN 59 PRECEDING AND CURRENT ROW) AS ma60_cur,
                COUNT(ret_1d) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS cnt_ret5,
                STDDEV_SAMP(ret_1d) OVER (w RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS rv_5_raw,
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
                END AS is_high_amt_day,
                CASE
                    WHEN b.cnt_a20 = 20 AND b.amt_med_20 > 0 AND b.amount >= {p_mult} * b.amt_med_20 AND b.tr_close > b.tr_open THEN 1
                    ELSE 0
                END AS is_up_high_amt_day
            FROM base_win b
        ),
        persisted AS (
            SELECT
                f.*,
                SUM(is_high_amt_day) OVER (
                    PARTITION BY stock_code ORDER BY session_index
                    RANGE BETWEEN 4 PRECEDING AND CURRENT ROW
                ) AS persist_amt_5d,
                SUM(is_up_high_amt_day) OVER (
                    PARTITION BY stock_code ORDER BY session_index
                    RANGE BETWEEN 4 PRECEDING AND CURRENT ROW
                ) AS persist_up_amt_5d
            FROM with_flags f
        ),
        ca_flagged AS (
            SELECT
                p.stock_code,
                p.trade_date,
                BOOL_OR(c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index) AS ca_prev_5s,
                BOOL_OR(c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index + {ca_prox}) AS near_ca_5s_posthoc,
                BOOL_OR(c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index + {ca_fwd}) AS ca_fwd_20s_posthoc
            FROM persisted p
            INNER JOIN ca_events c
              ON p.stock_code = c.stock_code
             AND c.ca_sidx BETWEEN p.session_index - {ca_prox} AND p.session_index + {max(ca_prox, ca_fwd)}
            GROUP BY p.stock_code, p.trade_date
        )
        SELECT
            p.stock_code,
            p.trade_date,
            CAST(p.session_index AS INTEGER) AS session_index,
            p.board{final_it_sel}{final_prov_sel},
            CAST(p.board_lot AS DOUBLE) AS board_lot,
            p.raw_open,
            p.raw_high,
            p.raw_low,
            p.raw_close,
            p.raw_close * CAST(p.board_lot AS DOUBLE) AS board_lot_notional,
            p.volume,
            p.adj_vol,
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
            CASE WHEN p.cnt_v5 = 5 THEN p.adj_vol / NULLIF(p.adj_vol_mean_5, 0) ELSE NULL END AS adj_vr5_mean,
            CASE WHEN p.cnt_v10 = 10 THEN p.volume / NULLIF(p.vol_mean_10, 0) ELSE NULL END AS vr10_mean,
            CASE WHEN p.cnt_v10 = 10 THEN p.volume / NULLIF(p.vol_med_10, 0) ELSE NULL END AS vr10_med,
            CASE WHEN p.cnt_v20 = 20 THEN p.volume / NULLIF(p.vol_mean_20, 0) ELSE NULL END AS vr20_mean,
            CASE WHEN p.cnt_v20 = 20 THEN p.volume / NULLIF(p.vol_med_20, 0) ELSE NULL END AS vr20_med,
            CASE WHEN p.cnt_v20 = 20 THEN p.adj_vol / NULLIF(p.adj_vol_mean_20, 0) ELSE NULL END AS adj_vr20_mean,
            CASE WHEN p.cnt_v40 = 40 THEN p.volume / NULLIF(p.vol_mean_40, 0) ELSE NULL END AS vr40_mean,
            CASE WHEN p.cnt_v40 = 40 THEN p.volume / NULLIF(p.vol_med_40, 0) ELSE NULL END AS vr40_med,
            CASE WHEN p.cnt_a5 = 5 THEN p.amount / NULLIF(p.amt_med_5, 0) ELSE NULL END AS ar5_med,
            CASE WHEN p.cnt_a10 = 10 THEN p.amount / NULLIF(p.amt_med_10, 0) ELSE NULL END AS ar10_med,
            CASE WHEN p.cnt_a20 = 20 THEN p.amount / NULLIF(p.amt_med_20, 0) ELSE NULL END AS ar20_med,
            CASE WHEN p.cnt_a40 = 40 THEN p.amount / NULLIF(p.amt_med_40, 0) ELSE NULL END AS ar40_med,
            CASE WHEN p.cnt_a10_cur = 10 AND p.tot_amt_10d > 0 THEN p.up_amt_10d / p.tot_amt_10d ELSE NULL END AS up_amt_ratio_10d,
            CASE WHEN p.cnt_a10_cur = 10 AND p.tot_amt_10d > 0 THEN p.sum_clv_amt_10d / p.tot_amt_10d ELSE NULL END AS cmf_10,
            p.ret_1d,
            CASE WHEN p.tr_close_l1 > 0 THEN p.tr_open / p.tr_close_l1 - 1.0 ELSE NULL END AS open_gap_1d,
            CASE WHEN p.tr_close_l5 > 0 THEN p.tr_close / p.tr_close_l5 - 1.0 ELSE NULL END AS ret_5d,
            CASE WHEN p.tr_close_l10 > 0 THEN p.tr_close / p.tr_close_l10 - 1.0 ELSE NULL END AS ret_10d,
            CASE WHEN p.tr_close_l20 > 0 THEN p.tr_close / p.tr_close_l20 - 1.0 ELSE NULL END AS ret_20d,
            CASE WHEN p.cnt_ret5 = 5 THEN p.rv_5_raw ELSE NULL END AS rv_5_prev,
            CASE WHEN p.cnt_ret20 = 20 THEN p.rv_20_raw ELSE NULL END AS rv_20_prev,
            CASE WHEN p.cnt_ret5 = 5 AND p.cnt_ret20 = 20 AND p.rv_20_raw > 0 THEN p.rv_5_raw / p.rv_20_raw ELSE NULL END AS rv_5_to_20,
            CASE WHEN p.tr_high > p.tr_low THEN (p.tr_close - p.tr_low) / (p.tr_high - p.tr_low) ELSE NULL END AS close_pos,
            CASE WHEN p.tr_high > p.tr_low THEN (p.tr_close - p.tr_open) / (p.tr_high - p.tr_low) ELSE NULL END AS body_to_range,
            CASE WHEN p.tr_high > p.tr_low THEN (p.tr_high - GREATEST(p.tr_open, p.tr_close)) / (p.tr_high - p.tr_low) ELSE NULL END AS upper_shadow_ratio,
            CASE WHEN p.cnt_h10 = 10 THEN p.high_max_10_prev ELSE NULL END AS high_max_10_prev,
            CASE WHEN p.cnt_h20 = 20 THEN p.high_max_20_prev ELSE NULL END AS high_max_20_prev,
            CASE WHEN p.cnt_h40 = 40 THEN p.high_max_40_prev ELSE NULL END AS high_max_40_prev,
            CASE WHEN p.cnt_h120 = 120 THEN p.high_max_120_prev ELSE NULL END AS high_max_120_prev,
            CASE WHEN p.cnt_h10 = 10 AND p.high_max_10_prev > 0 THEN p.tr_close > p.high_max_10_prev ELSE FALSE END AS breakout_10,
            CASE WHEN p.cnt_h20 = 20 AND p.high_max_20_prev > 0 THEN p.tr_close > p.high_max_20_prev ELSE FALSE END AS breakout_20,
            CASE WHEN p.cnt_h40 = 40 AND p.high_max_40_prev > 0 THEN p.tr_close > p.high_max_40_prev ELSE FALSE END AS breakout_40,
            CASE WHEN p.cnt_h120 = 120 AND p.high_max_120_prev > 0 THEN p.tr_close > p.high_max_120_prev ELSE FALSE END AS breakout_120,
            CASE WHEN p.cnt_h20 = 20 AND p.high_max_20_prev > 0 THEN p.tr_close / p.high_max_20_prev - 1.0 ELSE NULL END AS brk_20_margin,
            CASE WHEN p.cnt_h40 = 40 AND p.high_max_40_prev > 0 THEN p.tr_close / p.high_max_40_prev - 1.0 ELSE NULL END AS brk_40_margin,
            CASE WHEN p.cnt_h120 = 120 AND p.high_max_120_prev > 0 THEN p.tr_close / p.high_max_120_prev - 1.0 ELSE NULL END AS dist_to_120d_high,
            CASE
                WHEN p.cnt_h5 = 5 AND p.close_med_5_prev > 0
                THEN (p.high_max_5_prev - p.low_min_5_prev) / p.close_med_5_prev
                ELSE NULL
            END AS range_5_prev,
            CASE
                WHEN p.cnt_h20 = 20 AND p.close_med_20_prev > 0
                THEN (p.high_max_20_prev - p.low_min_20_prev) / p.close_med_20_prev
                ELSE NULL
            END AS range_20_prev,
            CASE
                WHEN p.cnt_h5 = 5 AND p.close_med_5_prev > 0 AND p.cnt_h20 = 20 AND p.close_med_20_prev > 0
                 AND (p.high_max_20_prev - p.low_min_20_prev) > 0
                THEN ((p.high_max_5_prev - p.low_min_5_prev) / p.close_med_5_prev)
                   / ((p.high_max_20_prev - p.low_min_20_prev) / p.close_med_20_prev)
                ELSE NULL
            END AS range_5_to_20,
            CAST(p.cnt_c20 AS INTEGER) AS cnt_c20,
            CASE WHEN p.cnt_c20 = 20 THEN p.tr_close_ma20_cur ELSE NULL END AS tr_close_ma20_cur,
            CASE WHEN p.cnt_c20 = 20 AND p.tr_close_ma20_cur > 0 THEN p.tr_close > p.tr_close_ma20_cur ELSE NULL END AS above_ma20,
            CASE WHEN p.cnt_c60 = 60 THEN p.ma60_cur ELSE NULL END AS ma60_cur,
            CASE WHEN p.cnt_c60 = 60 AND p.ma60_cur > 0 THEN p.tr_close / p.ma60_cur - 1.0 ELSE NULL END AS close_vs_ma60,
            CAST(p.persist_amt_5d AS INTEGER) AS persist_amt_5d,
            CAST(p.persist_up_amt_5d AS INTEGER) AS persist_up_amt_5d
        FROM persisted p
        LEFT JOIN ca_flagged cf ON p.stock_code = cf.stock_code AND p.trade_date = cf.trade_date
        ORDER BY p.stock_code, p.session_index
        """
        if save_features_path is not None:
            import os
            import tempfile

            save_features_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{save_features_path.name}.", suffix=".parquet.tmp", dir=save_features_path.parent)
            os.close(fd)
            try:
                con.execute(f"COPY ({query}) TO {_sql_quote(tmp_name)} (FORMAT PARQUET, COMPRESSION ZSTD)")
                os.replace(tmp_name, save_features_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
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
    profit_take_arr: np.ndarray | None = None,
    stop_loss_arr: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
    max_entry_session_gap: int = 5,
    price_prefix: str = "tr_",
    complete_status: str = STATUS_COMPLETE,
) -> dict[int, dict[str, np.ndarray]]:
    """Vectorized gross (pre-cost) Triple-Barrier & speed labels matching ``triple_barrier.py``.

    Requires ``panel`` sorted by ``(stock_code, session_index)`` with strictly increasing
    XHKG ``session_index`` per security and ``min_window_coverage == 1.0`` (full session
    coverage). Models opening gap-through chronologically before ``ambiguous_same_day``.
    Optional ``profit_take_arr`` / ``stop_loss_arr`` enable per-row volatility-adaptive
    barriers; rows with invalid adaptive barriers receive ``STATUS_INVALID_BARRIER``.
    Optional ``eval_mask`` restricts evaluation to triggered rows for fast sensitivity runs.
    """
    pt = float(profit_take)
    sl = float(stop_loss)
    if profit_take_arr is None and pt <= 0.0:
        raise ValueError("profit_take must be > 0")
    if stop_loss_arr is None and not (-1.0 < sl < 0.0):
        raise ValueError("stop_loss must be in (-1.0, 0.0)")

    n = len(panel)
    if n == 0:
        return {}

    pt_vec: np.ndarray | None = None
    sl_vec: np.ndarray | None = None
    barrier_ok = np.ones(n, dtype=bool)
    if profit_take_arr is not None:
        pt_vec = np.asarray(profit_take_arr, dtype="float64")
        if len(pt_vec) != n:
            raise ValueError("profit_take_arr length must match panel")
        barrier_ok &= np.isfinite(pt_vec) & (pt_vec > 0.0)
    if stop_loss_arr is not None:
        sl_vec = np.asarray(stop_loss_arr, dtype="float64")
        if len(sl_vec) != n:
            raise ValueError("stop_loss_arr length must match panel")
        barrier_ok &= np.isfinite(sl_vec) & (sl_vec > -1.0) & (sl_vec < 0.0)
    mask_vec: np.ndarray | None = None
    if eval_mask is not None:
        mask_vec = np.asarray(eval_mask, dtype=bool)
        if len(mask_vec) != n:
            raise ValueError("eval_mask length must match panel")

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
        np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes) & np.isfinite(vols)
        & (opens > 0) & (highs > 0) & (lows > 0) & (closes > 0) & (vols > 0)
        & (highs >= lows)
        & (highs >= np.maximum(opens, closes))
        & (lows <= np.minimum(opens, closes))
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

        invalid_barrier = (~immature) & (~gap_entry_fail) & (~bad_entry) & (~barrier_ok)
        statuses[invalid_barrier] = STATUS_INVALID_BARRIER

        full_cov = np.zeros(n, dtype=bool)
        if n > horizon:
            full_cov[:-horizon] = (
                (code_id[horizon:] == code_id[:-horizon])
                & (sidx[horizon:] == target_end[:-horizon])
            )
        gap_win = (~immature) & (~gap_entry_fail) & (~bad_entry) & (~invalid_barrier) & (~full_cov)
        if mask_vec is not None:
            gap_win &= mask_vec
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

        cand_mask = (~immature) & (~gap_entry_fail) & (~bad_entry) & (~invalid_barrier) & full_cov
        if mask_vec is not None:
            cand_mask &= mask_vec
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
                pt_v = pt_vec[v_idx] if pt_vec is not None else pt
                sl_v = sl_vec[v_idx] if sl_vec is not None else sl
                upper = e_px * (1.0 + pt_v)
                lower = e_px * (1.0 + sl_v)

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
                        gret[both] = sl_v[both] if sl_vec is not None else sl
                        hs[both] = float(k)
                        resolved[both] = True
                        active = ~resolved

                    up_only = active & hit_up
                    if up_only.any():
                        outc[up_only] = OUTCOME_UPPER_HIT
                        lbl[up_only] = 1.0
                        gret[up_only] = pt_v[up_only] if pt_vec is not None else pt
                        hs[up_only] = float(k)
                        resolved[up_only] = True
                        active = ~resolved

                    dn_only = active & hit_dn
                    if dn_only.any():
                        outc[dn_only] = OUTCOME_LOWER_HIT
                        lbl[dn_only] = 0.0
                        gret[dn_only] = sl_v[dn_only] if sl_vec is not None else sl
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
    raw_arr = np.asarray(raw_mask)
    if raw_arr.dtype != np.bool_:
        raise TypeError(
            f"deduplicate_causal_mask expected boolean raw_mask, got dtype={raw_arr.dtype} "
            "(check argument order: code_id, sidx, raw_mask, cooldown_sessions)"
        )
    cid_arr = np.asarray(code_id)
    sidx_arr = np.asarray(sidx)
    if raw_arr.ndim != 1 or cid_arr.ndim != 1 or sidx_arr.ndim != 1:
        raise ValueError("deduplicate_causal_mask requires 1D arrays for code_id, sidx, raw_mask")
    n = len(raw_arr)
    if len(cid_arr) != n or len(sidx_arr) != n:
        raise ValueError(
            f"deduplicate_causal_mask length mismatch: code_id={len(cid_arr)}, sidx={len(sidx_arr)}, raw_mask={n}"
        )
    if cooldown_sessions < 0:
        raise ValueError(f"cooldown_sessions must be >= 0, got {cooldown_sessions}")
    if not raw_arr.any():
        return raw_arr.copy()
    fire_idx = np.flatnonzero(raw_arr)
    kept = np.zeros(n, dtype=bool)
    first_fire = True
    first_kept = True
    prev_fire_code = 0
    prev_fire_sidx = 0
    last_code = 0
    last_sidx = 0
    for idx in fire_idx:
        c = int(cid_arr[idx])
        s = int(sidx_arr[idx])
        if not first_fire and (c < prev_fire_code or (c == prev_fire_code and s < prev_fire_sidx)):
            raise ValueError(
                "deduplicate_causal_mask requires rows sorted by (code_id, sidx); "
                f"saw ({c}, {s}) after ({prev_fire_code}, {prev_fire_sidx})"
            )
        prev_fire_code = c
        prev_fire_sidx = s
        first_fire = False
        if cooldown_sessions <= 1 or first_kept or c != last_code or (s - last_sidx) >= cooldown_sessions:
            kept[idx] = True
            last_code = c
            last_sidx = s
            first_kept = False
    if not np.all((~kept) | raw_arr):
        raise AssertionError("deduplicate_causal_mask violated subset invariant kept <= raw_mask")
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


def compute_ignition_ranker(
    panel: pd.DataFrame,
    pool_mask: np.ndarray,
    *,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Rank candidates strictly WITHIN a hard-triggered ignition pool (Phase 2A-5 P0-1).

    Uses symmetric midpoint percentile ranks ``(rank - 0.5) / count`` computed exclusively
    across eligible same-date rows inside ``pool_mask`` so sleepy low-volatility stocks or
    high-volatility blow-offs never distort the ranking. Missing components yield ``NaN``
    (never zero-filled) and are excluded from ranking.
    """
    w = weights if weights is not None else DEFAULT_IGNITION_RANK_WEIGHTS
    dates = panel["trade_date"]
    pool_s = pd.Series(np.asarray(pool_mask, dtype=bool), index=panel.index)
    r_rng = pd.to_numeric(panel["range_20_prev"], errors="coerce")
    r_per = pd.to_numeric(panel["persist_amt_5d"], errors="coerce")
    r_ret = pd.to_numeric(panel["ret_5d"], errors="coerce")
    r_vr40 = pd.to_numeric(panel["vr40_mean"], errors="coerce")
    valid_cnt = pd.DataFrame({
        "a": r_rng.notna(), "b": r_per.notna(), "c": r_ret.notna(), "d": r_vr40.notna(),
    }, index=panel.index).sum(axis=1).to_numpy(dtype="int8")
    is_complete = pool_s.to_numpy(dtype=bool) & (valid_cnt == 4)
    comp_s = pd.Series(is_complete, index=panel.index)

    def _pool_pct(num: pd.Series) -> pd.Series:
        s = num.where(comp_s, np.nan)
        r = s.groupby(dates).rank(ascending=True, method="average")
        c = s.groupby(dates).transform("count")
        return ((r - 0.5) / c).where(c > 0, np.nan)

    s_tight = 1.0 - _pool_pct(r_rng)
    s_persist = _pool_pct(r_per)
    s_fresh = 1.0 - _pool_pct(r_ret)
    s_vr40 = _pool_pct(r_vr40)

    comps = pd.DataFrame({
        "ig_s_tightness": s_tight.to_numpy(dtype="float64"),
        "ig_s_persistence": s_persist.to_numpy(dtype="float64"),
        "ig_s_freshness": s_fresh.to_numpy(dtype="float64"),
        "ig_s_volume_40": s_vr40.to_numpy(dtype="float64"),
    }, index=panel.index)
    score = (
        w["tightness"] * comps["ig_s_tightness"]
        + w["persistence"] * comps["ig_s_persistence"]
        + w["freshness"] * comps["ig_s_freshness"]
        + w["volume_40"] * comps["ig_s_volume_40"]
    ).where(is_complete, np.nan)

    out = comps.copy()
    out["ignition_valid_components"] = valid_cnt
    out["ignition_score_is_complete"] = is_complete
    out["ignition_rank_score"] = score.to_numpy(dtype="float64")
    # Tie-break deterministically by raw ret_5d ascending then vr40 descending (never by stock_code).
    tie_df = pd.DataFrame({
        "d": dates,
        "s": out["ignition_rank_score"].where(is_complete, np.nan),
        "r5": r_ret.where(is_complete, np.nan),
        "v40": r_vr40.where(is_complete, np.nan),
        "orig_idx": np.arange(len(panel)),
    })
    tie_sorted = tie_df[is_complete].sort_values(
        ["d", "s", "r5", "v40", "orig_idx"],
        ascending=[True, False, True, False, True],
        na_position="last",
    )
    rank_vals = np.full(len(panel), np.nan, dtype="float64")
    if not tie_sorted.empty:
        ranks_seq = tie_sorted.groupby("d").cumcount().to_numpy(dtype="float64") + 1.0
        rank_vals[tie_sorted["orig_idx"].to_numpy()] = ranks_seq
    out["ignition_rank"] = rank_vals
    return out


def compute_causal_market_regime(
    panel: pd.DataFrame,
    *,
    min_active_days: int = 10,
    min_amt_med20: float = 500_000.0,
    min_raw_close: float = 0.10,
    clip_ret_1d: bool = True,
) -> pd.DataFrame:
    """Compute strictly causal daily HK market breadth & equal-weight trend regime flags.

    Every row at ``trade_date`` uses ONLY observations with ``<= trade_date`` from the
    liquid ordinary-stock cross-section (excludes zombie/penny stocks from distorting
    breadth; upstream ``export_data_product(ordinary_only=True)`` restricts the bundle
    to ordinary candidates, and if ``instrument_type`` is present it is also filtered
    explicitly here). ``mkt_ew_idx > mkt_ew_idx_ma60`` is scale-invariant, so a tail
    window (>= 60 XHKG sessions) matches the full-history regime flag identically.
    """
    cols = [
        "trade_date", "session_index", "mkt_eligible_count",
        "mkt_breadth_pos20", "mkt_breadth_above_ma20", "mkt_breadth_delta_5d",
        "mkt_ew_ret_1d", "mkt_xs_ret_1d_std", "mkt_ew_ret_5d", "mkt_ew_ret_20d",
        "mkt_ew_idx", "mkt_ew_idx_ma20", "mkt_ew_idx_ma60",
        "regime_breadth_40", "regime_breadth_50", "regime_ew_ma60", "regime_on_dual",
    ]
    if panel.empty:
        return pd.DataFrame(columns=cols)

    act20 = pd.to_numeric(panel["active_days_20"], errors="coerce")
    amt_med20 = pd.to_numeric(panel["amount_median_20"], errors="coerce")
    raw_c = pd.to_numeric(panel["raw_close"], errors="coerce")
    elig = (act20 >= min_active_days) & (amt_med20 >= min_amt_med20) & (raw_c >= min_raw_close)
    if "instrument_type" in panel.columns:
        elig = elig & panel["instrument_type"].astype(str).isin(("ordinary", "ordinary_candidate"))

    ret20 = pd.to_numeric(panel["ret_20d"], errors="coerce")
    ret1_raw = pd.to_numeric(panel["ret_1d"], errors="coerce")
    ret1 = ret1_raw.clip(-0.5, 0.5) if clip_ret_1d else ret1_raw
    above_raw = panel["above_ma20"] if "above_ma20" in panel.columns else pd.Series(np.nan, index=panel.index)
    above_num = pd.Series(
        np.where(pd.notna(above_raw), np.asarray(above_raw, dtype="float64"), np.nan),
        index=panel.index,
        dtype="float64",
    )

    work = pd.DataFrame({
        "trade_date": panel["trade_date"],
        "session_index": panel["session_index"].to_numpy(dtype="int64"),
        "elig": elig.to_numpy(dtype=bool),
        "pos20": np.where(elig & ret20.notna(), (ret20 > 0).astype("float64"), np.nan),
        "above_ma20": np.where(elig & above_num.notna(), above_num, np.nan),
        "ew_ret_1d": np.where(elig & ret1.notna(), ret1.to_numpy(dtype="float64"), np.nan),
    })

    daily = work.groupby(["trade_date", "session_index"], as_index=False).agg(
        mkt_eligible_count=("elig", "sum"),
        mkt_breadth_pos20=("pos20", "mean"),
        mkt_breadth_above_ma20=("above_ma20", "mean"),
        mkt_ew_ret_1d=("ew_ret_1d", "mean"),
        mkt_xs_ret_1d_std=("ew_ret_1d", "std"),
    ).sort_values("session_index").reset_index(drop=True)

    # Strictly causal cumulative index & session-gap-verified MAs.
    ret_filled = daily["mkt_ew_ret_1d"].fillna(0.0).to_numpy(dtype="float64")
    idx_vals = np.cumprod(1.0 + ret_filled)
    daily["mkt_ew_idx"] = np.where(daily["mkt_ew_ret_1d"].notna(), idx_vals, np.nan)
    s_idx = daily["session_index"]
    idx_l5 = daily["mkt_ew_idx"].shift(5).where((s_idx - s_idx.shift(5)) == 5, np.nan)
    idx_l20 = daily["mkt_ew_idx"].shift(20).where((s_idx - s_idx.shift(20)) == 20, np.nan)
    b20_l5 = daily["mkt_breadth_above_ma20"].shift(5).where((s_idx - s_idx.shift(5)) == 5, np.nan)
    daily["mkt_ew_ret_5d"] = (daily["mkt_ew_idx"] / idx_l5 - 1.0).where(idx_l5 > 0, np.nan)
    daily["mkt_ew_ret_20d"] = (daily["mkt_ew_idx"] / idx_l20 - 1.0).where(idx_l20 > 0, np.nan)
    daily["mkt_breadth_delta_5d"] = daily["mkt_breadth_above_ma20"] - b20_l5

    ma20 = daily["mkt_ew_idx"].rolling(20, min_periods=20).mean()
    ma60 = daily["mkt_ew_idx"].rolling(60, min_periods=60).mean()
    daily["mkt_ew_idx_ma20"] = ma20.where((s_idx - s_idx.shift(19)) == 19, np.nan)
    daily["mkt_ew_idx_ma60"] = ma60.where((s_idx - s_idx.shift(59)) == 59, np.nan)

    b20 = daily["mkt_breadth_above_ma20"]
    daily["regime_breadth_40"] = (b20 >= 0.40).fillna(False).to_numpy(dtype=bool)
    daily["regime_breadth_50"] = (b20 >= 0.50).fillna(False).to_numpy(dtype=bool)
    daily["regime_ew_ma60"] = (
        daily["mkt_ew_idx"].notna()
        & daily["mkt_ew_idx_ma60"].notna()
        & (daily["mkt_ew_idx"] > daily["mkt_ew_idx_ma60"])
    ).to_numpy(dtype=bool)
    daily["regime_on_dual"] = (
        (b20 >= 0.45).fillna(False).to_numpy(dtype=bool)
        & daily["regime_ew_ma60"].to_numpy(dtype=bool)
    )
    return daily[cols]


def evaluate_nested_walk_forward_g(
    panel: pd.DataFrame,
    code_id: np.ndarray,
    sidx: np.ndarray,
    p_ld: dict[str, np.ndarray],
    folds: list,
    anchor_g_mask: np.ndarray,
    *,
    cooldown_sessions: int = 10,
    profit_take: float = 0.30,
    stop_loss: float = -0.15,
    min_train_signals: int | None = None,
) -> pd.DataFrame:
    """True nested Purged Walk-Forward parameter selection around G (Phase 2A-5 P1-2).

    Parameters are selected **strictly inside each fold's purged training indices** and
    evaluated untouched on ``fold.test_indices``. Compares two pre-specified selection
    objectives (``best_u_over_ul`` and ``best_gross_ret``) against fixed anchor G.
    """
    if not folds:
        return pd.DataFrame()

    amt = panel["amount"].to_numpy(dtype="float64")
    act20 = pd.to_numeric(panel["active_days_20"], errors="coerce").to_numpy(dtype="float64")
    raw_c = panel["raw_close"].to_numpy(dtype="float64")
    vr20_m = panel["vr20_mean"].to_numpy(dtype="float64")
    cpos = panel["close_pos"].to_numpy(dtype="float64")
    rng20 = panel["range_20_prev"].to_numpy(dtype="float64")
    pers5 = pd.to_numeric(panel["persist_amt_5d"], errors="coerce").to_numpy(dtype="float64")
    ret5 = panel["ret_5d"].to_numpy(dtype="float64")
    brk_map = {
        20: panel["breakout_20"].to_numpy(dtype=bool),
        40: panel["breakout_40"].to_numpy(dtype=bool),
    }
    base_clean = (
        np.isfinite(act20) & (act20 >= 10)
        & (amt >= 1_000_000.0)
        & np.isfinite(raw_c) & (raw_c >= 0.10)
        & (vr20_m >= 2.0)
        & (cpos >= 0.70)
    )

    is_complete = p_ld["label_status"] == STATUS_COMPLETE
    blbl = p_ld["barrier_label"]
    outc = p_ld["outcome_code"]
    gret = p_ld["gross_return"]

    # Precompute causal deduplicated masks across the 2*3*3*3=54 grid once (strictly backward cooldown).
    configs: list[tuple[dict, np.ndarray]] = []
    for brk_d in (20, 40):
        b_ok = base_clean & brk_map[brk_d]
        for rmax in (0.25, 0.40, 0.60):
            r_ok = b_ok & np.isfinite(rng20) & (rng20 <= rmax)
            for pmin in (1, 2, 3):
                p_ok = r_ok & np.isfinite(pers5) & (pers5 >= pmin)
                for ret_max in (0.20, 0.35, 0.60):
                    raw_m = p_ok & np.isfinite(ret5) & (ret5 <= ret_max)
                    dedup = deduplicate_causal_mask(code_id, sidx, raw_m, cooldown_sessions)
                    cfg = {
                        "breakout_days": brk_d,
                        "range_20_max": rmax,
                        "persist_5d_min": pmin,
                        "ret_5d_max": ret_max,
                    }
                    configs.append((cfg, dedup))

    anchor_dedup = deduplicate_causal_mask(code_id, sidx, anchor_g_mask, cooldown_sessions)

    def _slice_stats(idx: np.ndarray, dedup_arr: np.ndarray) -> dict:
        vm = dedup_arr[idx] & is_complete[idx]
        vn = int(vm.sum())
        if vn == 0:
            return {
                "valid_n": 0, "upper": np.nan, "lower": np.nan,
                "u_over_ul": np.nan, "ev": np.nan, "gross_mean": np.nan, "gross_med": np.nan,
            }
        u_r = float(np.mean(blbl[idx][vm]))
        l_r = float(np.mean(outc[idx][vm] == OUTCOME_LOWER_HIT))
        ul = u_r + l_r
        g_sl = gret[idx][vm]
        return {
            "valid_n": vn,
            "upper": u_r,
            "lower": l_r,
            "u_over_ul": (u_r / ul) if ul > 0 else np.nan,
            "ev": profit_take * u_r + stop_loss * l_r,
            "gross_mean": float(np.nanmean(g_sl)),
            "gross_med": float(np.nanmedian(g_sl)),
        }

    total_complete = int(is_complete.sum())
    eff_min_tr = min_train_signals if min_train_signals is not None else (200 if total_complete >= 200_000 else 15)

    rows: list[dict] = []
    for fold in folds:
        tr_idx = fold.train_indices
        te_idx = fold.test_indices
        tr_evals = []
        for cfg, dedup in configs:
            st = _slice_stats(tr_idx, dedup)
            if st["valid_n"] >= eff_min_tr and np.isfinite(st["u_over_ul"]) and np.isfinite(st["gross_mean"]):
                tr_evals.append((cfg, dedup, st))

        # Test baseline for this fold.
        tb_m = is_complete[te_idx]
        te_base_u = float(np.mean(blbl[te_idx][tb_m])) if tb_m.any() else np.nan
        te_base_l = float(np.mean(outc[te_idx][tb_m] == OUTCOME_LOWER_HIT)) if tb_m.any() else np.nan
        te_base_ul = (te_base_u / (te_base_u + te_base_l)) if (np.isfinite(te_base_u) and (te_base_u + te_base_l) > 0) else np.nan

        for objective, sort_key in (
            ("nested_best_u_over_ul", lambda x: (x[2]["u_over_ul"], x[2]["gross_mean"])),
            ("nested_best_gross_ret", lambda x: (x[2]["gross_mean"], x[2]["u_over_ul"])),
        ):
            if tr_evals:
                best_cfg, best_dedup, tr_st = max(tr_evals, key=sort_key)
                te_st = _slice_stats(te_idx, best_dedup)
            else:
                best_cfg = {"breakout_days": None, "range_20_max": None, "persist_5d_min": None, "ret_5d_max": None}
                tr_st = _slice_stats(np.array([], dtype="int64"), anchor_dedup)
                te_st = _slice_stats(np.array([], dtype="int64"), anchor_dedup)
            rows.append({
                "fold_id": fold.fold_id,
                "selector": objective,
                "evaluation_scope": "nested_purged_walk_forward_oos",
                "train_start_date": fold.train_start_date,
                "train_end_date": fold.train_end_date,
                "test_start_date": fold.test_start_date,
                "test_end_date": fold.test_end_date,
                "min_train_signals": eff_min_tr,
                "eligible_train_configs": len(tr_evals),
                "total_grid_configs": len(configs),
                "selected_breakout_days": best_cfg["breakout_days"],
                "selected_range_20_max": best_cfg["range_20_max"],
                "selected_persist_5d_min": best_cfg["persist_5d_min"],
                "selected_ret_5d_max": best_cfg["ret_5d_max"],
                "train_valid_signals": tr_st["valid_n"],
                "train_upper_hit_rate": tr_st["upper"],
                "train_lower_hit_rate": tr_st["lower"],
                "train_u_over_ul": tr_st["u_over_ul"],
                "train_gross_return_mean": tr_st["gross_mean"],
                "test_valid_signals": te_st["valid_n"],
                "test_upper_hit_rate": te_st["upper"],
                "test_lower_hit_rate": te_st["lower"],
                "test_u_over_ul": te_st["u_over_ul"],
                "test_barrier_ev_proxy": te_st["ev"],
                "test_gross_return_mean": te_st["gross_mean"],
                "test_gross_return_median": te_st["gross_med"],
                "test_baseline_upper_rate": te_base_u,
                "test_baseline_u_over_ul": te_base_ul,
                "train_to_test_u_over_ul_gap": (
                    te_st["u_over_ul"] - tr_st["u_over_ul"]
                    if np.isfinite(te_st["u_over_ul"]) and np.isfinite(tr_st["u_over_ul"])
                    else np.nan
                ),
                "train_to_test_gross_gap": (
                    te_st["gross_mean"] - tr_st["gross_mean"]
                    if np.isfinite(te_st["gross_mean"]) and np.isfinite(tr_st["gross_mean"])
                    else np.nan
                ),
            })

        # Also append fixed anchor G on the same fold for direct apples-to-apples comparison.
        tr_g = _slice_stats(tr_idx, anchor_dedup)
        te_g = _slice_stats(te_idx, anchor_dedup)
        rows.append({
            "fold_id": fold.fold_id,
            "selector": "fixed_anchor_G_HYBRID_FRESH_IGNITION",
            "evaluation_scope": "fixed_rule_walk_forward_oos",
            "train_start_date": fold.train_start_date,
            "train_end_date": fold.train_end_date,
            "test_start_date": fold.test_start_date,
            "test_end_date": fold.test_end_date,
            "min_train_signals": eff_min_tr,
            "eligible_train_configs": len(tr_evals),
            "total_grid_configs": len(configs),
            "selected_breakout_days": 40,
            "selected_range_20_max": 0.40,
            "selected_persist_5d_min": 3,
            "selected_ret_5d_max": 0.35,
            "train_valid_signals": tr_g["valid_n"],
            "train_upper_hit_rate": tr_g["upper"],
            "train_lower_hit_rate": tr_g["lower"],
            "train_u_over_ul": tr_g["u_over_ul"],
            "train_gross_return_mean": tr_g["gross_mean"],
            "test_valid_signals": te_g["valid_n"],
            "test_upper_hit_rate": te_g["upper"],
            "test_lower_hit_rate": te_g["lower"],
            "test_u_over_ul": te_g["u_over_ul"],
            "test_barrier_ev_proxy": te_g["ev"],
            "test_gross_return_mean": te_g["gross_mean"],
            "test_gross_return_median": te_g["gross_med"],
            "test_baseline_upper_rate": te_base_u,
            "test_baseline_u_over_ul": te_base_ul,
            "train_to_test_u_over_ul_gap": (
                te_g["u_over_ul"] - tr_g["u_over_ul"]
                if np.isfinite(te_g["u_over_ul"]) and np.isfinite(tr_g["u_over_ul"])
                else np.nan
            ),
            "train_to_test_gross_gap": (
                te_g["gross_mean"] - tr_g["gross_mean"]
                if np.isfinite(te_g["gross_mean"]) and np.isfinite(tr_g["gross_mean"])
                else np.nan
            ),
        })
    return pd.DataFrame(rows)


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
        amb_rate = float(np.mean(outc == OUTCOME_AMBIGUOUS))
        t_mask = outc == OUTCOME_TIMEOUT
        ul_sum = u_rate + l_rate
        row.update({
            "upper_hit_rate": u_rate,
            "upper_hit_any_rate": float(np.mean(lbl_dict["upper_hit_any"][valid_mask])),
            "lower_hit_rate": l_rate,
            "ambiguous_rate": amb_rate,
            "timeout_rate": float(np.mean(t_mask)),
            "u_over_ul": (u_rate / ul_sum) if ul_sum > 0 else np.nan,
            "barrier_ev_proxy": profit_take * u_rate + stop_loss * (l_rate + amb_rate),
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
    pbar_s = ProgressBar(5, "初始化 Phase 2A-5 全量研究套件")
    pbar_s.start()
    pbar_s.set(0, f"构建严格 XHKG 因果特征 ({bdir.name})...", force=True)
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
    pbar_s.advance(1, f"计算 raw vs tr_verified 归因 (h={primary_horizon})...", force=True)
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

    # Phase 2A-5 P0-1: Hard-triggered calm ignition pool + strictly in-pool ranker (never global rank).
    f_calm_pool_global = (
        liq_10 & (amt >= 1_000_000.0) & raw_ge_010
        & (vr20_m >= 2.0) & brk40 & (cpos >= 0.70)
        & np.isfinite(rv20) & (rv20 < 0.06)
    )
    ignition_df = compute_ignition_ranker(panel, f_calm_pool_global)
    ig_complete = ignition_df["ignition_score_is_complete"].to_numpy(dtype=bool)
    ig_rank = ignition_df["ignition_rank"].to_numpy(dtype="float64")

    # Phase 2A-5 P1-1: Strictly causal market breadth & trend regime flags.
    regime_daily = compute_causal_market_regime(panel)
    regime_map = regime_daily.set_index("trade_date") if not regime_daily.empty else pd.DataFrame()
    if not regime_map.empty:
        td_series = panel["trade_date"]
        reg_b40 = td_series.map(regime_map["regime_breadth_40"]).fillna(False).to_numpy(dtype=bool)
        reg_b50 = td_series.map(regime_map["regime_breadth_50"]).fillna(False).to_numpy(dtype=bool)
        reg_ma60 = td_series.map(regime_map["regime_ew_ma60"]).fillna(False).to_numpy(dtype=bool)
        reg_dual = td_series.map(regime_map["regime_on_dual"]).fillna(False).to_numpy(dtype=bool)
    else:
        reg_b40 = reg_b50 = reg_ma60 = reg_dual = np.zeros(len(panel), dtype=bool)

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

        # Phase 2A-5 P0-1: In-pool ignition ranker + unranked F_CALM_POOL ablation baseline.
        f_calm = f_pvb40 & np.isfinite(rv20) & (rv20 < 0.06)
        if z_hkd == 1_000_000.0:
            i_top5 = f_calm & ig_complete & (ig_rank <= 5)
            j_top10 = f_calm & ig_complete & (ig_rank <= 10)
        else:
            ig_sub = compute_ignition_ranker(panel, f_calm)
            i_top5 = ig_sub["ignition_score_is_complete"].to_numpy(dtype=bool) & (ig_sub["ignition_rank"].to_numpy(dtype="float64") <= 5)
            j_top10 = ig_sub["ignition_score_is_complete"].to_numpy(dtype=bool) & (ig_sub["ignition_rank"].to_numpy(dtype="float64") <= 10)

        return {
            "A_VAS_VR20_AMT": a,
            "B_VAS_VR20_AR20_AMT": b,
            "C_PVB_20D": c20,
            "D_A2I_RNG30_P2": d_a2i,
            "E_SURGE_SCORE_TOP20": e_top20,
            "F_PVB_40D_CLEAN": f_pvb40,
            "F_CALM_POOL": f_calm,
            "G_HYBRID_FRESH_IGNITION": g_hybrid,
            "H_SURGE_SCORE_V2_TOP20": h_s2_top20,
            "I_IGNITION_RANK_TOP5": i_top5,
            "J_IGNITION_RANK_TOP10": j_top10,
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
        if rb_m.any():
            rb_u = float(np.mean(p_ld["barrier_label"][rb_m]))
            rb_l = float(np.mean(p_ld["outcome_code"][rb_m] == OUTCOME_LOWER_HIT))
            rb_t = float(np.mean(p_ld["outcome_code"][rb_m] == OUTCOME_TIMEOUT))
            rb_ul = (rb_u / (rb_u + rb_l)) if (rb_u + rb_l) > 0 else np.nan
            rb_gm = float(np.nanmean(p_ld["gross_return"][rb_m]))
        else:
            rb_u = rb_l = rb_t = rb_ul = rb_gm = np.nan
        for rule_name in (
            "C_PVB_20D", "D_A2I_RNG30_P2", "E_SURGE_SCORE_TOP20",
            "F_PVB_40D_CLEAN", "F_CALM_POOL", "G_HYBRID_FRESH_IGNITION",
            "H_SURGE_SCORE_V2_TOP20", "I_IGNITION_RANK_TOP5", "J_IGNITION_RANK_TOP10",
        ):
            rv_rows.append(_summarize_mask(
                rule_name, core_masks[rule_name] & rmask,
                code_id, sidx, p_ld,
                cooldown_sessions=cooldown_sessions, base_upper_rate=rb_u,
                months_span=months_span, **common_extra,
                extra={
                    "rv20_tier": rv_tier,
                    "tier_baseline_upper_rate": rb_u,
                    "tier_baseline_lower_rate": rb_l,
                    "tier_baseline_timeout_rate": rb_t,
                    "tier_baseline_u_over_ul": rb_ul,
                    "tier_baseline_gross_return_mean": rb_gm,
                },
            ))
    pd.DataFrame(rv_rows).to_csv(out_dir / "rv_20_tier_diagnostics.csv", index=False)

    # 7. Strictly-Forward Purged Walk-Forward on FIXED core rules (separate from exploratory grids).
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
    folds: list = []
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
        # Precompute same-fold test baselines (P1-2).
        fold_test_base: list[tuple[float, float, float, float]] = []
        for fold in folds:
            te_idx = fold.test_indices
            tbm = p_ld["label_status"][te_idx] == STATUS_COMPLETE
            if tbm.any():
                bu = float(np.mean(p_ld["barrier_label"][te_idx][tbm]))
                bl = float(np.mean(p_ld["outcome_code"][te_idx][tbm] == OUTCOME_LOWER_HIT))
                bul = (bu / (bu + bl)) if (bu + bl) > 0 else np.nan
                bgm = float(np.nanmean(p_ld["gross_return"][te_idx][tbm]))
            else:
                bu = bl = bul = bgm = np.nan
            fold_test_base.append((bu, bl, bul, bgm))

        for rule_name, m in core_masks.items():
            dedup = deduplicate_causal_mask(code_id, sidx, m, cooldown_sessions)
            wf_base["signal_triggered"] = dedup
            fres = evaluate_surge_folds(wf_base, folds)
            # Attach exact realized gross_return, u_over_ul, barrier_ev_proxy, and same-fold test baseline.
            ul_vals, ev_vals, gm_vals, gmed_vals, tm_vals = [], [], [], [], []
            tb_u_vals, tb_l_vals, tb_ul_vals, tb_gm_vals, lift_te_vals = [], [], [], [], []
            for fold, (bu, bl, bul, bgm) in zip(folds, fold_test_base):
                te_idx = fold.test_indices
                vm = dedup[te_idx] & (p_ld["label_status"][te_idx] == STATUS_COMPLETE)
                tb_u_vals.append(bu)
                tb_l_vals.append(bl)
                tb_ul_vals.append(bul)
                tb_gm_vals.append(bgm)
                if vm.any():
                    g_sl = p_ld["gross_return"][te_idx][vm]
                    o_sl = p_ld["outcome_code"][te_idx][vm]
                    u_r = float(np.mean(p_ld["barrier_label"][te_idx][vm]))
                    l_r = float(np.mean(o_sl == OUTCOME_LOWER_HIT))
                    a_r = float(np.mean(o_sl == OUTCOME_AMBIGUOUS))
                    ul_vals.append(u_r / (u_r + l_r) if (u_r + l_r) > 0 else np.nan)
                    ev_vals.append(profit_take * u_r + stop_loss * (l_r + a_r))
                    gm_vals.append(float(np.nanmean(g_sl)))
                    gmed_vals.append(float(np.nanmedian(g_sl)))
                    t_sl = o_sl == OUTCOME_TIMEOUT
                    tm_vals.append(float(np.nanmean(g_sl[t_sl])) if t_sl.any() else np.nan)
                    lift_te_vals.append((u_r / bu) if (np.isfinite(bu) and bu > 0) else np.nan)
                else:
                    ul_vals.append(np.nan)
                    ev_vals.append(np.nan)
                    gm_vals.append(np.nan)
                    gmed_vals.append(np.nan)
                    tm_vals.append(np.nan)
                    lift_te_vals.append(np.nan)
            fres.insert(0, "rule", rule_name)
            fres["evaluation_scope"] = "fixed_rule_walk_forward_oos"
            fres["test_u_over_ul"] = ul_vals
            fres["test_barrier_ev_proxy"] = ev_vals
            fres["test_gross_return_mean"] = gm_vals
            fres["test_gross_return_median"] = gmed_vals
            fres["test_timeout_return_mean"] = tm_vals
            fres["test_baseline_upper_rate"] = tb_u_vals
            fres["test_baseline_lower_rate"] = tb_l_vals
            fres["test_baseline_u_over_ul"] = tb_ul_vals
            fres["test_baseline_gross_return_mean"] = tb_gm_vals
            fres["lift_vs_test_baseline"] = lift_te_vals
            wf_frames.append(fres)
    wf_df = pd.concat(wf_frames, ignore_index=True) if wf_frames else pd.DataFrame()
    wf_df.to_csv(out_dir / "walk_forward_comparison.csv", index=False)

    # 7b. P0-1 In-pool Ignition Ranker head-to-head comparison (full-period + WF summary).
    ig_rules = (
        "F_PVB_40D_CLEAN", "F_CALM_POOL", "G_HYBRID_FRESH_IGNITION",
        "H_SURGE_SCORE_V2_TOP20", "I_IGNITION_RANK_TOP5", "J_IGNITION_RANK_TOP10",
    )
    ig_rows = []
    for rn in ig_rules:
        row = _summarize_mask(
            rn, core_masks[rn], code_id, sidx, p_ld,
            cooldown_sessions=cooldown_sessions, base_upper_rate=p_base_rate,
            months_span=months_span, **common_extra,
            extra={"horizon": primary_horizon, "pool_scope": "in_pool_F_calm" if rn.startswith(("I_", "J_", "F_CALM")) else "comparison"},
        )
        if not wf_df.empty:
            wf_sub = wf_df[wf_df["rule"] == rn]
            if not wf_sub.empty:
                w_n = wf_sub["test_valid_label_count"].to_numpy(dtype="float64")
                w_ok = w_n > 0
                row["oos_folds"] = int(len(wf_sub))
                row["oos_valid_signals"] = int(w_n.sum())
                row["oos_u_over_ul_mean"] = float(wf_sub["test_u_over_ul"].mean())
                row["oos_gross_return_mean"] = float(wf_sub["test_gross_return_mean"].mean())
                row["oos_lift_vs_test_baseline_mean"] = float(wf_sub["lift_vs_test_baseline"].mean())
                if w_ok.any():
                    u_wt = float(np.sum(wf_sub["test_upper_hit_rate"].to_numpy()[w_ok] * w_n[w_ok]) / w_n[w_ok].sum())
                    l_wt = float(np.sum(wf_sub["test_lower_hit_rate"].to_numpy()[w_ok] * w_n[w_ok]) / w_n[w_ok].sum())
                    row["oos_u_over_ul_weighted"] = (u_wt / (u_wt + l_wt)) if (u_wt + l_wt) > 0 else np.nan
                    row["oos_gross_return_weighted"] = float(np.sum(wf_sub["test_gross_return_mean"].to_numpy()[w_ok] * w_n[w_ok]) / w_n[w_ok].sum())
        ig_rows.append(row)
    ig_cmp_df = pd.DataFrame(ig_rows)
    ig_cmp_df.to_csv(out_dir / "ignition_ranker_comparison.csv", index=False)

    # 7c. P1-1 Causal Market Regime diagnostics (ON vs OFF side-by-side).
    regime_daily.to_csv(out_dir / "market_regime_daily.csv", index=False)
    reg_rows: list[dict] = []
    regime_defs = (
        ("always_on", np.ones(len(panel), dtype=bool)),
        ("breadth_above_ma20_ge_40", reg_b40),
        ("breadth_above_ma20_ge_50", reg_b50),
        ("ew_idx_above_ma60", reg_ma60),
        ("dual_b45_and_ma60", reg_dual),
    )
    weak_yrs_mask = np.isin(years, [2022, 2023, 2026])
    for rn in ("F_PVB_40D_CLEAN", "G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5", "D_A2I_RNG30_P2"):
        base_dedup_n = int(deduplicate_causal_mask(code_id, sidx, core_masks[rn], cooldown_sessions).sum())
        for reg_name, reg_m in regime_defs:
            states = (("ON", reg_m),) if reg_name == "always_on" else (("ON", reg_m), ("OFF", ~reg_m))
            for state_lbl, sm in states:
                b_m = sm & p_base_valid
                b_r = float(np.mean(p_ld["barrier_label"][b_m])) if b_m.any() else np.nan
                r_all = _summarize_mask(
                    rn, core_masks[rn] & sm, code_id, sidx, p_ld,
                    cooldown_sessions=cooldown_sessions, base_upper_rate=b_r,
                    months_span=months_span, **common_extra,
                    extra={
                        "regime_filter": reg_name,
                        "regime_state": state_lbl,
                        "evaluation_scope": "causal_market_regime",
                    },
                )
                r_all["signal_retention_rate"] = (r_all["signal_count"] / base_dedup_n) if base_dedup_n > 0 else np.nan
                # Sub-slice on weak regime years (2022/2023/2026) when present.
                if weak_yrs_mask.any():
                    wm = core_masks[rn] & sm & weak_yrs_mask
                    w_dedup = deduplicate_causal_mask(code_id, sidx, wm, cooldown_sessions) & p_base_valid
                    if w_dedup.any():
                        wu = float(np.mean(p_ld["barrier_label"][w_dedup]))
                        wl = float(np.mean(p_ld["outcome_code"][w_dedup] == OUTCOME_LOWER_HIT))
                        r_all["weak_yrs_valid_n"] = int(w_dedup.sum())
                        r_all["weak_yrs_u_over_ul"] = (wu / (wu + wl)) if (wu + wl) > 0 else np.nan
                        r_all["weak_yrs_gross_return_mean"] = float(np.nanmean(p_ld["gross_return"][w_dedup]))
                    else:
                        r_all["weak_yrs_valid_n"] = 0
                        r_all["weak_yrs_u_over_ul"] = np.nan
                        r_all["weak_yrs_gross_return_mean"] = np.nan
                reg_rows.append(r_all)
    regime_diag_df = pd.DataFrame(reg_rows)
    regime_diag_df.to_csv(out_dir / "regime_diagnostics.csv", index=False)

    # 7d. P1-1 Fast-Surge targets (5d+15%, 10d+20%) & Volatility-Adaptive Stop-Loss sensitivity.
    pbar_s.advance(1, "计算爆发速度与波动率自适应止损敏感性...", force=True)
    LOG.info("Computing fast-surge & volatility-adaptive stop-loss barrier sensitivity ...")
    sens_rules = ("C_PVB_20D", "F_PVB_40D_CLEAN", "G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5")
    sens_union = np.zeros(len(panel), dtype=bool)
    for rn in sens_rules:
        sens_union |= core_masks[rn]

    rv_ok = np.isfinite(rv20) & (rv20 > 0)
    sl_4x = np.where(rv_ok, -np.clip(4.0 * rv20, 0.08, 0.20), np.nan)
    sl_5x = np.where(rv_ok, -np.clip(5.0 * rv20, 0.10, 0.25), np.nan)
    pt_8x = np.where(rv_ok, np.clip(8.0 * rv20, 0.16, 0.40), np.nan)

    sens_configs: list[tuple[str, int, float, float, np.ndarray | None, np.ndarray | None]] = [
        ("h5_pt15_sl08", 5, 0.15, -0.08, None, None),
        ("h5_pt15_sl10", 5, 0.15, -0.10, None, None),
        ("h10_pt20_sl10", 10, 0.20, -0.10, None, None),
        ("h10_pt20_sl12", 10, 0.20, -0.12, None, None),
        (f"h{primary_horizon}_pt{round(profit_take*100)}_sl{round(abs(stop_loss)*100)}_fixed", primary_horizon, profit_take, stop_loss, None, None),
        ("h20_pt30_sl_vol4x_08_20", 20, 0.30, -0.15, None, sl_4x),
        ("h20_pt30_sl_vol5x_10_25", 20, 0.30, -0.15, None, sl_5x),
        ("h20_vol_sym_pt8x_sl4x", 20, 0.30, -0.15, pt_8x, sl_4x),
    ]
    sens_rows: list[dict] = []
    for cfg_name, h_s, pt_s, sl_s, pt_a, sl_a in sens_configs:
        if pt_a is None and sl_a is None and h_s == primary_horizon and pt_s == profit_take and sl_s == stop_loss:
            sld = p_ld
        else:
            sld = compute_vectorized_triple_barrier_and_speed(
                panel, sidx_to_date, horizons=(h_s,),
                profit_take=pt_s, stop_loss=sl_s,
                profit_take_arr=pt_a, stop_loss_arr=sl_a,
                eval_mask=sens_union,
            )[h_s]
        for rn in sens_rules:
            dedup = deduplicate_causal_mask(code_id, sidx, core_masks[rn], cooldown_sessions)
            vm = dedup & (sld["label_status"] == STATUS_COMPLETE)
            vn = int(vm.sum())
            if vn > 0:
                pt_eff = pt_a[vm] if pt_a is not None else np.full(vn, pt_s)
                sl_eff = sl_a[vm] if sl_a is not None else np.full(vn, sl_s)
                avg_pt = float(np.mean(pt_eff))
                avg_sl = float(np.mean(sl_eff))
                be_ul = float(np.mean(np.abs(sl_eff) / (pt_eff + np.abs(sl_eff))))
                u_r = float(np.mean(sld["barrier_label"][vm]))
                o_sl = sld["outcome_code"][vm]
                l_r = float(np.mean(o_sl == OUTCOME_LOWER_HIT))
                t_m = o_sl == OUTCOME_TIMEOUT
                g_sl = sld["gross_return"][vm]
                ev_p = float(np.mean(np.where(o_sl == OUTCOME_UPPER_HIT, pt_eff, np.where((o_sl == OUTCOME_LOWER_HIT) | (o_sl == OUTCOME_AMBIGUOUS), sl_eff, 0.0))))
                sens_rows.append({
                    "config": cfg_name,
                    "rule": rn,
                    "horizon": h_s,
                    "is_adaptive": bool(pt_a is not None or sl_a is not None),
                    "signal_count": int(dedup.sum()),
                    "valid_label_count": vn,
                    "avg_pt_pct": avg_pt,
                    "avg_sl_pct": avg_sl,
                    "breakeven_u_over_ul": be_ul,
                    "upper_hit_rate": u_r,
                    "upper_hit_any_rate": float(np.mean(sld["upper_hit_any"][vm])),
                    "lower_hit_rate": l_r,
                    "ambiguous_rate": float(np.mean(o_sl == OUTCOME_AMBIGUOUS)),
                    "timeout_rate": float(np.mean(t_m)),
                    "u_over_ul": (u_r / (u_r + l_r)) if (u_r + l_r) > 0 else np.nan,
                    "edge_vs_breakeven_pp": ((u_r / (u_r + l_r)) - be_ul) if (u_r + l_r) > 0 else np.nan,
                    "barrier_ev_proxy": ev_p,
                    "gross_return_mean": float(np.nanmean(g_sl)),
                    "gross_return_median": float(np.nanmedian(g_sl)),
                    "timeout_return_mean": float(np.nanmean(g_sl[t_m])) if t_m.any() else np.nan,
                    "holding_sessions_median": float(np.nanmedian(sld["holding_sessions"][vm])),
                })
            else:
                sens_rows.append({
                    "config": cfg_name, "rule": rn, "horizon": h_s,
                    "is_adaptive": bool(pt_a is not None or sl_a is not None),
                    "signal_count": int(dedup.sum()), "valid_label_count": 0,
                    "avg_pt_pct": np.nan, "avg_sl_pct": np.nan, "breakeven_u_over_ul": np.nan,
                    "upper_hit_rate": np.nan, "upper_hit_any_rate": np.nan, "lower_hit_rate": np.nan,
                    "ambiguous_rate": np.nan, "timeout_rate": np.nan, "u_over_ul": np.nan,
                    "edge_vs_breakeven_pp": np.nan, "barrier_ev_proxy": np.nan,
                    "gross_return_mean": np.nan, "gross_return_median": np.nan,
                    "timeout_return_mean": np.nan, "holding_sessions_median": np.nan,
                })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "barrier_sensitivity.csv", index=False)

    # 7e. P1-2 True Nested Purged Walk-Forward parameter selection around G.
    pbar_s.advance(1, f"运行真嵌套 Purged Walk-Forward ({len(folds)} 折)...", force=True)
    LOG.info("Running nested purged walk-forward parameter selection around G (%d folds) ...", len(folds))
    nested_df = evaluate_nested_walk_forward_g(
        panel, code_id, sidx, p_ld, folds, core_masks["G_HYBRID_FRESH_IGNITION"],
        cooldown_sessions=cooldown_sessions, profit_take=profit_take, stop_loss=stop_loss,
    )
    nested_df.to_csv(out_dir / "nested_walk_forward_g.csv", index=False)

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
    base_latest["ignition_rank_score"] = ignition_df.loc[latest_mask, "ignition_rank_score"].to_numpy()
    base_latest["ignition_rank"] = ignition_df.loc[latest_mask, "ignition_rank"].to_numpy()
    base_latest["ignition_score_is_complete"] = ignition_df.loc[latest_mask, "ignition_score_is_complete"].to_numpy()
    for rule_name, m in core_masks.items():
        base_latest[rule_name] = m[latest_mask]
    base_latest.sort_values("surge_rank", na_position="last").head(50).to_csv(
        out_dir / "latest_signals_preview.csv", index=False
    )
    cand_any = (
        base_latest["C_PVB_20D"] | base_latest["D_A2I_RNG30_P2"]
        | base_latest["F_PVB_40D_CLEAN"] | base_latest["G_HYBRID_FRESH_IGNITION"]
        | base_latest["H_SURGE_SCORE_V2_TOP20"] | base_latest["I_IGNITION_RANK_TOP5"]
        | base_latest["J_IGNITION_RANK_TOP10"]
    )
    full_cands = base_latest.loc[cand_any].sort_values(
        ["G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5", "F_PVB_40D_CLEAN", "ignition_rank_score", "surge_score"],
        ascending=[False, False, False, False, False],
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
            elif (
                c.endswith("_rate") or c.endswith("_coverage") or c.endswith("_mean")
                or c.endswith("_pct") or c.endswith("_pp") or c.endswith("_gap")
                or c in ("u_over_ul", "test_u_over_ul", "train_u_over_ul", "breakeven_u_over_ul", "oos_u_over_ul_mean", "oos_u_over_ul_weighted", "weak_yrs_u_over_ul")
            ):
                if "return_mean" in c or "ret_mean" in c or "ev_proxy" in c or c.endswith("_gap") or c.endswith("_pp") or c.endswith("_pct"):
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
            lift_train_mean=("lift_vs_train_baseline", "mean"),
            lift_test_mean=("lift_vs_test_baseline", "mean"),
            immature_excluded=("excluded_immature_count", "max"),
        )
        if not wf_df.empty
        else pd.DataFrame()
    )
    win20_full_pct = float((panel["cnt_v20"] == 20).mean() * 100.0)
    win40_full_pct = float((panel["cnt_v40"] == 40).mean() * 100.0)
    latest_reg_note = ""
    if not regime_daily.empty:
        lr = regime_daily.iloc[-1]
        b20_val = f"{lr['mkt_breadth_above_ma20']*100:.1f}%" if pd.notna(lr["mkt_breadth_above_ma20"]) else "n/a"
        latest_reg_note = (
            f"- Latest causal market regime (`{lr['trade_date']}`): "
            f"`breadth_above_ma20={b20_val}`, `ew_idx_above_ma60={bool(lr['regime_ew_ma60'])}`, "
            f"`regime_on_dual={bool(lr['regime_on_dual'])}`"
        )
    report_lines = [
        "# Phase 2A-5 Gross Upside-Surge Research Report (In-Pool Ranker, Regime & Nested WF)",
        "",
        f"- Study schema: `{STUDY_SCHEMA_VERSION}` | Data bundle: `{bdir.name}` (schema `{manifest.get('schema_version')}`, policy `{manifest.get('policy_version')}`)",
        f"- Joined HKD `raw` + `tr_verified` rows: **{len(panel):,}** across **{panel['stock_code'].nunique():,}** securities (`{panel['trade_date'].min()}` ~ `{panel['trade_date'].max()}`)",
        f"- Strict XHKG `RANGE BETWEEN` lookback full-coverage rate: 20-session = **{win20_full_pct:.2f}%**, 40-session = **{win40_full_pct:.2f}%**",
        f"- Missingness guard: SurgeScore v1 incomplete rows = **{int((~s1_complete).sum()):,}**; SurgeScore v2 = **{int((~s2_complete).sum()):,}**; Ignition pool incomplete = **{int((f_calm_pool_global & (~ig_complete)).sum()):,}** (never zero-filled)",
        f"- Corporate-action flags: causal `ca_prev_5s` = **{(ca_prev.mean()*100):.2f}%** | **post-hoc diagnostic** `near_ca_5s_posthoc` = **{(near_ca_posthoc.mean()*100):.2f}%** | `is_post_resume` = **{(post_res.mean()*100):.2f}%**",
        f"- Primary Triple-Barrier: `horizon={primary_horizon}`, `profit_take=+{profit_take*100:.0f}%`, `stop_loss={stop_loss*100:.0f}%`, `cooldown={cooldown_sessions}` XHKG sessions, **gross / no trading costs**",
        f"- Primary baseline (`h={primary_horizon}`, valid complete labels): **{int(p_base_valid.sum()):,}** rows, `upper_hit_rate = {p_base_rate*100:.2f}%`",
        latest_reg_note,
        "",
        "## 1. Core Rules A–J & `F_CALM_POOL` (`scope=all`, Primary Horizon)",
        "",
        _md_table(primary_abl, abl_cols),
        "",
        "## 2. P0-1 In-Pool Ignition Ranker Comparison (`ignition_ranker_comparison.csv`)",
        "",
        _md_table(ig_cmp_df, [c for c in ["rule", "signal_count", "upper_hit_rate", "lower_hit_rate", "u_over_ul", "gross_return_mean", "oos_u_over_ul_mean", "oos_gross_return_mean", "oos_u_over_ul_weighted", "oos_lift_vs_test_baseline_mean"] if c in ig_cmp_df.columns]),
        "",
        "## 3. Fixed-Rule Purged Walk-Forward OOS Summary (`embargo_applied=False`)",
        "",
        _md_table(wf_summary, list(wf_summary.columns)) if not wf_summary.empty else "_Session span too short for walk-forward folds._",
        "",
        "## 4. P1-2 True Nested Purged Walk-Forward Around G (`nested_walk_forward_g.csv`)",
        "",
        _md_table(nested_df, ["fold_id", "selector", "selected_breakout_days", "selected_range_20_max", "selected_persist_5d_min", "selected_ret_5d_max", "train_u_over_ul", "test_valid_signals", "test_u_over_ul", "test_gross_return_mean", "train_to_test_u_over_ul_gap"]) if not nested_df.empty else "_Session span too short for nested walk-forward._",
        "",
        "## 5. P1-1 Causal Market Regime Diagnostics (G & I_TOP5)",
        "",
        _md_table(regime_diag_df[regime_diag_df["rule"].isin(["G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5"])], [c for c in ["rule", "regime_filter", "regime_state", "signal_count", "signal_retention_rate", "u_over_ul", "gross_return_mean", "weak_yrs_u_over_ul", "weak_yrs_gross_return_mean"] if c in regime_diag_df.columns]),
        "",
        "## 6. P1-1 Fast-Surge & Volatility-Adaptive Stop-Loss (`barrier_sensitivity.csv`, Rule G)",
        "",
        _md_table(sens_df[sens_df["rule"] == "G_HYBRID_FRESH_IGNITION"], ["config", "horizon", "avg_pt_pct", "avg_sl_pct", "breakeven_u_over_ul", "upper_hit_rate", "lower_hit_rate", "u_over_ul", "edge_vs_breakeven_pp", "gross_return_mean", "holding_sessions_median"]),
        "",
        "## 7. Real `raw` vs `tr_verified` Triple-Barrier Attribution (`h=20`)",
        "",
        _md_table(attr_df, ["slice", "common_complete_rows", "raw_upper_hit_rate", "tr_upper_hit_rate", "raw_gross_return_mean", "tr_gross_return_mean", "outcome_flip_count", "outcome_flip_rate"]),
        "",
        "## 8. `tr_verified` Per-Security Coverage Status Counts (`tr_verified_status_counts.csv`)",
        "",
        cov_summary_md or "_No tr_verified_coverage.parquet in bundle._",
        "",
        "## 9. Latest-Session Full-Market Candidates",
        "",
        f"- Date: `{latest_date}` | Full-market uncapped rows passing any of `C`/`D`/`F`/`G`/`H`/`I`/`J`: **{len(full_cands):,}** (`latest_candidates_full_market.csv`)",
        "",
        "## Known Evidence Boundaries",
        "",
        "- `ex_ca_resume_posthoc` uses future `ca_sidx` (`±5s`) and is strictly a **post-hoc robustness diagnostic**, never a live filter.",
        "- `parameter_grid_*.csv` are tagged `exploratory_in_sample_full_period`; only `walk_forward_comparison.csv` (fixed) and `nested_walk_forward_g.csv` (train-selected) evaluate out-of-sample.",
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
        "nested_wf_rows": int(len(nested_df)),
        "regime_rows": int(len(regime_diag_df)),
        "barrier_sensitivity_rows": int(len(sens_df)),
        "latest_full_candidates": int(len(full_cands)),
        "win20_full_rate": float((panel["cnt_v20"] == 20).mean()),
        "win40_full_rate": float((panel["cnt_v40"] == 40).mean()),
        "s1_incomplete_rows": int((~s1_complete).sum()),
        "s2_incomplete_rows": int((~s2_complete).sum()),
        "ignition_pool_incomplete_rows": int((f_calm_pool_global & (~ig_complete)).sum()),
    }
    pbar_s.finish("Phase 2A-5 全量研究套件完成！")
    LOG.info("Completed Phase 2A-5 surge study: %s", summary)
    return summary
