from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Settings
from .normalization import normalize_stock_code
from .storage.duckdb_store import DuckDBStore

LOG = logging.getLogger(__name__)

# Real corporate actions (excluding Tencent buybacks misclassified in legacy runs).
_REAL_TC_ACTIONS = ("split", "consolidation", "dividend", "bonus_or_rights")


def compute_tr_verified_bars(
    raw_bars: pd.DataFrame,
    corporate_actions: pd.DataFrame,
    *,
    factor_end_tol: float = 1e-3,
    event_date_tol_days: int = 0,
    jump_up: float = 0.50,
    jump_down: float = -0.35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build pure-multiplicative total-return adjusted bars (``tr_verified``) from ``raw`` bars.

    Mathematical basis (verified empirically on ``00005`` HSBC and ``08218`` ECHO INT HOLD):
    - Sina ``qfq.js`` is **purely multiplicative**: ``P_qfq = P_raw * f``, capturing both
      splits/consolidations and cash-dividend ex-date ratios without an additive constant.
    - Sina ``hfq.js`` is **additive** (``P_raw * f + c``) and is intentionally NEVER used here.
    - Each Sina ``qfq_anchor`` / ``qfq_factor`` row at ``ex_date`` governs ``[ex_date, next_ex_date)``
      (i.e. ``pd.merge_asof(..., direction="backward")`` on ``trade_date``).
    - ``volume`` and ``amount`` remain **unadjusted** (raw shares / raw HKD) because cash-dividend
      ex-date factors change prices without changing share counts; all absolute price, amount,
      board-lot, and liquidity filters MUST read ``adjustment_type='raw'``.

    Event-coverage matching rule:
    - For every security, each real Tencent corporate action (``split``, ``consolidation``,
      ``dividend``, or non-buyback ``bonus_or_rights``; legacy ``bonus_or_rights`` containing
      ``回购`` is excluded) with ``ex_date <= max(trade_date)`` is verified **1-to-1** against
      Sina ``qfq_factor`` dates ``<= max(trade_date)`` (**never** ``qfq_anchor``).
    - Default ``event_date_tol_days=0`` requires exact ``ex_date`` match (56/56 historical
      Tencent real events matched Sina ``qfq_factor`` at 0 calendar days on the 10-stock pilot).
      Any unmatched event fails closed with ``missing_sina_factor_for_event``.

    Fail-closed per-security statuses:
    - ``adjusted_qfq``: valid Sina ``qfq`` series covers every bar date (latest factor ≈ 1.0),
      every real Tencent action with ``ex_date <= max(trade_date)`` matches 1-to-1 to a Sina
      ``qfq_factor`` ``<= max(trade_date)``, and no large ex-date step sits on a stale
      ``volume=0`` unchanged ``raw`` close.
    - ``no_recorded_events_raw_passthrough``: no Sina ``qfq`` rows AND no real Tencent action events
      (buybacks excluded); passes ``raw`` OHLC through at factor ``1.0``.
    - ``missing_sina_factor_for_event``: one or more real Tencent corporate actions lack a matching
      Sina ``qfq_factor`` date (whether Sina ``qfq`` is absent entirely or partially missing)
      -> excluded from ``tr_verified``.
    - ``stale_raw_on_ex_date``: a large ``qfq`` step (>=25%) lands on a ``volume=0`` bar whose
      ``raw`` close did not update from the prior bar (e.g. ``02473`` 2024-12-05 split day)
      -> excluded from ``tr_verified`` to prevent synthetic spikes.
    - ``missing_pre_event_anchor``: bars exist before the earliest Sina ``qfq`` factor/anchor date
      -> excluded from ``tr_verified`` (never guesses ``1.0``).
    - ``factor_invalid``: non-positive/non-finite factor or latest ``qfq_factor`` deviates from ``1.0``
      by more than ``factor_end_tol`` -> excluded from ``tr_verified``.
    """
    if event_date_tol_days < 0:
        raise ValueError("event_date_tol_days must be >= 0")

    out_cols = [
        "stock_code", "trade_date", "open", "high", "low", "close",
        "volume", "amount", "turnover_rate", "currency", "provider_used",
    ]
    audit_cols = [
        "stock_code", "tr_status", "raw_rows", "adjusted_rows",
        "qfq_factor_rows", "has_anchor", "latest_qfq_factor",
        "tc_real_action_count", "unmatched_tc_event_count",
        "raw_extreme_jumps", "adj_extreme_jumps", "detail",
    ]
    if raw_bars is None or raw_bars.empty:
        return pd.DataFrame(columns=out_cols), pd.DataFrame(columns=audit_cols)

    bars = raw_bars.copy()
    bars["stock_code"] = bars["stock_code"].map(normalize_stock_code)
    bars["trade_date"] = pd.to_datetime(bars["trade_date"]).dt.date
    bars = bars.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # Split corporate actions into Sina qfq (anchor + factor) and real Tencent event dates.
    qfq_by_code: dict[str, pd.DataFrame] = {}
    tc_real_dates_by_code: dict[str, list] = {}
    if corporate_actions is not None and not corporate_actions.empty:
        ca = corporate_actions.copy()
        ca["stock_code"] = ca["stock_code"].map(normalize_stock_code)
        ca["ex_date"] = pd.to_datetime(ca["ex_date"], errors="coerce").dt.date
        ca = ca.dropna(subset=["ex_date"])

        qfq_df = ca[
            (ca["provider_name"] == "sina_finance")
            & (ca["action_type"].isin(["qfq_anchor", "qfq_factor"]))
        ].copy()
        if not qfq_df.empty:
            for code, grp in qfq_df.groupby("stock_code", sort=False):
                qfq_by_code[str(code)] = (
                    grp.drop_duplicates("ex_date", keep="last")
                    .sort_values("ex_date")
                    .reset_index(drop=True)
                )

        desc_series = (
            ca["description"].fillna("").astype(str)
            if "description" in ca.columns
            else pd.Series("", index=ca.index)
        )
        is_legacy_buyback = (ca["action_type"] == "bonus_or_rights") & desc_series.str.contains("回购")
        tc_real = ca[
            (ca["provider_name"] == "tencent_finance")
            & (ca["action_type"].isin(_REAL_TC_ACTIONS))
            & (~is_legacy_buyback)
        ]
        if not tc_real.empty:
            for code, grp in tc_real.groupby("stock_code", sort=False):
                tc_real_dates_by_code[str(code)] = sorted(set(grp["ex_date"].tolist()))

    def _unmatched_events(tc_dates: list, qfq_factor_dates: list, max_date) -> list:
        """Match sorted Tencent event dates 1-to-1 against Sina qfq_factor dates <= max_date."""
        if not tc_dates:
            return []
        eligible_q = sorted(set(qd for qd in qfq_factor_dates if qd <= max_date))
        if not eligible_q:
            return list(tc_dates)
        if event_date_tol_days == 0:
            qset = set(eligible_q)
            return [d for d in tc_dates if d not in qset]
        # Greedy sorted two-pointer 1-to-1 matching within +/- event_date_tol_days.
        unmatched_out: list = []
        qi = 0
        nq = len(eligible_q)
        for d in sorted(tc_dates):
            while qi < nq and (d - eligible_q[qi]).days > event_date_tol_days:
                qi += 1
            if qi < nq and abs((eligible_q[qi] - d).days) <= event_date_tol_days:
                qi += 1
            else:
                unmatched_out.append(d)
        return unmatched_out

    def _find_stale_ex_dates(
        dates_seq: pd.Series, raw_close: pd.Series, raw_vol: pd.Series, mult_arr: np.ndarray, step_thresh: float = 0.25
    ) -> list:
        """Detect dates where qfq factor jumps >= step_thresh yet raw close stays flat at volume=0."""
        n = len(mult_arr)
        if n < 2:
            return []
        closes = pd.to_numeric(raw_close, errors="coerce").to_numpy(dtype="float64")
        vols = pd.to_numeric(raw_vol, errors="coerce").to_numpy(dtype="float64")
        d_vals = dates_seq.tolist()
        stale_dates = []
        for idx in range(1, n):
            f_prev, f_curr = mult_arr[idx - 1], mult_arr[idx]
            if not (np.isfinite(f_prev) and np.isfinite(f_curr) and f_prev > 0 and f_curr > 0):
                continue
            if abs(f_curr / f_prev - 1.0) < step_thresh:
                continue
            c_prev, c_curr = closes[idx - 1], closes[idx]
            v_curr = vols[idx]
            if not (np.isfinite(c_prev) and np.isfinite(c_curr) and c_prev > 0 and c_curr > 0):
                continue
            if np.isfinite(v_curr) and v_curr == 0 and abs(c_curr / c_prev - 1.0) <= 1e-4:
                stale_dates.append(d_vals[idx])
        return stale_dates

    def _count_extreme_jumps(close_series: pd.Series) -> int:
        c = pd.to_numeric(close_series, errors="coerce").to_numpy(dtype="float64")
        if len(c) < 2:
            return 0
        prev = c[:-1]
        curr = c[1:]
        valid = np.isfinite(prev) & np.isfinite(curr) & (prev > 0) & (curr > 0)
        if not valid.any():
            return 0
        ret = curr[valid] / prev[valid] - 1.0
        return int(((ret >= jump_up) | (ret <= jump_down)).sum())

    adjusted_frames: list[pd.DataFrame] = []
    audit_rows: list[dict] = []

    for code, grp in bars.groupby("stock_code", sort=True):
        code_str = str(code)
        grp = grp.sort_values("trade_date").reset_index(drop=True)
        raw_rows_n = len(grp)
        bar_max_date = grp["trade_date"].iloc[-1]
        raw_jumps = _count_extreme_jumps(grp["close"])
        tc_dates_in_scope = [d for d in tc_real_dates_by_code.get(code_str, []) if d <= bar_max_date]
        tc_action_n = len(tc_dates_in_scope)
        qfq = qfq_by_code.get(code_str)

        if qfq is None or qfq.empty:
            if tc_action_n > 0:
                sample = ",".join(d.isoformat() for d in tc_dates_in_scope[:5])
                audit_rows.append({
                    "stock_code": code_str,
                    "tr_status": "missing_sina_factor_for_event",
                    "raw_rows": raw_rows_n,
                    "adjusted_rows": 0,
                    "qfq_factor_rows": 0,
                    "has_anchor": False,
                    "latest_qfq_factor": None,
                    "tc_real_action_count": tc_action_n,
                    "unmatched_tc_event_count": tc_action_n,
                    "raw_extreme_jumps": raw_jumps,
                    "adj_extreme_jumps": None,
                    "detail": (
                        f"tencent has {tc_action_n} real corporate actions (<= {bar_max_date}) "
                        f"but Sina qfq is absent (sample: {sample})"
                    ),
                })
                continue
            out = grp.copy()
            out["provider_used"] = "tr_verified_raw_passthrough"
            if "currency" not in out.columns:
                out["currency"] = "HKD"
            adjusted_frames.append(out[out_cols])
            audit_rows.append({
                "stock_code": code_str,
                "tr_status": "no_recorded_events_raw_passthrough",
                "raw_rows": raw_rows_n,
                "adjusted_rows": raw_rows_n,
                "qfq_factor_rows": 0,
                "has_anchor": False,
                "latest_qfq_factor": 1.0,
                "tc_real_action_count": 0,
                "unmatched_tc_event_count": 0,
                "raw_extreme_jumps": raw_jumps,
                "adj_extreme_jumps": raw_jumps,
                "detail": "no Sina qfq or Tencent real corporate action events",
            })
            continue

        factors_num = pd.to_numeric(qfq["raw_factor"], errors="coerce")
        has_anchor = bool((qfq["action_type"] == "qfq_anchor").any())
        non_anchor = qfq[qfq["action_type"] == "qfq_factor"]
        non_anchor_in_scope = non_anchor[non_anchor["ex_date"] <= bar_max_date]
        qfq_factor_dates = non_anchor["ex_date"].tolist() if not non_anchor.empty else []
        unmatched = _unmatched_events(tc_dates_in_scope, qfq_factor_dates, bar_max_date)
        qfq_in_scope = qfq[qfq["ex_date"] <= bar_max_date]
        latest_qfq = (
            float(pd.to_numeric(non_anchor_in_scope["raw_factor"], errors="coerce").iloc[-1])
            if not non_anchor_in_scope.empty
            else (
                float(pd.to_numeric(qfq_in_scope["raw_factor"], errors="coerce").iloc[-1])
                if not qfq_in_scope.empty
                else float("nan")
            )
        )
        if unmatched:
            sample = ",".join(d.isoformat() for d in unmatched[:5])
            audit_rows.append({
                "stock_code": code_str,
                "tr_status": "missing_sina_factor_for_event",
                "raw_rows": raw_rows_n,
                "adjusted_rows": 0,
                "qfq_factor_rows": int(len(qfq)),
                "has_anchor": has_anchor,
                "latest_qfq_factor": latest_qfq if np.isfinite(latest_qfq) else None,
                "tc_real_action_count": tc_action_n,
                "unmatched_tc_event_count": len(unmatched),
                "raw_extreme_jumps": raw_jumps,
                "adj_extreme_jumps": None,
                "detail": (
                    f"{len(unmatched)}/{tc_action_n} real Tencent corporate actions (<= {bar_max_date}) "
                    f"lack 1-to-1 Sina qfq_factor match (<= bar_max) within +/-{event_date_tol_days}d (sample: {sample})"
                ),
            })
            continue
        if factors_num.isna().any() or not np.isfinite(factors_num).all() or (factors_num <= 0).any():
            audit_rows.append({
                "stock_code": code_str,
                "tr_status": "factor_invalid",
                "raw_rows": raw_rows_n,
                "adjusted_rows": 0,
                "qfq_factor_rows": int(len(qfq)),
                "has_anchor": has_anchor,
                "latest_qfq_factor": latest_qfq if np.isfinite(latest_qfq) else None,
                "tc_real_action_count": tc_action_n,
                "unmatched_tc_event_count": 0,
                "raw_extreme_jumps": raw_jumps,
                "adj_extreme_jumps": None,
                "detail": "non-positive or non-finite Sina qfq raw_factor",
            })
            continue
        if abs(latest_qfq - 1.0) > factor_end_tol:
            audit_rows.append({
                "stock_code": code_str,
                "tr_status": "factor_invalid",
                "raw_rows": raw_rows_n,
                "adjusted_rows": 0,
                "qfq_factor_rows": int(len(qfq)),
                "has_anchor": has_anchor,
                "latest_qfq_factor": latest_qfq,
                "tc_real_action_count": tc_action_n,
                "unmatched_tc_event_count": 0,
                "raw_extreme_jumps": raw_jumps,
                "adj_extreme_jumps": None,
                "detail": f"latest qfq_factor={latest_qfq} deviates from 1.0 by > {factor_end_tol}",
            })
            continue

        # Merge qfq factors backward onto trade_date so [ex_date_i, ex_date_{i+1}) uses f_i.
        left = grp.copy()
        left["_td_ns"] = pd.to_datetime(left["trade_date"]).astype("datetime64[ns]")
        right = pd.DataFrame({
            "_td_ns": pd.to_datetime(qfq["ex_date"]).astype("datetime64[ns]"),
            "_qfq_factor": factors_num.to_numpy(dtype="float64"),
        }).sort_values("_td_ns")
        merged = pd.merge_asof(left, right, on="_td_ns", direction="backward")
        missing_pre = int(merged["_qfq_factor"].isna().sum())
        if missing_pre > 0:
            audit_rows.append({
                "stock_code": code_str,
                "tr_status": "missing_pre_event_anchor",
                "raw_rows": raw_rows_n,
                "adjusted_rows": 0,
                "qfq_factor_rows": int(len(qfq)),
                "has_anchor": has_anchor,
                "latest_qfq_factor": latest_qfq,
                "tc_real_action_count": tc_action_n,
                "unmatched_tc_event_count": 0,
                "raw_extreme_jumps": raw_jumps,
                "adj_extreme_jumps": None,
                "detail": f"{missing_pre} bars predate earliest Sina qfq date {qfq['ex_date'].iloc[0]}",
            })
            continue

        mult = merged["_qfq_factor"].to_numpy(dtype="float64")
        stale_ex = _find_stale_ex_dates(merged["trade_date"], merged["close"], merged["volume"], mult)
        if stale_ex:
            sample = ",".join(d.isoformat() for d in stale_ex[:5])
            audit_rows.append({
                "stock_code": code_str,
                "tr_status": "stale_raw_on_ex_date",
                "raw_rows": raw_rows_n,
                "adjusted_rows": 0,
                "qfq_factor_rows": int(len(qfq)),
                "has_anchor": has_anchor,
                "latest_qfq_factor": latest_qfq,
                "tc_real_action_count": tc_action_n,
                "unmatched_tc_event_count": 0,
                "raw_extreme_jumps": raw_jumps,
                "adj_extreme_jumps": None,
                "detail": (
                    f"{len(stale_ex)} ex-date bar(s) have large qfq step (>=25%) with volume=0 "
                    f"and unchanged stale raw close (sample: {sample})"
                ),
            })
            continue

        for col in ("open", "high", "low", "close"):
            merged[col] = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype="float64") * mult
        merged["provider_used"] = "tr_verified_qfq"
        if "currency" not in merged.columns:
            merged["currency"] = "HKD"
        adj_jumps = _count_extreme_jumps(merged["close"])
        adjusted_frames.append(merged[out_cols])
        audit_rows.append({
            "stock_code": code_str,
            "tr_status": "adjusted_qfq",
            "raw_rows": raw_rows_n,
            "adjusted_rows": raw_rows_n,
            "qfq_factor_rows": int(len(qfq)),
            "has_anchor": has_anchor,
            "latest_qfq_factor": latest_qfq,
            "tc_real_action_count": tc_action_n,
            "unmatched_tc_event_count": 0,
            "raw_extreme_jumps": raw_jumps,
            "adj_extreme_jumps": adj_jumps,
            "detail": "",
        })

    adjusted_df = pd.concat(adjusted_frames, ignore_index=True) if adjusted_frames else pd.DataFrame(columns=out_cols)
    audit_df = pd.DataFrame(audit_rows, columns=audit_cols) if audit_rows else pd.DataFrame(columns=audit_cols)
    return adjusted_df, audit_df


def build_adjusted_bars(
    settings: Settings,
    *,
    policy_version: str = "policy_v2",
    target_adjustment: str = "tr_verified",
    ordinary_only: bool = False,
    event_date_tol_days: int = 0,
    dry_run: bool = False,
    report_tag: str | None = None,
) -> dict:
    """Build and persist ``tr_verified`` total-return adjusted bars from ``canonical/raw`` bars."""
    norm_policy = (policy_version or "policy_v2").strip() or "policy_v2"
    norm_target = (target_adjustment or "tr_verified").strip().lower()
    if norm_target in {"raw", "hfq"}:
        raise ValueError(f"target_adjustment cannot be {norm_target!r} (tr_verified uses pure multiplicative qfq only)")
    if event_date_tol_days < 0:
        raise ValueError("event_date_tol_days must be >= 0")

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        if ordinary_only:
            ord_codes = store.get_universe(include_unknown=False)
            if not ord_codes:
                raise ValueError("No ordinary/ordinary_candidate securities found in security_master")
            with store.codes_filter_sql(ord_codes, table_name="_adj_ord_codes") as (code_sql, code_params):
                raw_bars = store.query_df(
                    "SELECT stock_code, trade_date, open, high, low, close, volume, amount, turnover_rate, currency "
                    "FROM daily_bars WHERE source = 'canonical' AND adjustment_type = 'raw' "
                    f"AND COALESCE(policy_version, '') = ? AND {code_sql} ORDER BY stock_code, trade_date",
                    [norm_policy, *code_params],
                )
                ca = store.query_df(
                    "SELECT provider_name, stock_code, ex_date, action_type, split_ratio, raw_factor, description "
                    f"FROM corporate_action_events WHERE {code_sql} ORDER BY stock_code, ex_date",
                    code_params,
                )
        else:
            raw_bars = store.query_df(
                "SELECT stock_code, trade_date, open, high, low, close, volume, amount, turnover_rate, currency "
                "FROM daily_bars WHERE source = 'canonical' AND adjustment_type = 'raw' "
                "AND COALESCE(policy_version, '') = ? ORDER BY stock_code, trade_date",
                [norm_policy],
            )
            ca = store.query_df(
                "SELECT provider_name, stock_code, ex_date, action_type, split_ratio, raw_factor, description "
                "FROM corporate_action_events ORDER BY stock_code, ex_date"
            )

        if dry_run:
            secs = int(raw_bars["stock_code"].nunique()) if not raw_bars.empty else 0
            return {
                "dry_run": True,
                "policy_version": norm_policy,
                "target_adjustment": norm_target,
                "event_date_tol_days": event_date_tol_days,
                "raw_rows": int(len(raw_bars)),
                "raw_securities": secs,
                "corporate_action_rows": int(len(ca)),
            }

        if raw_bars.empty:
            raise ValueError(
                f"No canonical/raw bars found for policy_version={norm_policy!r}"
                f"{' (ordinary_only=True)' if ordinary_only else ''}; "
                f"refusing to replace existing {norm_target!r} slice."
            )

        adjusted_df, audit_df = compute_tr_verified_bars(
            raw_bars, ca, event_date_tol_days=event_date_tol_days
        )
        saved_rows = store.replace_adjusted_daily_bars_scope(
            adjusted_df,
            adjustment_type=norm_target,
            source="canonical",
            policy_version=norm_policy,
            allow_empty=True,
        )

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in (report_tag or norm_policy))
    csv_path = settings.reports_dir / f"tr_verified_adjustment_{safe_tag}.csv"
    md_path = settings.reports_dir / f"tr_verified_adjustment_{safe_tag}.md"
    audit_df.to_csv(csv_path, index=False, encoding="utf-8")

    status_counts = audit_df["tr_status"].value_counts().to_dict() if not audit_df.empty else {}
    raw_jumps_total = int(audit_df["raw_extreme_jumps"].fillna(0).sum()) if not audit_df.empty else 0
    adj_jumps_included = int(
        audit_df.loc[audit_df["adjusted_rows"] > 0, "adj_extreme_jumps"].fillna(0).sum()
    ) if not audit_df.empty else 0
    raw_jumps_included = int(
        audit_df.loc[audit_df["adjusted_rows"] > 0, "raw_extreme_jumps"].fillna(0).sum()
    ) if not audit_df.empty else 0

    lines = [
        f"# Total-Return Adjusted Bars Report (`{norm_target}`)",
        "",
        f"- Source policy version: `{norm_policy}`",
        "- Adjustment basis: pure multiplicative Sina `qfq` (`P_adj = P_raw * f`); additive `hfq` is NEVER used.",
        "- Volume & amount: kept unadjusted (`raw` shares / `raw` HKD); absolute price/liquidity filters MUST read `raw`.",
        (
            f"- Event coverage rule: every real Tencent corporate action with `ex_date <= max(trade_date)` "
            f"must match a Sina `qfq_factor` date (never `qfq_anchor`) within `+/-{event_date_tol_days}` calendar day(s)."
        ),
        f"- Raw input rows: **{len(raw_bars):,}** across **{int(raw_bars['stock_code'].nunique()) if not raw_bars.empty else 0:,}** securities",
        f"- Saved `{norm_target}` rows: **{saved_rows:,}** across **{int((audit_df['adjusted_rows'] > 0).sum()) if not audit_df.empty else 0:,}** securities",
        f"- Extreme jumps (included securities): raw **{raw_jumps_included:,}** → `{norm_target}` **{adj_jumps_included:,}** (all raw={raw_jumps_total:,})",
        f"- Audit CSV: `{csv_path.name}`",
        "",
        "## Per-security status breakdown",
        "",
        "| Status | Securities |",
        "|---|---:|",
    ]
    for st, cnt in sorted(status_counts.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"| `{st}` | {cnt:,} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "policy_version": norm_policy,
        "target_adjustment": norm_target,
        "event_date_tol_days": event_date_tol_days,
        "raw_rows": int(len(raw_bars)),
        "saved_rows": int(saved_rows),
        "securities_total": int(len(audit_df)),
        "securities_adjusted": int((audit_df["adjusted_rows"] > 0).sum()) if not audit_df.empty else 0,
        "status_counts": {k: int(v) for k, v in status_counts.items()},
        "raw_extreme_jumps_included": raw_jumps_included,
        "adj_extreme_jumps_included": adj_jumps_included,
        "report_path": str(md_path),
        "audit_csv_path": str(csv_path),
    }
    LOG.info("Built %s bars: %s", norm_target, summary)
    return summary
