from __future__ import annotations

import logging
import math
import re
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pandas as pd

from ..calendar import HKEXCalendar
from ..config import Settings
from ..normalization import (
    OHLC_PRICE_TOLERANCE,
    is_hkd_currency,
    normalize_stock_code,
)
from ..providers.base import RateLimitError
from ..providers.hkex_daily_quotations import (
    HKEXDailyQuotationsProvider,
    archive_version_sort_key,
    infer_quotation_date_and_board,
    parse_daily_quotation_html,
)
from ..providers.sina_factors import SinaHKFactorProvider, parse_sina_factor_js
from ..storage.duckdb_store import DuckDBStore

LOG = logging.getLogger(__name__)


@contextmanager
def _null_code_filter():
    yield None, []

# Priority order for canonical daily bar selection.
# Board-lot active days prefer official HKEX quotations (when open/high/low are
# all present from sales records), then exact-HKD Sina, then Tencent, then Yahoo.
# In policy_v2, when close disagrees (conflict_type='price_mismatch') without
# complete HKEX official data, prefer Tencent OHLC because Sina exhibited
# stale/shifted closes across 2021-03..2021-05 (1,728 outside own H/L vs 0).
_CANONICAL_PRIMARY_ORDER = (
    "hkex_daily_quotations",
    "akshare_sina",
    "tencent_finance",
    "yahoo_finance",
)
_AMOUNT_PROVIDER_ORDER = (
    "hkex_daily_quotations",
    "akshare_sina",
    "tencent_finance",
    "tickflow_free",
)


def _iter_provider_groups(pbars: pd.DataFrame):
    """Yield ``(stock_code, trade_date, by_provider)`` from SQL-sorted bars without pandas groupby slicing."""
    cols = list(pbars.columns)
    code_idx = cols.index("stock_code")
    date_idx = cols.index("trade_date")
    prov_idx = cols.index("provider_name")
    col_lists = [pbars[col].tolist() for col in cols]
    cur_key: tuple[str, date] | None = None
    by_provider: dict[str, dict] = {}
    for row_vals in zip(*col_lists):
        key = (row_vals[code_idx], row_vals[date_idx])
        if key != cur_key:
            if cur_key is not None:
                yield cur_key[0], cur_key[1], by_provider
            cur_key = key
            by_provider = {}
        by_provider[row_vals[prov_idx]] = dict(zip(cols, row_vals))
    if cur_key is not None:
        yield cur_key[0], cur_key[1], by_provider


def _mirror_hkex_quotes_to_provider_bars(
    store: DuckDBStore, frame: pd.DataFrame
) -> int:
    """Mirror non-suspended HKEX official quotes into immutable provider_daily_bars.

    Leaves ``open``, ``high``, and ``low`` NULL whenever the exchange reported
    ``-`` (zero board-lot trades), never fabricating OHLC values.
    """
    if frame.empty:
        return 0
    mirrored = frame.copy()
    mirrored["turnover_rate"] = None
    mirrored["adj_close"] = None
    return store.save_provider_bars(
        mirrored[
            [
                "stock_code", "trade_date", "currency", "open", "high", "low",
                "close", "adj_close", "volume", "amount", "turnover_rate",
                "suspended", "raw_file_path",
            ]
        ],
        provider_name="hkex_daily_quotations",
        adjustment_type="raw",
        logical_source="hkex_daily_quotations",
    )


def sync_hkex_quotations(
    settings: Settings,
    start_date: date | None = None,
    end_date: date | None = None,
    *,
    boards: tuple[str, ...] = ("main", "gem"),
    local_dir: str | Path | None = None,
    stock_codes: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    provider: HKEXDailyQuotationsProvider | None = None,
) -> dict:
    """Download or import official HKEX Daily Quotations HTML files."""
    code_filter = {normalize_stock_code(c) for c in stock_codes} if stock_codes else None
    calendar = HKEXCalendar()
    summary = {
        "files_processed": 0,
        "files_missing": 0,
        "rows_saved": 0,
        "suspended_rows": 0,
        "active_rows": 0,
    }

    if local_dir is not None:
        base = Path(local_dir)
        files = sorted(base.rglob("*.htm"))
        if dry_run:
            summary["files_found"] = len(files)
            return summary
        dated_files: list[tuple[date, str, tuple[str, str], Path]] = []
        for path in files:
            trade_date, board = infer_quotation_date_and_board(path)
            if board not in boards:
                continue
            if start_date and trade_date < start_date:
                continue
            if end_date and trade_date > end_date:
                continue
            dated_files.append((trade_date, board, archive_version_sort_key(path), path))
        dated_files.sort(key=lambda item: (item[0], item[1], item[2]))
        total_files = len(dated_files)
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            for done_files, (trade_date, board, _, path) in enumerate(dated_files, start=1):
                t0 = time.monotonic()
                html = path.read_bytes().decode("iso-8859-1", errors="replace")
                parsed = parse_daily_quotation_html(
                    html, trade_date, board, raw_file_path=str(path)
                )
                if code_filter is not None and not parsed.empty:
                    parsed = parsed[parsed["stock_code"].isin(code_filter)].copy()
                summary["files_processed"] += 1
                row_n = len(parsed)
                saved = 0
                susp_n = int(parsed["suspended"].sum()) if not parsed.empty else 0
                if not parsed.empty:
                    saved = store.save_hkex_official_quotes(parsed)
                    _mirror_hkex_quotes_to_provider_bars(store, parsed)
                    summary["rows_saved"] += saved
                    summary["suspended_rows"] += susp_n
                    summary["active_rows"] += int((~parsed["suspended"]).sum())
                LOG.info(
                    "HKEX local %d/%d (%s %s): parsed=%d saved=%d suspended=%d in %.1fs",
                    done_files,
                    total_files,
                    trade_date.isoformat(),
                    board,
                    row_n,
                    saved,
                    susp_n,
                    time.monotonic() - t0,
                )
        return summary

    if start_date is None or end_date is None:
        raise ValueError("start_date and end_date are required when not using --from-dir")
    sessions = calendar.sessions_in_range(start_date, end_date, allow_approx=False)
    if dry_run:
        summary["sessions"] = len(sessions)
        summary["boards"] = list(boards)
        return summary

    owns_provider = provider is None
    client = provider or HKEXDailyQuotationsProvider()
    total_tasks = len(sessions) * len(boards)
    done_tasks = 0
    try:
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            if sessions:
                store.save_trading_calendar(calendar.build_calendar_frame(start_date, end_date, allow_approx=False))
            for session_date in sessions:
                for board in boards:
                    done_tasks += 1
                    t0 = time.monotonic()
                    parsed = client.fetch_and_parse(
                        session_date, board, settings.raw_dir, force=force
                    )
                    if parsed is None:
                        summary["files_missing"] += 1
                        LOG.info(
                            "HKEX %d/%d (%s %s): missing (missing_total=%d) in %.1fs",
                            done_tasks,
                            total_tasks,
                            session_date.isoformat(),
                            board,
                            summary["files_missing"],
                            time.monotonic() - t0,
                        )
                        continue
                    summary["files_processed"] += 1
                    if code_filter is not None and not parsed.empty:
                        parsed = parsed[parsed["stock_code"].isin(code_filter)].copy()
                    row_n = len(parsed)
                    saved = 0
                    susp_n = int(parsed["suspended"].sum()) if not parsed.empty else 0
                    if not parsed.empty:
                        saved = store.save_hkex_official_quotes(parsed)
                        _mirror_hkex_quotes_to_provider_bars(store, parsed)
                        summary["rows_saved"] += saved
                        summary["suspended_rows"] += susp_n
                        summary["active_rows"] += int((~parsed["suspended"]).sum())
                    LOG.info(
                        "HKEX %d/%d (%s %s): parsed=%d saved=%d suspended=%d in %.1fs",
                        done_tasks,
                        total_tasks,
                        session_date.isoformat(),
                        board,
                        row_n,
                        saved,
                        susp_n,
                        time.monotonic() - t0,
                    )
    finally:
        if owns_provider:
            client.close()
    return summary


_SINA_FACTOR_FILE_RE = re.compile(r"^(\d{5})_(qfq|hfq)\.js$", re.IGNORECASE)


def sync_sina_factors(
    settings: Settings,
    stock_codes: list[str] | None = None,
    *,
    local_dir: str | Path | None = None,
    dry_run: bool = False,
    provider: SinaHKFactorProvider | None = None,
) -> dict:
    codes = [normalize_stock_code(c) for c in stock_codes] if stock_codes else []
    code_filter = set(codes) if codes else None

    if local_dir is not None:
        base = Path(local_dir)
        if not base.exists():
            raise FileNotFoundError(f"Sina factor archive directory does not exist: {base}")
        matched: list[tuple[Path, str, str]] = []
        for path in sorted(base.rglob("*.js")):
            m = _SINA_FACTOR_FILE_RE.match(path.name)
            if not m:
                continue
            code, kind = normalize_stock_code(m.group(1)), m.group(2).lower()
            if code_filter is not None and code not in code_filter:
                continue
            matched.append((path, code, kind))
        seen_codes = sorted({code for _, code, _ in matched})
        summary = {
            "securities": len(seen_codes),
            "files_processed": 0,
            "events_saved": 0,
            "failed": 0,
            "mode": "local_dir",
        }
        if dry_run:
            summary["files_matched"] = len(matched)
            return summary
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            for idx, (path, code, kind) in enumerate(matched, start=1):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                    events = parse_sina_factor_js(text, code, kind=kind)
                    if not events.empty:
                        summary["events_saved"] += store.save_corporate_actions(events)
                    summary["files_processed"] += 1
                except Exception as exc:
                    LOG.warning("Failed to parse local Sina factor file %s: %s", path, exc)
                    summary["failed"] += 1
                if idx % 200 == 0 or idx == len(matched):
                    LOG.info(
                        "Sina local factors %d/%d: events_saved=%d failed=%d",
                        idx,
                        len(matched),
                        summary["events_saved"],
                        summary["failed"],
                    )
        return summary

    summary = {"securities": len(codes), "events_saved": 0, "failed": 0}
    if dry_run:
        return summary
    owns_provider = provider is None
    client = provider or SinaHKFactorProvider()
    try:
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            for code in codes:
                try:
                    events = client.get_factors(code, raw_dir=settings.raw_dir)
                    if not events.empty:
                        summary["events_saved"] += store.save_corporate_actions(events)
                except RateLimitError:
                    raise
                except Exception as exc:
                    LOG.warning("Failed to fetch Sina factors for %s: %s", code, exc)
                    summary["failed"] += 1
    finally:
        if owns_provider:
            client.close()
    return summary


def _safe_float(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _rel_spread(values: list[float]) -> float | None:
    if len(values) < 2:
        return 0.0 if values else None
    lo, hi = min(values), max(values)
    denom = max(abs(lo), abs(hi), 1e-12)
    return (hi - lo) / denom


def _is_near_action(
    trade_date: date,
    action_dates: set[date],
    calendar: HKEXCalendar,
    window_days: int = 12,
) -> bool:
    for ex_date in action_dates:
        if abs((trade_date - ex_date).days) <= window_days:
            if abs(calendar.session_distance(ex_date, trade_date, allow_approx=False)) <= 2:
                return True
    return False


def _is_valid_ohlc_row(row: dict, tolerance: float = OHLC_PRICE_TOLERANCE) -> bool:
    o = _safe_float(row.get("open"))
    h = _safe_float(row.get("high"))
    lo = _safe_float(row.get("low"))
    c = _safe_float(row.get("close"))
    if any(v is None or v <= 0 for v in (o, h, lo, c)):
        return False
    return not (
        lo > h + tolerance
        or o < lo - tolerance
        or o > h + tolerance
        or c < lo - tolerance
        or c > h + tolerance
    )


def _is_nominal_outside_hl(row: dict, tolerance: float = OHLC_PRICE_TOLERANCE) -> bool:
    o = _safe_float(row.get("open"))
    h = _safe_float(row.get("high"))
    lo = _safe_float(row.get("low"))
    c = _safe_float(row.get("close"))
    if any(v is None or v <= 0 for v in (o, h, lo, c)):
        return False
    return (
        lo <= h + tolerance
        and lo - tolerance <= o <= h + tolerance
        and (c < lo - tolerance or c > h + tolerance)
    )


def _is_hkex_nominal_only(row: dict, official: dict | None = None) -> bool:
    o = _safe_float(row.get("open"))
    h = _safe_float(row.get("high"))
    lo = _safe_float(row.get("low"))
    c = _safe_float(row.get("close"))
    if not (o is None and h is None and lo is None and c is not None and c > 0):
        return False
    vol = _safe_float(row.get("volume"))
    amt = _safe_float(row.get("amount"))
    if vol is not None and vol == 0 and (amt is None or amt == 0.0):
        return True
    if official is not None and (vol is None or vol == 0):
        off_vol = _safe_float(official.get("volume"))
        off_odd = _safe_float(official.get("odd_lot_volume"))
        if (off_vol is None or off_vol == 0) and (off_odd is not None and off_odd > 0):
            return True
    return False


def reconcile_bars(
    settings: Settings,
    *,
    stock_codes: list[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    adjustment_type: str = "raw",
    policy_version: str = "policy_v1",
    price_rel_tol: float = 0.005,
    amount_rel_tol: float = 0.02,
    build_canonical: bool = False,
    ordinary_only: bool = False,
    report_tag: str | None = None,
) -> dict:
    """Reconcile append-only provider_daily_bars against HKEX official quotes and corporate actions."""
    norm_adj = (adjustment_type or "raw").strip().lower()
    norm_policy = (policy_version or "policy_v1").strip() or "policy_v1"
    if ordinary_only and stock_codes is not None:
        raise ValueError("ordinary_only cannot be combined with stock_codes")
    requested_codes: list[str] | None = None
    if stock_codes is not None:
        requested_codes = sorted({normalize_stock_code(c) for c in stock_codes})
        if not requested_codes:
            raise ValueError("stock_codes must not be empty when provided")

    calendar = HKEXCalendar()
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        if ordinary_only:
            requested_codes = store.get_universe(include_unknown=False)
            if not requested_codes:
                raise ValueError("No ordinary/ordinary_candidate securities found in security_master")
        with store.codes_filter_sql(requested_codes, table_name="_rec_req_codes") if requested_codes is not None else _null_code_filter() as (req_code_sql, req_code_params):
            filters = ["adjustment_type = ?"]
            params: list[object] = [norm_adj]
            if req_code_sql is not None:
                filters.append(req_code_sql)
                params.extend(req_code_params)
            if start_date is not None:
                filters.append("trade_date >= ?")
                params.append(start_date)
            if end_date is not None:
                filters.append("trade_date <= ?")
                params.append(end_date)
            where_sql = " AND ".join(filters)

            pbars = store.query_df(
                f"""
                SELECT observation_id, version_num, provider_name, stock_code, trade_date, currency,
                       open, high, low, close, volume, amount, turnover_rate, suspended
                FROM provider_daily_bars_latest
                WHERE {where_sql}
                ORDER BY stock_code, trade_date, provider_name
                """,
                params,
            )
        if pbars.empty:
            if build_canonical and requested_codes is not None:
                store.save_canonical_bars(
                    pd.DataFrame(),
                    sync_to_daily_bars=True,
                    policy_version=norm_policy,
                    purge_scope=(requested_codes, start_date, end_date, norm_adj),
                )
            return {
                "rows_audited": 0,
                "securities": 0,
                "skipped_non_hkd": 0,
                "skipped_non_session": 0,
                "policy_version": norm_policy,
                "adjustment_type": norm_adj,
                "conflict_counts": {},
                "canonical_rows": 0,
            }

        pbars["trade_date"] = pd.to_datetime(pbars["trade_date"]).dt.date
        codes_present = sorted(pbars["stock_code"].unique().tolist())
        min_d, max_d = pbars["trade_date"].min(), pbars["trade_date"].max()
        store.save_trading_calendar(calendar.build_calendar_frame(min_d, max_d, allow_approx=False))

        # When reconciling the entire database (requested_codes is None), avoid building
        # a 17k-parameter IN list against metadata tables; load them directly.
        meta_ctx = (
            store.codes_filter_sql(codes_present, table_name="_rec_meta_codes")
            if requested_codes is not None
            else _null_code_filter()
        )
        with meta_ctx as (meta_code_sql, meta_code_params):
            sm_where = f" WHERE {meta_code_sql}" if meta_code_sql is not None else ""
            sm = store.query_df(
                f"SELECT stock_code, board_lot, currency FROM security_master{sm_where}",
                meta_code_params,
            )
            board_lot_map = {
                r.stock_code: int(r.board_lot)
                for r in sm.itertuples(index=False)
                if r.board_lot is not None and not pd.isna(r.board_lot) and int(r.board_lot) > 0
            }
            sec_currency_map = {
                r.stock_code: (None if r.currency is None or pd.isna(r.currency) else (str(r.currency).strip().upper() or None))
                for r in sm.itertuples(index=False)
            }

            hkex_where = (
                f"{meta_code_sql} AND trade_date BETWEEN ? AND ?"
                if meta_code_sql is not None
                else "trade_date BETWEEN ? AND ?"
            )
            hkex = store.query_df(
                f"""
                SELECT trade_date, stock_code, currency, suspended, open, high, low, close,
                       volume, odd_lot_volume, amount
                FROM hkex_official_quotes
                WHERE {hkex_where}
                """,
                [*meta_code_params, min_d, max_d],
            )
            hkex_map: dict[tuple[str, date], dict] = {}
            if not hkex.empty:
                hkex["trade_date"] = pd.to_datetime(hkex["trade_date"]).dt.date
                for rec in hkex.to_dict("records"):
                    hkex_map[(rec["stock_code"], rec["trade_date"])] = rec

            ca_base = (
                "action_type IN ('split', 'consolidation', 'dividend', 'bonus_or_rights', 'hfq_factor', 'qfq_factor') "
                "AND NOT (action_type = 'bonus_or_rights' AND COALESCE(description, '') LIKE '%回购%')"
            )
            ca_where = f"{meta_code_sql} AND {ca_base}" if meta_code_sql is not None else ca_base
            ca = store.query_df(
                f"""
                SELECT stock_code, ex_date, action_type, split_ratio
                FROM corporate_action_events
                WHERE {ca_where}
                """,
                meta_code_params,
            )
        action_dates_map: dict[str, set[date]] = {}
        if not ca.empty:
            ca["ex_date"] = pd.to_datetime(ca["ex_date"]).dt.date
            for rec in ca.itertuples(index=False):
                # Ignore factor rows with no ratio change (step_ratio == 1.0).
                if (
                    rec.action_type in ("hfq_factor", "qfq_factor")
                    and rec.split_ratio is not None
                    and not pd.isna(rec.split_ratio)
                    and abs(float(rec.split_ratio) - 1.0) < 1e-6
                ):
                    continue
                action_dates_map.setdefault(rec.stock_code, set()).add(rec.ex_date)

        audit_records: list[dict] = []
        canonical_records: list[dict] = []
        skipped_non_hkd = 0
        skipped_non_session = 0

        for code, tdate, by_provider in _iter_provider_groups(pbars):
            providers = sorted(by_provider)
            official = hkex_map.get((code, tdate))
            official_suspended = bool(official["suspended"]) if official is not None else None
            # Fail-closed currency guard: unknown, non-HKD, or conflicting currencies
            # are flagged and barred from HKD canonical bars.
            sec_ccy = sec_currency_map.get(code)
            currencies = {
                str(c).strip().upper()
                for rec in by_provider.values()
                if (c := rec.get("currency")) is not None and not pd.isna(c) and str(c).strip()
            }
            if official is not None and official.get("currency") and not pd.isna(official.get("currency")):
                off_ccy = str(official["currency"]).strip().upper()
                if off_ccy:
                    currencies.add(off_ccy)
            if sec_ccy:
                currencies.add(sec_ccy)
            eff_ccy = sec_ccy or (next(iter(currencies)) if len(currencies) == 1 else None)
            currency_conflict = (
                eff_ccy is None
                or len(currencies) > 1
                or any(not is_hkd_currency(c) for c in currencies)
                or not is_hkd_currency(eff_ccy)
            )
            if currency_conflict:
                skipped_non_hkd += 1
            is_session = calendar.is_session(tdate, allow_approx=False)
            if not is_session:
                skipped_non_session += 1
            board_lot = board_lot_map.get(code, 0)

            closes = [
                _safe_float(rec.get("close"))
                for rec in by_provider.values()
                if _safe_float(rec.get("close")) is not None and _safe_float(rec.get("close")) > 0
            ]
            volumes = [
                int(round(float(rec["volume"])))
                for rec in by_provider.values()
                if rec.get("volume") is not None and not pd.isna(rec.get("volume"))
            ]
            amounts = [
                _safe_float(rec.get("amount"))
                for rec in by_provider.values()
                if _safe_float(rec.get("amount")) is not None
            ]
            pos_amounts = [a for a in amounts if a > 0]
            close_spread = _rel_spread(closes)
            amount_spread = _rel_spread(pos_amounts) if len(pos_amounts) >= 2 else None
            vol_min = min(volumes) if volumes else None
            vol_max = max(volumes) if volumes else None
            amt_min = min(amounts) if amounts else None
            amt_max = max(amounts) if amounts else None
            zero_vol_present = any(v == 0 for v in volumes)
            pos_vol_present = any(v > 0 for v in volumes)
            has_pos_vol_zero_amt = any(
                (v := _safe_float(rec.get("volume"))) is not None
                and v > 0
                and _safe_float(rec.get("amount")) == 0.0
                for rec in by_provider.values()
            )
            has_pos_vol_pos_amt = any(
                (v := _safe_float(rec.get("volume"))) is not None
                and v > 0
                and ((a := _safe_float(rec.get("amount"))) is not None and a > 0.0)
                for rec in by_provider.values()
            )

            # Classify conflict type deterministically.
            detail_parts: list[str] = []
            if currency_conflict:
                conflict_type = "currency_mismatch_or_non_hkd"
                label = sorted(currencies) if currencies else ["UNKNOWN"]
                detail_parts.append(f"currencies={label}, sec_ccy={sec_ccy}")
            elif not is_session:
                conflict_type = "non_session_date"
                detail_parts.append("date is not an XHKG trading session")
            elif official_suspended is True:
                conflict_type = "confirmed_suspended"
                detail_parts.append("HKEX official TRADING SUSPENDED/HALTED")
            elif len(providers) < 2:
                conflict_type = "single_provider_only"
            elif close_spread is not None and close_spread > price_rel_tol and _is_near_action(
                tdate, action_dates_map.get(code, set()), calendar
            ):
                conflict_type = "corporate_action_boundary"
                detail_parts.append(f"close_spread={close_spread:.4f} near recorded ex_date")
            elif zero_vol_present and pos_vol_present:
                off_odd_f = _safe_float(official.get("odd_lot_volume")) if official is not None else None
                off_high_f = _safe_float(official.get("high")) if official is not None else None
                is_odd_lot_case = (
                    (board_lot > 0 and vol_max is not None and vol_max < board_lot)
                    or (amt_max is not None and amt_max < 100.0)
                    or (official is not None and off_odd_f is not None and off_odd_f > 0 and off_high_f is None)
                )
                if is_odd_lot_case:
                    conflict_type = "odd_lot_or_sub50hkd_rounding"
                    detail_parts.append(
                        f"vol_min={vol_min}, vol_max={vol_max}, board_lot={board_lot or 'unknown'}, amt_max={amt_max}"
                    )
                elif (board_lot > 0 and vol_max is not None and vol_max >= board_lot) or (
                    amt_max is not None and amt_max >= 500.0
                ):
                    conflict_type = "activity_conflict_zero_vs_positive"
                    detail_parts.append(
                        "vol_by_provider=" + ",".join(f"{p}:{by_provider[p].get('volume')}" for p in providers)
                    )
                else:
                    conflict_type = "odd_lot_or_sub50hkd_rounding"
                    detail_parts.append(f"small vol_max={vol_max}, amt_max={amt_max}")
            elif has_pos_vol_zero_amt and has_pos_vol_pos_amt:
                max_pos_amt = max(pos_amounts) if pos_amounts else 0.0
                if max_pos_amt < 100.0:
                    conflict_type = "odd_lot_or_sub50hkd_rounding"
                    detail_parts.append(f"zero vs small positive amount={max_pos_amt}")
                else:
                    conflict_type = "amount_conflict_zero_vs_positive"
                    detail_parts.append(
                        "amount_by_provider=" + ",".join(f"{p}:{by_provider[p].get('amount')}" for p in providers)
                    )
            elif has_pos_vol_zero_amt and (
                (board_lot > 0 and vol_max is not None and vol_max < board_lot)
                or (amt_max is not None and amt_max < 100.0)
            ):
                conflict_type = "odd_lot_or_sub50hkd_rounding"
                detail_parts.append(f"positive vol={vol_max} with amount rounded to 0")
            elif close_spread is not None and close_spread > price_rel_tol:
                conflict_type = "price_mismatch"
                detail_parts.append(
                    "close_by_provider=" + ",".join(f"{p}:{by_provider[p].get('close')}" for p in providers)
                )
            elif len(pos_amounts) >= 2 and max(pos_amounts) >= 500.0 and amount_spread is not None and amount_spread > amount_rel_tol:
                conflict_type = "amount_scale_mismatch"
                detail_parts.append(
                    "amount_by_provider=" + ",".join(f"{p}:{by_provider[p].get('amount')}" for p in providers)
                )
            elif any(_is_nominal_outside_hl(rec) for rec in by_provider.values()):
                conflict_type = "nominal_close_vs_trade_range"
                detail_parts.append("close outside executed [low, high]")
            elif vol_max == 0:
                conflict_type = "consistent_zero_trade"
            else:
                conflict_type = "consistent_active"

            audit_records.append(
                {
                    "stock_code": code,
                    "trade_date": tdate,
                    "adjustment_type": norm_adj,
                    "is_hkex_session": is_session,
                    "providers_present": ",".join(providers),
                    "provider_count": len(providers),
                    "official_suspended": official_suspended,
                    "close_min": min(closes) if closes else None,
                    "close_max": max(closes) if closes else None,
                    "close_rel_spread": close_spread,
                    "volume_min": vol_min,
                    "volume_max": vol_max,
                    "amount_min": amt_min,
                    "amount_max": amt_max,
                    "amount_rel_spread": amount_spread,
                    "conflict_type": conflict_type,
                    "conflict_detail": "; ".join(detail_parts) if detail_parts else None,
                }
            )

            if build_canonical:
                # Non-HKD, unknown, mixed-currency, or non-XHKG-session rows must never enter canonical bars.
                if currency_conflict or not is_session:
                    continue
                if official_suspended is True:
                    hk_obs = by_provider.get("hkex_daily_quotations") or {}
                    hk_obs_id = hk_obs.get("observation_id")
                    hk_ver_num = hk_obs.get("version_num")
                    canonical_records.append(
                        {
                            "stock_code": code,
                            "trade_date": tdate,
                            "adjustment_type": norm_adj,
                            "policy_version": norm_policy,
                            "currency": eff_ccy,
                            "open": None,
                            "high": None,
                            "low": None,
                            "close": None,
                            "volume": 0,
                            "amount": 0.0,
                            "turnover_rate": None,
                            "suspended": True,
                            "is_zero_trade": True,
                            "is_odd_lot_only": False,
                            "nominal_close_outside_hl": False,
                            "primary_provider": "hkex_daily_quotations",
                            "primary_observation_id": hk_obs_id,
                            "primary_version_num": None if hk_ver_num is None or pd.isna(hk_ver_num) else int(hk_ver_num),
                            "amount_provider": "hkex_daily_quotations",
                            "amount_observation_id": hk_obs_id,
                            "amount_version_num": None if hk_ver_num is None or pd.isna(hk_ver_num) else int(hk_ver_num),
                            "selection_reason": f"{norm_policy}:confirmed_suspended",
                        }
                    )
                    continue

                primary_name = None
                primary_row = None
                selection_reason = ""
                has_price_mismatch = close_spread is not None and close_spread > price_rel_tol
                if norm_policy == "policy_v2" and has_price_mismatch:
                    hk_rec = by_provider.get("hkex_daily_quotations")
                    tc_rec = by_provider.get("tencent_finance")
                    if hk_rec is not None and (_is_valid_ohlc_row(hk_rec) or _is_nominal_outside_hl(hk_rec)):
                        primary_name = "hkex_daily_quotations"
                        primary_row = hk_rec
                        selection_reason = f"{norm_policy}:hkex_official_complete_ohlc"
                    elif tc_rec is not None and _is_valid_ohlc_row(tc_rec):
                        primary_name = "tencent_finance"
                        primary_row = tc_rec
                        selection_reason = f"{norm_policy}:price_mismatch_prefer_tencent_finance"

                confirmed_nominal_vs_range = (
                    conflict_type == "nominal_close_vs_trade_range"
                    and len(providers) >= 2
                    and (close_spread is None or close_spread <= price_rel_tol)
                )
                if primary_row is None:
                    for candidate in _CANONICAL_PRIMARY_ORDER:
                        rec = by_provider.get(candidate)
                        if rec is None:
                            continue
                        if candidate == "hkex_daily_quotations":
                            if _is_valid_ohlc_row(rec):
                                primary_name = candidate
                                primary_row = rec
                                selection_reason = f"{norm_policy}:hkex_official_complete_ohlc"
                                break
                            if _is_nominal_outside_hl(rec):
                                primary_name = candidate
                                primary_row = rec
                                selection_reason = f"{norm_policy}:hkex_nominal_outside_hl"
                                break
                            if _is_hkex_nominal_only(rec, official):
                                primary_name = candidate
                                primary_row = rec
                                selection_reason = f"{norm_policy}:hkex_nominal_only"
                                break
                            continue
                        if _is_valid_ohlc_row(rec):
                            primary_name = candidate
                            primary_row = rec
                            selection_reason = f"{norm_policy}:priority_{candidate}"
                            break
                        if confirmed_nominal_vs_range and _is_nominal_outside_hl(rec):
                            primary_name = candidate
                            primary_row = rec
                            selection_reason = f"{norm_policy}:confirmed_nominal_vs_trade_range_{candidate}"
                            break

                if primary_row is None:
                    # Fail closed: quarantine rows where no provider passes strict OHLC validation
                    # (only official HKEX nominal rows or >=2-provider-confirmed nominal_close_vs_trade_range are excepted).
                    for candidate in providers:
                        rec = by_provider[candidate]
                        if candidate == "hkex_daily_quotations" and _is_nominal_outside_hl(rec):
                            primary_name = candidate
                            primary_row = rec
                            selection_reason = f"{norm_policy}:hkex_nominal_outside_hl"
                            break
                        if candidate == "hkex_daily_quotations" and _is_hkex_nominal_only(rec, official):
                            primary_name = candidate
                            primary_row = rec
                            selection_reason = f"{norm_policy}:hkex_nominal_only"
                            break
                        if _is_valid_ohlc_row(rec) or (confirmed_nominal_vs_range and _is_nominal_outside_hl(rec)):
                            primary_name = candidate
                            primary_row = rec
                            selection_reason = f"{norm_policy}:strict_fallback_{candidate}"
                            break

                if primary_row is None:
                    continue

                primary_obs_id = primary_row.get("observation_id")
                primary_ver_raw = primary_row.get("version_num")
                primary_ver_num = (
                    None if primary_ver_raw is None or pd.isna(primary_ver_raw) else int(primary_ver_raw)
                )

                sel_vol = (
                    int(round(float(primary_row["volume"])))
                    if primary_row.get("volume") is not None and not pd.isna(primary_row.get("volume"))
                    else None
                )
                sel_amt = _safe_float(primary_row.get("amount"))
                amt_provider = primary_name if sel_amt is not None else None
                amt_obs_id = primary_obs_id if sel_amt is not None else None
                amt_ver_num = primary_ver_num if sel_amt is not None else None
                needs_positive_upgrade = sel_vol is not None and sel_vol > 0 and sel_amt == 0.0
                if sel_amt is None or needs_positive_upgrade:
                    for candidate in _AMOUNT_PROVIDER_ORDER:
                        rec = by_provider.get(candidate)
                        if rec is None or candidate == primary_name:
                            continue
                        cand_amt = _safe_float(rec.get("amount"))
                        cand_vol = rec.get("volume")
                        vol_matches = sel_vol is None or (
                            cand_vol is not None
                            and not pd.isna(cand_vol)
                            and int(round(float(cand_vol))) == sel_vol
                        )
                        if cand_amt is None or not vol_matches:
                            continue
                        if needs_positive_upgrade and cand_amt <= 0.0:
                            continue
                        sel_amt = cand_amt
                        amt_provider = candidate
                        amt_obs_id = rec.get("observation_id")
                        cand_ver_raw = rec.get("version_num")
                        amt_ver_num = (
                            None if cand_ver_raw is None or pd.isna(cand_ver_raw) else int(cand_ver_raw)
                        )
                        suffix = "+amount_upgrade_from_" if needs_positive_upgrade else "+amount_from_"
                        selection_reason = f"{selection_reason}{suffix}{candidate}"
                        break

                sel_turnover = _safe_float(primary_row.get("turnover_rate"))
                if sel_turnover is None and "tencent_finance" in by_provider:
                    sel_turnover = _safe_float(by_provider["tencent_finance"].get("turnover_rate"))

                is_zero_trade = bool(
                    (sel_vol == 0) and (sel_amt is None or sel_amt == 0.0)
                )
                off_odd_num = _safe_float(official.get("odd_lot_volume")) if official is not None else None
                off_high_num = _safe_float(official.get("high")) if official is not None else None
                is_odd_lot_only = bool(
                    official is not None
                    and off_odd_num is not None
                    and off_odd_num > 0
                    and off_high_num is None
                ) or bool(
                    board_lot > 0
                    and sel_vol is not None
                    and 0 < sel_vol < board_lot
                )
                nominal_outside = _is_nominal_outside_hl(primary_row)

                canonical_records.append(
                    {
                        "stock_code": code,
                        "trade_date": tdate,
                        "adjustment_type": norm_adj,
                        "policy_version": norm_policy,
                        "currency": eff_ccy,
                        "open": _safe_float(primary_row.get("open")),
                        "high": _safe_float(primary_row.get("high")),
                        "low": _safe_float(primary_row.get("low")),
                        "close": _safe_float(primary_row.get("close")),
                        "volume": sel_vol,
                        "amount": sel_amt,
                        "turnover_rate": sel_turnover,
                        "suspended": official_suspended,
                        "is_zero_trade": is_zero_trade,
                        "is_odd_lot_only": is_odd_lot_only,
                        "nominal_close_outside_hl": nominal_outside,
                        "primary_provider": primary_name,
                        "primary_observation_id": primary_obs_id,
                        "primary_version_num": primary_ver_num,
                        "amount_provider": amt_provider,
                        "amount_observation_id": amt_obs_id,
                        "amount_version_num": amt_ver_num,
                        "selection_reason": selection_reason,
                    }
                )

        audit_df = pd.DataFrame(audit_records)
        store.save_cross_source_audit(audit_df)
        canonical_count = 0
        if build_canonical:
            canon_df = pd.DataFrame(canonical_records)
            scope_start = start_date or min_d
            scope_end = end_date or max_d
            canonical_count = store.save_canonical_bars(
                canon_df,
                sync_to_daily_bars=True,
                policy_version=norm_policy,
                purge_scope=(codes_present, scope_start, scope_end, norm_adj),
            )
            if requested_codes is not None:
                missing_codes = sorted(set(requested_codes) - set(codes_present))
                if missing_codes:
                    store.save_canonical_bars(
                        pd.DataFrame(),
                        sync_to_daily_bars=True,
                        policy_version=norm_policy,
                        purge_scope=(missing_codes, start_date, end_date, norm_adj),
                    )

    calendar_is_approx = not calendar.is_authoritative_range(min_d, max_d)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = "".join(
        ch if ch.isalnum() or ch in {"_", "-"} else "_"
        for ch in (report_tag or "latest")
    )
    conflicts_df = audit_df[
        ~audit_df["conflict_type"].isin(
            {"consistent_active", "consistent_zero_trade", "single_provider_only"}
        )
    ].copy()
    conflicts_csv = settings.reports_dir / f"cross_source_conflicts_{safe_tag}.csv"
    report_md = settings.reports_dir / f"cross_source_reconciliation_{safe_tag}.md"
    conflicts_df.to_csv(conflicts_csv, index=False)

    counts = audit_df["conflict_type"].value_counts().to_dict()
    provider_mix = (
        pbars.groupby("provider_name")
        .agg(rows=("trade_date", "count"), securities=("stock_code", "nunique"))
        .to_dict("index")
    )
    lines = [
        "# Cross-source HK daily bar reconciliation report",
        "",
        f"- Adjustment type: `{norm_adj}`",
        f"- Policy version: `{norm_policy}`",
        f"- Date range: `{min_d}` to `{max_d}`",
        f"- Calendar authoritative (`exchange_calendars:XHKG`): **{'no (approx Mon-Fri used outside horizon)' if calendar_is_approx else 'yes'}**",
        f"- Securities audited: **{len(codes_present):,}**",
        f"- Security-date rows audited: **{len(audit_df):,}**",
        f"- Non-HKD / unknown / mixed-currency rows excluded from canonical: **{skipped_non_hkd:,}**",
        f"- Non-XHKG-session rows excluded from canonical: **{skipped_non_session:,}**",
        f"- Canonical bars built (`{norm_policy}`): **{canonical_count:,}**",
        f"- Conflict detail CSV: `{conflicts_csv.name}` ({len(conflicts_df):,} rows)",
        "",
        "## Provider coverage",
        "",
        "| Provider | Rows | Securities |",
        "|---|---:|---:|",
    ]
    for pname, stats in sorted(provider_mix.items()):
        lines.append(f"| `{pname}` | {stats['rows']:,} | {stats['securities']:,} |")
    lines.extend([
        "",
        "## Reconciliation classification breakdown",
        "",
        "| Classification | Rows | Share |",
        "|---|---:|---:|",
    ])
    total_rows = len(audit_df)
    for ctype, cnt in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        share = cnt / total_rows if total_rows else 0.0
        lines.append(f"| `{ctype}` | {cnt:,} | {share:.2%} |")
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "rows_audited": int(len(audit_df)),
        "securities": int(len(codes_present)),
        "first_date": str(min_d),
        "last_date": str(max_d),
        "adjustment_type": norm_adj,
        "policy_version": norm_policy,
        "skipped_non_hkd": int(skipped_non_hkd),
        "skipped_non_session": int(skipped_non_session),
        "calendar_is_approximate": bool(calendar_is_approx),
        "conflict_counts": {k: int(v) for k, v in counts.items()},
        "canonical_rows": int(canonical_count),
        "report_path": str(report_md),
        "conflicts_path": str(conflicts_csv),
    }
