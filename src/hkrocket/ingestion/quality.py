from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from ..calendar import HKEXCalendar
from ..config import Settings
from ..normalization import OHLC_PRICE_TOLERANCE
from ..storage.duckdb_store import DuckDBStore, normalize_policy_version


def audit_bars(
    settings: Settings,
    sample_size: int = 50,
    source: str = "hk_auto",
    adjustment_type: str | None = None,
    stock_codes: list[str] | None = None,
    report_tag: str | None = None,
    policy_version: str | None = None,
) -> dict:
    adjustment_type = adjustment_type or getattr(settings, "adjustment", "") or "raw"
    norm_policy = normalize_policy_version(source, policy_version)
    tolerance = OHLC_PRICE_TOLERANCE
    invalid_condition = (
        "open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL "
        "OR open <= 0 OR high <= 0 OR low <= 0 OR close <= 0 "
        f"OR low > high + {tolerance} OR open < low - {tolerance} "
        f"OR open > high + {tolerance} OR close < low - {tolerance} "
        f"OR close > high + {tolerance}"
    )
    nominal_outside_condition = (
        "open > 0 AND high > 0 AND low > 0 AND close > 0 "
        f"AND low <= high + {tolerance} "
        f"AND open >= low - {tolerance} AND open <= high + {tolerance} "
        f"AND (close < low - {tolerance} OR close > high + {tolerance})"
    )
    where_clause = "source = ? AND adjustment_type = ? AND COALESCE(policy_version, '') = ?"
    params: list[object] = [source, adjustment_type, norm_policy]
    if stock_codes is not None:
        normalized_codes = sorted(set(stock_codes))
        if not normalized_codes:
            raise ValueError("stock_codes must not be empty when provided")
        placeholders = ", ".join("?" for _ in normalized_codes)
        where_clause += f" AND stock_code IN ({placeholders})"
        params.extend(normalized_codes)

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        summary = store.query_df(f"""
            WITH scoped AS (
                SELECT *,
                       LAG(close) OVER (
                           PARTITION BY stock_code ORDER BY trade_date
                       ) AS previous_close,
                       ABS(close - LAG(close) OVER (
                           PARTITION BY stock_code ORDER BY trade_date
                       )) <= {tolerance} AS is_stale_close
                FROM daily_bars WHERE {where_clause}
            )
            SELECT COUNT(*) AS rows,
                   COUNT(DISTINCT stock_code) AS securities,
                   COUNT(*) - COUNT(DISTINCT stock_code || '|' || CAST(trade_date AS VARCHAR)) AS duplicate_rows,
                   SUM(CASE WHEN amount IS NOT NULL THEN 1 ELSE 0 END) AS amount_rows,
                   SUM(CASE WHEN volume = 0 THEN 1 ELSE 0 END) AS zero_volume_rows,
                   SUM(CASE WHEN {invalid_condition} THEN 1 ELSE 0 END) AS invalid_ohlc_rows,
                   SUM(CASE WHEN {nominal_outside_condition} THEN 1 ELSE 0 END) AS nominal_close_outside_hl_rows,
                   SUM(CASE WHEN volume < 0 OR (amount IS NOT NULL AND amount < 0) THEN 1 ELSE 0 END) AS negative_activity_rows,
                   SUM(CASE WHEN volume = 0 AND amount = 0 THEN 1 ELSE 0 END) AS no_trade_day_rows,
                   SUM(CASE WHEN is_stale_close THEN 1 ELSE 0 END) AS stale_close_rows,
                   SUM(CASE WHEN volume = 0 AND amount = 0 AND is_stale_close THEN 1 ELSE 0 END) AS possible_price_fill_rows,
                   SUM(CASE WHEN volume > 0 AND amount = 0 THEN 1 ELSE 0 END) AS amount_suspect_zero_rows,
                   SUM(CASE WHEN volume = 0 AND amount > 0 THEN 1 ELSE 0 END) AS zero_vol_pos_amount_rows,
                   SUM(CASE WHEN volume > 0 AND amount IS NULL THEN 1 ELSE 0 END) AS pos_vol_null_amount_rows,
                   MIN(trade_date) AS first_date, MAX(trade_date) AS last_date
            FROM scoped
        """, params)
        per_security = store.query_df(f"""
            SELECT stock_code, COUNT(*) AS rows, MIN(trade_date) AS first_date,
                   MAX(trade_date) AS last_date,
                   SUM(CASE WHEN amount IS NOT NULL THEN 1 ELSE 0 END) AS amount_rows
            FROM daily_bars WHERE {where_clause}
            GROUP BY stock_code ORDER BY stock_code
        """, params)
        invalid_rows = store.query_df(f"""
            SELECT stock_code, trade_date, provider_used, open, high, low, close, volume, amount
            FROM daily_bars
            WHERE {where_clause} AND ({invalid_condition})
            ORDER BY stock_code, trade_date
        """, params)
        # Load full scoped series to compute TRUE unbroken run lengths and XHKG calendar gaps
        # BEFORE filtering down to flagged rows.
        all_rows = store.query_df(f"""
            SELECT stock_code, trade_date, provider_used, open, high, low, close,
                   volume, amount, turnover_rate
            FROM daily_bars WHERE {where_clause}
            ORDER BY stock_code, trade_date
        """, params)

        missing_exchange_sessions = 0
        non_session_rows = 0
        calendar_stale_close_rows = 0
        max_possible_fill_run_len = 0
        calendar_is_approximate = False

        if not all_rows.empty:
            all_rows["trade_date"] = pd.to_datetime(all_rows["trade_date"]).dt.date
            first_d = all_rows["trade_date"].min()
            last_d = all_rows["trade_date"].max()
            calendar = HKEXCalendar()
            calendar_is_approximate = not calendar.is_authoritative_range(first_d, last_d)
            cal_frame = calendar.build_calendar_frame(first_d, last_d)
            store.save_trading_calendar(cal_frame)
            session_index_map = dict(
                zip(cal_frame["trade_date"], cal_frame["session_index"])
            )
            session_set = set(session_index_map)

            all_rows["is_hkex_session"] = all_rows["trade_date"].isin(session_set)
            non_session_rows = int((~all_rows["is_hkex_session"]).sum())

            all_rows["previous_close"] = all_rows.groupby("stock_code", sort=False)["close"].shift(1)
            prev_dates = all_rows.groupby("stock_code", sort=False)["trade_date"].shift(1)

            def _session_gap(curr_d, prev_d):
                if curr_d is None or prev_d is None or pd.isna(prev_d):
                    return pd.NA
                if curr_d in session_index_map and prev_d in session_index_map:
                    return int(session_index_map[curr_d] - session_index_map[prev_d])
                return int(calendar.session_distance(prev_d, curr_d))

            all_rows["session_gap_from_prev"] = [
                _session_gap(c, p) for c, p in zip(all_rows["trade_date"], prev_dates)
            ]

            for _, grp in all_rows.groupby("stock_code", sort=False):
                s_min, s_max = grp["trade_date"].min(), grp["trade_date"].max()
                if s_min in session_index_map and s_max in session_index_map:
                    expected = session_index_map[s_max] - session_index_map[s_min] + 1
                    observed = int(grp["is_hkex_session"].sum())
                    missing_exchange_sessions += max(0, expected - observed)

            vol = pd.to_numeric(all_rows["volume"], errors="coerce")
            amt = pd.to_numeric(all_rows["amount"], errors="coerce")
            close = pd.to_numeric(all_rows["close"], errors="coerce")
            prev_close = pd.to_numeric(all_rows["previous_close"], errors="coerce")

            all_rows["no_trade_day"] = (vol == 0) & (amt == 0)
            all_rows["stale_close"] = (close - prev_close).abs() <= tolerance
            all_rows["possible_price_fill"] = all_rows["no_trade_day"] & all_rows["stale_close"]
            all_rows["amount_suspect_zero"] = (vol > 0) & (amt == 0)
            all_rows["zero_vol_pos_amount"] = (vol == 0) & (amt > 0)
            all_rows["pos_vol_null_amount"] = (vol > 0) & amt.isna()
            calendar_stale_close_rows = int(
                (all_rows["stale_close"] & (all_rows["session_gap_from_prev"] == 1)).sum()
            )

            # True contiguous run length over ALL rows (not post-filter rows).
            run_lens = pd.Series(0, index=all_rows.index, dtype="int64")
            for _, idx in all_rows.groupby("stock_code", sort=False).groups.items():
                flags = all_rows.loc[idx, "possible_price_fill"].to_numpy(dtype=bool)
                lengths = [0] * len(flags)
                pos = 0
                while pos < len(flags):
                    if not flags[pos]:
                        pos += 1
                        continue
                    end = pos
                    while end < len(flags) and flags[end]:
                        end += 1
                    run_length = end - pos
                    for k in range(pos, end):
                        lengths[k] = run_length
                    pos = end
                run_lens.loc[idx] = lengths
            all_rows["possible_fill_run_len"] = run_lens
            max_possible_fill_run_len = int(run_lens.max()) if not run_lens.empty else 0

            flag_mask = (
                all_rows["no_trade_day"]
                | all_rows["stale_close"]
                | all_rows["amount_suspect_zero"]
                | all_rows["zero_vol_pos_amount"]
                | all_rows["pos_vol_null_amount"]
            )
            flagged_rows = all_rows.loc[flag_mask].reset_index(drop=True)
        else:
            flagged_rows = pd.DataFrame(
                columns=[
                    "stock_code", "trade_date", "provider_used", "open", "high", "low",
                    "close", "volume", "amount", "turnover_rate", "is_hkex_session",
                    "session_gap_from_prev", "previous_close", "no_trade_day",
                    "stale_close", "possible_price_fill", "possible_fill_run_len",
                    "amount_suspect_zero", "zero_vol_pos_amount", "pos_vol_null_amount",
                ]
            )

        if sample_size and len(per_security) > sample_size:
            per_security = per_security.sample(sample_size, random_state=17).sort_values("stock_code")

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if stock_codes is not None:
        safe_tag = "".join(
            character if character.isalnum() or character in {"_", "-"} else "_"
            for character in (report_tag or "selected_codes")
        )
        coverage_path = settings.reports_dir / f"bar_coverage_{safe_tag}_{stamp}.csv"
        invalid_path = settings.reports_dir / f"invalid_ohlc_{safe_tag}.csv"
        flags_path = settings.reports_dir / f"bar_quality_flags_{safe_tag}.csv"
        report_path = settings.reports_dir / f"data_quality_{safe_tag}.md"
    else:
        coverage_path = settings.reports_dir / f"bar_coverage_{stamp}.csv"
        invalid_path = settings.reports_dir / "invalid_ohlc_latest.csv"
        flags_path = settings.reports_dir / "bar_quality_flags_latest.csv"
        report_path = settings.reports_dir / "data_quality_latest.md"
    per_security.to_csv(coverage_path, index=False)
    invalid_rows.to_csv(invalid_path, index=False)
    flagged_rows.to_csv(flags_path, index=False)
    row = summary.iloc[0].to_dict()
    for key in (
        "rows", "securities", "duplicate_rows", "amount_rows", "zero_volume_rows",
        "invalid_ohlc_rows", "nominal_close_outside_hl_rows", "negative_activity_rows",
        "no_trade_day_rows", "stale_close_rows", "possible_price_fill_rows",
        "amount_suspect_zero_rows", "zero_vol_pos_amount_rows", "pos_vol_null_amount_rows",
    ):
        if pd.isna(row.get(key)):
            row[key] = 0
    total = _safe_int(row.get("rows"))
    row["amount_coverage"] = _safe_int(row.get("amount_rows")) / total if total else 0.0
    row["missing_exchange_sessions"] = missing_exchange_sessions
    row["non_session_rows"] = non_session_rows
    row["calendar_stale_close_rows"] = calendar_stale_close_rows
    row["max_possible_fill_run_len"] = max_possible_fill_run_len
    row["calendar_is_approximate"] = calendar_is_approximate
    row["universe_mode"] = getattr(settings, "universe_mode", "current_survivors_backfill")
    row["adjustment_type"] = adjustment_type
    row["policy_version"] = norm_policy
    row["security_scope"] = (
        f"{len(set(stock_codes))} manifest securities ({report_tag or 'selected_codes'})"
        if stock_codes is not None
        else "all securities"
    )
    row["invalid_ohlc_detail"] = invalid_path.name
    row["quality_flags_detail"] = flags_path.name
    report_path.write_text(_format_report(row, per_security), encoding="utf-8")
    return row


def _safe_int(value: object) -> int:
    """Convert nullable aggregate values (including NaN) to an integer."""
    return 0 if value is None or pd.isna(value) else int(value)


def _format_report(summary: dict, per_security: pd.DataFrame) -> str:
    lines = [
        "# Daily bar data quality report", "",
        f"- Universe mode: [{summary['universe_mode']}]",
        f"- Adjustment type: [{summary['adjustment_type']}]",
        f"- Policy version: [{summary.get('policy_version') or '(non-canonical)'}]",
        f"- Security scope: [{summary.get('security_scope', 'all securities')}]",
        f"- Securities: {_safe_int(summary.get('securities')):,}",
        f"- Rows: {_safe_int(summary.get('rows')):,}",
        f"- Date range: {summary.get('first_date')} to {summary.get('last_date')}",
        f"- Amount coverage: {summary.get('amount_coverage', 0):.2%}",
        f"- Duplicate rows: {_safe_int(summary.get('duplicate_rows')):,}",
        f"- Invalid OHLC rows: {_safe_int(summary.get('invalid_ohlc_rows')):,}",
        f"- Nominal close outside [low, high] rows: {_safe_int(summary.get('nominal_close_outside_hl_rows')):,}",
        f"- OHLC floating-point tolerance: {OHLC_PRICE_TOLERANCE:g}",
        f"- Invalid OHLC detail: {summary.get('invalid_ohlc_detail', 'invalid_ohlc_latest.csv')} ({_safe_int(summary.get('invalid_ohlc_rows')):,} rows)",
        f"- Negative activity rows: {_safe_int(summary.get('negative_activity_rows')):,}",
        f"- Zero-volume rows: {_safe_int(summary.get('zero_volume_rows')):,}",
        "", "## HKEX calendar & run-length diagnostics (XHKG)", "",
        f"- Calendar authoritative (`exchange_calendars:XHKG`): {'no (approx Mon-Fri used outside horizon)' if summary.get('calendar_is_approximate') else 'yes'}",
        f"- Missing exchange sessions inside per-security span: {_safe_int(summary.get('missing_exchange_sessions')):,}",
        f"- Non-session rows (outside XHKG calendar): {_safe_int(summary.get('non_session_rows')):,}",
        f"- Adjacent-session stale closes (gap = 1 XHKG session): {_safe_int(summary.get('calendar_stale_close_rows')):,}",
        f"- Max unbroken possible-fill run length: {_safe_int(summary.get('max_possible_fill_run_len')):,}",
        "", "## Activity and price-staleness flags", "",
        f"- No-trade candidates (volume = 0 and amount = 0): {_safe_int(summary.get('no_trade_day_rows')):,}",
        f"- Stale closes (close equals previous observed close): {_safe_int(summary.get('stale_close_rows')):,}",
        f"- Possible price-fill candidates (no-trade + unchanged close): {_safe_int(summary.get('possible_price_fill_rows')):,}",
        f"- Suspect zero amounts (volume > 0 and amount = 0): {_safe_int(summary.get('amount_suspect_zero_rows')):,}",
        f"- Zero volume / positive amount rows: {_safe_int(summary.get('zero_vol_pos_amount_rows')):,}",
        f"- Positive volume / NULL amount rows: {_safe_int(summary.get('pos_vol_null_amount_rows')):,}",
        f"- Flag detail CSV: {summary.get('quality_flags_detail', 'bar_quality_flags_latest.csv')}",
        "", "## Interpretation", "",
        "Flags are diagnostic candidates, not automatic corrections. Raw OHLCV and amount values are preserved; no rows are deleted and amount is never synthesized from close × volume.",
        "The previous close is the prior observed row for that security in this source/adjustment scope, not necessarily the prior HKEX exchange session. An unchanged close therefore does not prove provider forward-filling or a suspension.",
        "Run lengths in bar_quality_flags CSV are computed over the complete per-security series BEFORE filtering flagged rows, preventing artificial concatenation across active trading days.",
        "Zero amount with positive volume may reflect odd-lot trades rounding to 0.00 in 2-decimal HKD 10k feeds (e.g. < 50 HKD); verify against HKEX official quotations or exact-HKD feeds before correction.",
        "This report covers ingested provider data. The default universe is a current listing snapshot backfilled historically and is survivor-biased, not a point-in-time universe.",
        "", f"Sampled securities in coverage CSV: {len(per_security)}.",
    ]
    return "\n".join(lines) + "\n"
