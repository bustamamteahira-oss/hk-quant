from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from ..config import Settings
from ..normalization import OHLC_PRICE_TOLERANCE
from ..storage.duckdb_store import DuckDBStore


def audit_bars(
    settings: Settings,
    sample_size: int = 50,
    source: str = "akshare_eastmoney",
    adjustment_type: str | None = None,
    stock_codes: list[str] | None = None,
    report_tag: str | None = None,
) -> dict:
    adjustment_type = adjustment_type or settings.adjustment or "raw"
    tolerance = OHLC_PRICE_TOLERANCE
    invalid_condition = (
        f"low > high + {tolerance} OR open < low - {tolerance} "
        f"OR open > high + {tolerance} OR close < low - {tolerance} "
        f"OR close > high + {tolerance}"
    )
    where_clause = "source = ? AND adjustment_type = ?"
    params: list[object] = [source, adjustment_type]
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
                SELECT *, LAG(close) OVER (
                    PARTITION BY stock_code ORDER BY trade_date
                ) AS previous_close
                FROM daily_bars WHERE {where_clause}
            )
            SELECT COUNT(*) AS rows, COUNT(DISTINCT stock_code) AS securities,
                   COUNT(*) - COUNT(DISTINCT stock_code || '|' || CAST(trade_date AS VARCHAR)) AS duplicate_rows,
                   SUM(CASE WHEN amount IS NOT NULL THEN 1 ELSE 0 END) AS amount_rows,
                   SUM(CASE WHEN volume = 0 THEN 1 ELSE 0 END) AS zero_volume_rows,
                   SUM(CASE WHEN {invalid_condition} THEN 1 ELSE 0 END) AS invalid_ohlc_rows,
                   SUM(CASE WHEN volume < 0 OR (amount IS NOT NULL AND amount < 0) THEN 1 ELSE 0 END) AS negative_activity_rows,
                   SUM(CASE WHEN volume = 0 AND amount = 0 THEN 1 ELSE 0 END) AS no_trade_day_rows,
                   SUM(CASE WHEN close = previous_close THEN 1 ELSE 0 END) AS stale_close_rows,
                   SUM(CASE WHEN volume = 0 AND amount = 0 AND close = previous_close THEN 1 ELSE 0 END) AS possible_price_fill_rows,
                   SUM(CASE WHEN volume > 0 AND amount = 0 THEN 1 ELSE 0 END) AS amount_suspect_zero_rows,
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
        flagged_rows = store.query_df(f"""
            WITH scoped AS (
                SELECT stock_code, trade_date, provider_used, open, high, low, close,
                       volume, amount, turnover_rate,
                       LAG(close) OVER (
                           PARTITION BY stock_code ORDER BY trade_date
                       ) AS previous_close
                FROM daily_bars WHERE {where_clause}
            )
            SELECT *,
                   (volume = 0 AND amount = 0) AS no_trade_day,
                   (close = previous_close) AS stale_close,
                   (volume = 0 AND amount = 0 AND close = previous_close) AS possible_price_fill,
                   (volume > 0 AND amount = 0) AS amount_suspect_zero
            FROM scoped
            WHERE (volume = 0 AND amount = 0)
               OR (close = previous_close)
               OR (volume > 0 AND amount = 0)
            ORDER BY stock_code, trade_date
        """, params)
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
        "invalid_ohlc_rows", "negative_activity_rows", "no_trade_day_rows",
        "stale_close_rows", "possible_price_fill_rows", "amount_suspect_zero_rows",
    ):
        if pd.isna(row.get(key)):
            row[key] = 0
    total = _safe_int(row.get("rows"))
    row["amount_coverage"] = _safe_int(row.get("amount_rows")) / total if total else 0.0
    row["universe_mode"] = settings.universe_mode
    row["adjustment_type"] = adjustment_type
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
        f"- Security scope: [{summary.get('security_scope', 'all securities')}]",
        f"- Securities: {_safe_int(summary.get('securities')):,}",
        f"- Rows: {_safe_int(summary.get('rows')):,}",
        f"- Date range: {summary.get('first_date')} to {summary.get('last_date')}",
        f"- Amount coverage: {summary.get('amount_coverage', 0):.2%}",
        f"- Duplicate rows: {_safe_int(summary.get('duplicate_rows')):,}",
        f"- Invalid OHLC rows: {_safe_int(summary.get('invalid_ohlc_rows')):,}",
        f"- OHLC floating-point tolerance: {OHLC_PRICE_TOLERANCE:g}",
        f"- Invalid OHLC detail: {summary.get('invalid_ohlc_detail', 'invalid_ohlc_latest.csv')} ({_safe_int(summary.get('invalid_ohlc_rows')):,} rows)",
        f"- Negative activity rows: {_safe_int(summary.get('negative_activity_rows')):,}",
        f"- Zero-volume rows: {_safe_int(summary.get('zero_volume_rows')):,}",
        "", "## Activity and price-staleness flags", "",
        f"- No-trade candidates (volume = 0 and amount = 0): {_safe_int(summary.get('no_trade_day_rows')):,}",
        f"- Stale closes (close equals previous observed close): {_safe_int(summary.get('stale_close_rows')):,}",
        f"- Possible price-fill candidates (no-trade + unchanged close): {_safe_int(summary.get('possible_price_fill_rows')):,}",
        f"- Suspect zero amounts (volume > 0 and amount = 0): {_safe_int(summary.get('amount_suspect_zero_rows')):,}",
        f"- Flag detail CSV: {summary.get('quality_flags_detail', 'bar_quality_flags_latest.csv')}",
        "", "## Interpretation", "",
        "Flags are diagnostic candidates, not automatic corrections. Raw OHLCV and amount values are preserved; no rows are deleted and amount is never synthesized from close × volume.",
        "The previous close is the prior observed row for that security in this source/adjustment scope, not the prior HKEX exchange session. An unchanged close therefore does not prove provider forward-filling or a suspension.",
        "Zero amount with positive volume may reflect source precision/rounding or vendor handling of very small turnover; verify against raw provider payloads before correction.",
        "This report covers ingested provider data. The default universe is a current listing snapshot backfilled historically and is survivor-biased, not a point-in-time universe.",
        "", f"Sampled securities in coverage CSV: {len(per_security)}.",
    ]
    return "\n".join(lines) + "\n"
