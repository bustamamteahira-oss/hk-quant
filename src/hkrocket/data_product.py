from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import Settings
from .storage.duckdb_store import DuckDBStore

LOG = logging.getLogger(__name__)

DATA_PRODUCT_SCHEMA_VERSION = "1.0.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _copy_query_to_parquet(conn, query: str, dest: Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(".parquet.tmp")
    if tmp_dest.exists():
        tmp_dest.unlink()
    conn.execute(
        f"COPY ({query}) TO {_sql_quote(str(tmp_dest))} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    tmp_dest.replace(dest)
    meta = conn.execute(
        f"SELECT COUNT(*) AS n FROM read_parquet({_sql_quote(str(dest))})"
    ).fetchall()
    row_count = int(meta[0][0]) if meta else 0
    col_info = conn.execute(
        f"DESCRIBE SELECT * FROM read_parquet({_sql_quote(str(dest))})"
    ).fetchall()
    columns = [{"name": str(r[0]), "type": str(r[1])} for r in col_info]
    return {
        "file": dest.name,
        "row_count": row_count,
        "size_bytes": int(dest.stat().st_size),
        "sha256": _sha256_file(dest),
        "columns": columns,
    }


def export_data_product(
    settings: Settings,
    *,
    output_dir: str | Path = "dist/hk_market_data",
    version: str | None = None,
    policy_version: str = "policy_v2",
    require_tr_verified: bool = True,
    ordinary_only: bool = True,
    tr_audit_csv: str | Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Export a versioned, read-only HK daily market data product as ZSTD Parquet + manifest.

    Designed so downstream projects can consume clean HK equity bars, XHKG calendar,
    corporate actions, and verified multiplicative total-return bars via DuckDB, Pandas,
    or Polars without touching ``hkrocket`` internals or holding a DuckDB write lock.

    Data contract notes (v1.0.0):
    - ``daily_bars_raw.parquet`` holds unadjusted HKD OHLCV + exact HKD ``amount`` (use for
      absolute price, board-lot cost, and liquidity filtering).
    - ``daily_bars_tr_verified.parquet`` holds pure-multiplicative Sina ``qfq`` OHLC with
      **unadjusted ``raw`` ``volume`` and ``amount``** (never uses additive ``hfq``).
    - No trading costs or fee deductions are baked into any exported table.
    """
    norm_policy = (policy_version or "policy_v2").strip() or "policy_v2"
    export_ts = datetime.now(timezone.utc)
    ver_tag = (version or export_ts.strftime("v%Y%m%d")).strip()
    safe_ver = "".join(ch if ch.isalnum() or ch in {".", "_", "-"} else "_" for ch in ver_tag)
    if not safe_ver:
        raise ValueError("version must contain at least one valid filename character")

    bundle_dir = Path(output_dir) / safe_ver
    if bundle_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Data product version directory already exists: {bundle_dir} "
            "(pass --overwrite to replace or choose a new --version)"
        )

    scope_join = (
        "JOIN security_master sm ON b.stock_code = sm.stock_code "
        "AND sm.instrument_type IN ('ordinary', 'ordinary_candidate') "
        if ordinary_only
        else ""
    )

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        conn = store.conn
        # Fail-closed validation before creating bundle_dir or writing any artifact.
        raw_stats = conn.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT b.stock_code), MIN(b.trade_date), MAX(b.trade_date),
                   SUM(CASE WHEN UPPER(COALESCE(b.currency, '')) != 'HKD' THEN 1 ELSE 0 END)
            FROM daily_bars b {scope_join}
            WHERE b.source = 'canonical' AND b.adjustment_type = 'raw'
              AND COALESCE(b.policy_version, '') = ?
            """,
            [norm_policy],
        ).fetchall()[0]
        raw_n, raw_secs, raw_min, raw_max, raw_non_hkd = (
            int(raw_stats[0] or 0),
            int(raw_stats[1] or 0),
            raw_stats[2],
            raw_stats[3],
            int(raw_stats[4] or 0),
        )
        if raw_n == 0:
            raise ValueError(
                f"No canonical/raw bars found for policy_version={norm_policy!r} "
                f"(ordinary_only={ordinary_only}); aborting export."
            )
        if raw_non_hkd > 0:
            raise ValueError(
                f"Refusing export: found {raw_non_hkd} non-HKD/unknown currency rows in canonical/raw."
            )

        tr_stats = conn.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT b.stock_code), MIN(b.trade_date), MAX(b.trade_date),
                   SUM(CASE WHEN UPPER(COALESCE(b.currency, '')) != 'HKD' THEN 1 ELSE 0 END)
            FROM daily_bars b {scope_join}
            WHERE b.source = 'canonical' AND b.adjustment_type = 'tr_verified'
              AND COALESCE(b.policy_version, '') = ?
            """,
            [norm_policy],
        ).fetchall()[0]
        tr_n, tr_secs, tr_min, tr_max, tr_non_hkd = (
            int(tr_stats[0] or 0),
            int(tr_stats[1] or 0),
            tr_stats[2],
            tr_stats[3],
            int(tr_stats[4] or 0),
        )
        if require_tr_verified and tr_n == 0:
            raise ValueError(
                f"No canonical/tr_verified bars found for policy_version={norm_policy!r}; "
                "run build-adjusted-bars first or pass require_tr_verified=False."
            )
        if tr_non_hkd > 0:
            raise ValueError(
                f"Refusing export: found {tr_non_hkd} non-HKD/unknown currency rows in canonical/tr_verified."
            )

        approx_cal = int(
            conn.execute(
                "SELECT COUNT(*) FROM trading_calendar WHERE COALESCE(is_approximate, FALSE) = TRUE"
            ).fetchall()[0][0]
            or 0
        )

        bundle_dir.mkdir(parents=True, exist_ok=True)
        tables: dict[str, dict] = {}
        sec_filter = (
            "WHERE instrument_type IN ('ordinary', 'ordinary_candidate')"
            if ordinary_only
            else ""
        )
        tables["securities"] = _copy_query_to_parquet(
            conn,
            f"""
            SELECT stock_code, name, board, instrument_type, security_category,
                   board_lot, isin, currency, first_seen, last_seen, source
            FROM security_master {sec_filter}
            ORDER BY stock_code
            """,
            bundle_dir / "securities.parquet",
        )
        tables["trading_calendar"] = _copy_query_to_parquet(
            conn,
            """
            SELECT exchange, trade_date, session_index, prev_trade_date, next_trade_date,
                   calendar_source, COALESCE(is_approximate, FALSE) AS is_approximate
            FROM trading_calendar
            ORDER BY exchange, trade_date
            """,
            bundle_dir / "trading_calendar.parquet",
        )
        policy_lit = _sql_quote(norm_policy)
        tables["daily_bars_raw"] = _copy_query_to_parquet(
            conn,
            f"""
            SELECT b.stock_code, b.trade_date, b.open, b.high, b.low, b.close,
                   b.volume, b.amount, b.turnover_rate, b.currency, b.provider_used,
                   b.policy_version
            FROM daily_bars b {scope_join}
            WHERE b.source = 'canonical' AND b.adjustment_type = 'raw'
              AND COALESCE(b.policy_version, '') = {policy_lit}
            ORDER BY b.stock_code, b.trade_date
            """,
            bundle_dir / "daily_bars_raw.parquet",
        )
        if tr_n > 0:
            tables["daily_bars_tr_verified"] = _copy_query_to_parquet(
                conn,
                f"""
                SELECT b.stock_code, b.trade_date, b.open, b.high, b.low, b.close,
                       b.volume, b.amount, b.turnover_rate, b.currency, b.provider_used,
                       b.policy_version
                FROM daily_bars b {scope_join}
                WHERE b.source = 'canonical' AND b.adjustment_type = 'tr_verified'
                  AND COALESCE(b.policy_version, '') = {policy_lit}
                ORDER BY b.stock_code, b.trade_date
                """,
                bundle_dir / "daily_bars_tr_verified.parquet",
            )
        ca_scope = (
            "WHERE stock_code IN (SELECT stock_code FROM security_master "
            "WHERE instrument_type IN ('ordinary', 'ordinary_candidate'))"
            if ordinary_only
            else ""
        )
        tables["corporate_actions"] = _copy_query_to_parquet(
            conn,
            f"""
            SELECT provider_name, stock_code, ex_date, action_type,
                   split_ratio, cash_dividend, raw_factor, description
            FROM corporate_action_events {ca_scope}
            ORDER BY stock_code, ex_date, provider_name, action_type
            """,
            bundle_dir / "corporate_actions.parquet",
        )

    audit_csv_path = (
        Path(tr_audit_csv)
        if tr_audit_csv is not None
        else settings.reports_dir / f"tr_verified_adjustment_{norm_policy}.csv"
    )
    if audit_csv_path.exists():
        audit_df = pd.read_csv(audit_csv_path, dtype={"stock_code": str})
        cov_dest = bundle_dir / "tr_verified_coverage.parquet"
        audit_df.to_parquet(cov_dest, index=False, compression="zstd")
        tables["tr_verified_coverage"] = {
            "file": cov_dest.name,
            "row_count": int(len(audit_df)),
            "size_bytes": int(cov_dest.stat().st_size),
            "sha256": _sha256_file(cov_dest),
            "columns": [{"name": str(c), "type": str(t)} for c, t in audit_df.dtypes.items()],
        }

    manifest = {
        "product_name": "hk_market_data",
        "schema_version": DATA_PRODUCT_SCHEMA_VERSION,
        "dataset_version": safe_ver,
        "exported_at_utc": export_ts.isoformat(),
        "policy_version": norm_policy,
        "ordinary_only": bool(ordinary_only),
        "universe_mode": getattr(settings, "universe_mode", "current_survivors_backfill"),
        "date_range_raw": {
            "min": raw_min.isoformat() if raw_min is not None else None,
            "max": raw_max.isoformat() if raw_max is not None else None,
            "securities": raw_secs,
            "rows": raw_n,
        },
        "date_range_tr_verified": {
            "min": tr_min.isoformat() if tr_min is not None else None,
            "max": tr_max.isoformat() if tr_max is not None else None,
            "securities": tr_secs,
            "rows": tr_n,
        },
        "trading_calendar_approximate_rows": approx_cal,
        "tables": tables,
        "guarantees": [
            "All canonical daily bars are strictly HKD currency and XHKG exchange sessions.",
            "daily_bars_tr_verified uses pure-multiplicative Sina qfq factors only; additive hfq is excluded.",
            "volume and amount remain unadjusted raw values in daily_bars_tr_verified.",
            "No trading costs, taxes, or slippage are applied to any exported table.",
            "Raw provider observations are never overwritten or synthesized (no close * volume amount fills).",
        ],
        "evidence_boundaries": [
            "Default universe is current_survivors_backfill (delisted equities not yet included).",
            "HKEX official quotation HTML archive covers only the locally archived rolling window.",
            "Yahoo Finance was rate-limited (HTTP 429) in cloud environments.",
            "Deep-discount rights issues (e.g. 01536 1-for-3) assume subscription in total-return qfq factors.",
        ],
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    readme_lines = [
        f"# HK Market Data Product (`{safe_ver}`)",
        "",
        f"- Schema version: `{DATA_PRODUCT_SCHEMA_VERSION}`",
        f"- Policy version: `{norm_policy}`",
        f"- Ordinary only: `{ordinary_only}`",
        f"- Raw bars: **{raw_n:,}** rows / **{raw_secs:,}** securities (`{raw_min}` ~ `{raw_max}`)",
        f"- Verified total-return bars (`tr_verified`): **{tr_n:,}** rows / **{tr_secs:,}** securities",
        "- Format: ZSTD-compressed Apache Parquet + `manifest.json` (SHA-256 checksums for every table)",
        "",
        "## Quickstart",
        "",
        "```python",
        "import duckdb",
        f"bars = duckdb.query(\"SELECT * FROM '{bundle_dir.name}/daily_bars_tr_verified.parquet' LIMIT 10\").df()",
        "```",
        "",
        "```python",
        "import pandas as pd",
        "raw = pd.read_parquet('daily_bars_raw.parquet')",
        "adj = pd.read_parquet('daily_bars_tr_verified.parquet')",
        "cal = pd.read_parquet('trading_calendar.parquet')",
        "sec = pd.read_parquet('securities.parquet')",
        "```",
        "",
        "## Important Usage Rules",
        "",
        "- Use `daily_bars_tr_verified.parquet` for return, momentum, MFE/MAE, and surge labeling.",
        "- Use `daily_bars_raw.parquet` for absolute prices, board-lot cost, and liquidity filters.",
        "- `volume` and `amount` are kept unadjusted (`raw`) in both tables.",
        "- See `manifest.json` for SHA-256 hashes, guarantees, and known evidence boundaries (including survivorship bias).",
    ]
    (bundle_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    summary = {
        "bundle_dir": str(bundle_dir),
        "manifest_path": str(manifest_path),
        "dataset_version": safe_ver,
        "schema_version": DATA_PRODUCT_SCHEMA_VERSION,
        "policy_version": norm_policy,
        "raw_rows": raw_n,
        "tr_verified_rows": tr_n,
        "tables": {k: v["row_count"] for k, v in tables.items()},
    }
    LOG.info("Exported HK market data product: %s", summary)
    return summary
