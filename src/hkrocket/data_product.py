from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import Settings
from .normalization import (
    classify_instrument,
    is_public_float_shortfall_name,
    is_secondary_listing_name,
)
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


def _resolve_bundle_dir(output_dir: str | Path, version: str) -> tuple[Path, str]:
    raw_ver = (version or "").strip()
    if raw_ver in {"", ".", ".."}:
        raise ValueError(f"Invalid data product version tag: {version!r}")
    safe_ver = "".join(ch if ch.isalnum() or ch in {".", "_", "-"} else "_" for ch in raw_ver)
    if safe_ver in {"", ".", ".."} or safe_ver.strip("._-") == "":
        raise ValueError(f"Invalid data product version tag: {version!r}")
    root = Path(output_dir).resolve()
    bundle_dir = (root / safe_ver).resolve()
    if bundle_dir.parent != root or bundle_dir == root:
        raise ValueError(f"Version path escapes output_dir: {version!r}")
    return bundle_dir, safe_ver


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
    - Overwrites stage into a fresh sibling temp directory and swap into place via sibling
      renames (with rollback from ``.backup.<pid>`` on failure) so stale optional files
      (e.g. an older ``tr_verified_coverage.parquet``) can never linger.
    """
    norm_policy = (policy_version or "policy_v2").strip() or "policy_v2"
    export_ts = datetime.now(timezone.utc)
    ver_tag = version if version is not None else export_ts.strftime("v%Y%m%d")
    bundle_dir, safe_ver = _resolve_bundle_dir(output_dir, ver_tag)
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

    staging_dir = bundle_dir.parent / f".{safe_ver}.staging.{os.getpid()}"
    backup_dir = bundle_dir.parent / f".{safe_ver}.backup.{os.getpid()}"
    tables: dict[str, dict] = {}
    try:
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            conn = store.conn
            # Fail-closed validation before creating staging or touching bundle_dir.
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

            if ordinary_only:
                sec_check = store.query_df(
                    """
                    SELECT stock_code, name, board, security_category, currency, instrument_type
                    FROM security_master
                    WHERE instrument_type IN ('ordinary', 'ordinary_candidate')
                    ORDER BY stock_code
                    """
                )
                bad_ord = []
                for sr in sec_check.itertuples(index=False):
                    rc = classify_instrument(
                        str(sr.name or ""),
                        str(sr.stock_code),
                        None if pd.isna(sr.security_category) else str(sr.security_category),
                        board=None if pd.isna(sr.board) else str(sr.board),
                        currency=None if pd.isna(sr.currency) else str(sr.currency),
                    )
                    if rc in {"depositary_receipt", "stapled_security"}:
                        bad_ord.append(f"{sr.stock_code}({sr.name})->{rc}")
                if bad_ord:
                    raise ValueError(
                        "Refusing ordinary_only export: stale security_master contains non-ordinary "
                        f"DR/SS securities {bad_ord[:10]}. Run 'hkrocket reclassify-securities' first."
                    )

            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            staging_dir.mkdir(parents=True, exist_ok=True)

            sec_filter = (
                "WHERE instrument_type IN ('ordinary', 'ordinary_candidate')"
                if ordinary_only
                else ""
            )
            sec_raw = store.query_df(
                f"""
                SELECT stock_code, name, board, instrument_type, security_category,
                       board_lot, isin, currency, first_seen, last_seen, source,
                       is_secondary_listing, public_float_shortfall_current
                FROM security_master {sec_filter}
                ORDER BY stock_code
                """
            )
            sec_raw["is_secondary_listing"] = [
                bool(cur) if pd.notna(cur) else is_secondary_listing_name(nm)
                for cur, nm in zip(sec_raw["is_secondary_listing"], sec_raw["name"])
            ]
            sec_raw["public_float_shortfall_current"] = [
                bool(cur) if pd.notna(cur) else is_public_float_shortfall_name(nm)
                for cur, nm in zip(sec_raw["public_float_shortfall_current"], sec_raw["name"])
            ]
            sec_dest = staging_dir / "securities.parquet"
            sec_raw.to_parquet(sec_dest, index=False, compression="zstd")
            tables["securities"] = {
                "file": sec_dest.name,
                "row_count": int(len(sec_raw)),
                "size_bytes": int(sec_dest.stat().st_size),
                "sha256": _sha256_file(sec_dest),
                "columns": [{"name": str(c), "type": str(t)} for c, t in sec_raw.dtypes.items()],
            }
            tables["trading_calendar"] = _copy_query_to_parquet(
                conn,
                """
                SELECT exchange, trade_date, session_index, prev_trade_date, next_trade_date,
                       calendar_source, COALESCE(is_approximate, FALSE) AS is_approximate
                FROM trading_calendar
                ORDER BY exchange, trade_date
                """,
                staging_dir / "trading_calendar.parquet",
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
                staging_dir / "daily_bars_raw.parquet",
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
                    staging_dir / "daily_bars_tr_verified.parquet",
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
                staging_dir / "corporate_actions.parquet",
            )

        audit_csv_path = (
            Path(tr_audit_csv)
            if tr_audit_csv is not None
            else settings.reports_dir / f"tr_verified_adjustment_{norm_policy}.csv"
        )
        if audit_csv_path.exists():
            audit_df = pd.read_csv(audit_csv_path, dtype={"stock_code": str})
            cov_dest = staging_dir / "tr_verified_coverage.parquet"
            audit_df.to_parquet(cov_dest, index=False, compression="zstd")
            tables["tr_verified_coverage"] = {
                "file": cov_dest.name,
                "row_count": int(len(audit_df)),
                "size_bytes": int(cov_dest.stat().st_size),
                "sha256": _sha256_file(cov_dest),
                "columns": [{"name": str(c), "type": str(t)} for c, t in audit_df.dtypes.items()],
            }

        has_tr = "daily_bars_tr_verified" in tables
        manifest = {
            "product_name": "hk_market_data",
            "schema_version": DATA_PRODUCT_SCHEMA_VERSION,
            "dataset_version": safe_ver,
            "exported_at_utc": export_ts.isoformat(),
            "policy_version": norm_policy,
            "ordinary_only": bool(ordinary_only),
            "universe_mode": getattr(settings, "universe_mode", "current_survivors_backfill"),
            "delisting_status_available": False,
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
                "Default universe is current_survivors_backfill (delisting dates/status not yet included).",
                "HKEX official quotation HTML archive covers only the locally archived rolling window.",
                "Yahoo Finance was rate-limited (HTTP 429) in cloud environments.",
                "Deep-discount rights issues (e.g. 01536 1-for-3) assume subscription in total-return qfq factors.",
            ],
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        tr_line = (
            f"- Verified total-return bars (`tr_verified`): **{tr_n:,}** rows / **{tr_secs:,}** securities"
            if has_tr
            else "- Verified total-return bars (`tr_verified`): **not included** in this bundle (`--allow-missing-tr`)."
        )
        duckdb_table = "daily_bars_tr_verified.parquet" if has_tr else "daily_bars_raw.parquet"
        pandas_lines = [
            "raw = pd.read_parquet('daily_bars_raw.parquet')",
        ]
        if has_tr:
            pandas_lines.append("adj = pd.read_parquet('daily_bars_tr_verified.parquet')")
        pandas_lines.extend([
            "cal = pd.read_parquet('trading_calendar.parquet')",
            "sec = pd.read_parquet('securities.parquet')",
        ])
        usage_lines = (
            [
                "- Use `daily_bars_tr_verified.parquet` for return, momentum, MFE/MAE, and surge labeling.",
                "- Use `daily_bars_raw.parquet` for absolute prices, board-lot cost, and liquidity filters.",
                "- `volume` and `amount` are kept unadjusted (`raw`) in both tables.",
            ]
            if has_tr
            else [
                "- This bundle contains **raw unadjusted bars only** (`daily_bars_raw.parquet`).",
                "- Use `daily_bars_raw.parquet` for absolute prices, board-lot cost, and liquidity filters; generate `tr_verified` before return/surge modeling.",
            ]
        )
        readme_lines = [
            f"# HK Market Data Product (`{safe_ver}`)",
            "",
            f"- Schema version: `{DATA_PRODUCT_SCHEMA_VERSION}`",
            f"- Policy version: `{norm_policy}`",
            f"- Ordinary only: `{ordinary_only}`",
            f"- Raw bars: **{raw_n:,}** rows / **{raw_secs:,}** securities (`{raw_min}` ~ `{raw_max}`)",
            tr_line,
            "- Format: ZSTD-compressed Apache Parquet + `manifest.json` (SHA-256 checksums for every table)",
            "",
            "## Quickstart",
            "",
            "```python",
            "import duckdb",
            f"bars = duckdb.query(\"SELECT * FROM '{bundle_dir.name}/{duckdb_table}' LIMIT 10\").df()",
            "```",
            "",
            "```python",
            "import pandas as pd",
            *pandas_lines,
            "```",
            "",
            "## Important Usage Rules",
            "",
            *usage_lines,
            "- `securities.parquet` currently covers active listed securities only (`delisting_status_available: false`).",
            "- See `manifest.json` for SHA-256 hashes, guarantees, and known evidence boundaries (including survivorship bias).",
        ]
        (staging_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

        # Swap staging into bundle_dir cleanly so overwrites leave no orphaned optional files.
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        had_existing = bundle_dir.exists()
        if had_existing:
            bundle_dir.rename(backup_dir)
        try:
            staging_dir.rename(bundle_dir)
        except Exception:
            if had_existing and backup_dir.exists() and not bundle_dir.exists():
                backup_dir.rename(bundle_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    manifest_path = bundle_dir / "manifest.json"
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
