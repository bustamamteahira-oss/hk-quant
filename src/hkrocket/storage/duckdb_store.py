from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from ..normalization import (
    classify_instrument,
    is_hkd_currency,
    is_public_float_shortfall_name,
    is_secondary_listing_name,
)


def _sha256_file(path_str: Any, cache: dict[str, str | None]) -> str | None:
    if path_str is None or pd.isna(path_str):
        return None
    key = str(path_str).strip()
    if not key:
        return None
    if key in cache:
        return cache[key]
    path = Path(key)
    if not path.is_file():
        cache[key] = None
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    result = digest.hexdigest()
    cache[key] = result
    return result


def _norm_hash_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _norm_hash_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(round(float(value)))


def _norm_hash_bool(value: Any) -> bool | None:
    if value is None or pd.isna(value):
        return None
    return bool(value)


def _observation_content_hash(row: dict[str, Any]) -> str:
    payload = {
        "currency": None if row.get("currency") is None or pd.isna(row.get("currency")) else str(row.get("currency")).strip().upper(),
        "open": _norm_hash_float(row.get("open")),
        "high": _norm_hash_float(row.get("high")),
        "low": _norm_hash_float(row.get("low")),
        "close": _norm_hash_float(row.get("close")),
        "adj_close": _norm_hash_float(row.get("adj_close")),
        "volume": _norm_hash_int(row.get("volume")),
        "amount": _norm_hash_float(row.get("amount")),
        "turnover_rate": _norm_hash_float(row.get("turnover_rate")),
        "suspended": _norm_hash_bool(row.get("suspended")),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_policy_version(source: str, policy_version: str | None = None) -> str:
    """Normalize policy_version: canonical defaults to 'policy_v1', raw sources use ''."""
    norm_source = (source or "").strip().lower()
    raw_policy = "" if policy_version is None else str(policy_version).strip()
    if norm_source == "canonical":
        return raw_policy or "policy_v1"
    return raw_policy


class DuckDBStore:
    """Local analytical store. Provider responses are archived separately."""

    def __init__(self, db_path: str | Path, raw_dir: str | Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.raw_dir = Path(raw_dir)
        self.read_only = bool(read_only)
        if not self.read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path), read_only=self.read_only)
        if not self.read_only:
            self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DuckDBStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _create_ingestion_state_table(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_state (
                stock_code VARCHAR, source VARCHAR, adjustment_type VARCHAR DEFAULT 'raw',
                status VARCHAR, rows BIGINT, first_date DATE, last_date DATE, last_error VARCHAR,
                updated_at TIMESTAMP, requested_start_date DATE, requested_end_date DATE,
                PRIMARY KEY (stock_code, source, adjustment_type)
            )
        """)

    def _migrate_ingestion_state(self) -> None:
        columns = {
            row[1] for row in self.conn.execute("PRAGMA table_info('ingestion_state')").fetchall()
        }
        if "adjustment_type" in columns:
            self._ensure_column("ingestion_state", "requested_start_date", "DATE")
            self._ensure_column("ingestion_state", "requested_end_date", "DATE")
            return

        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute("ALTER TABLE ingestion_state RENAME TO ingestion_state_legacy")
            self._create_ingestion_state_table()
            self.conn.execute("""
                INSERT INTO ingestion_state (
                    stock_code, source, adjustment_type, status, rows, first_date,
                    last_date, last_error, updated_at, requested_start_date, requested_end_date
                )
                SELECT stock_code, source, 'raw', status, rows, first_date,
                       last_date, last_error, updated_at, NULL, NULL
                FROM ingestion_state_legacy
            """)
            self.conn.execute("DROP TABLE ingestion_state_legacy")
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def _ensure_column(self, table: str, column: str, sql_type: str) -> None:
        columns = {
            row[1]
            for row in self.conn.execute(f"PRAGMA table_info('{table}')").fetchall()
        }
        if column not in columns:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")

    @contextmanager
    def codes_filter_sql(
        self,
        codes: list[str],
        column: str = "stock_code",
        table_name: str = "_hkrocket_req_codes",
        *,
        threshold: int = 500,
    ):
        """Yield (sql_predicate, params), avoiding large parameterized SQL IN lists."""
        unique_codes = sorted({str(c) for c in codes})
        if not unique_codes:
            yield "1 = 0", []
            return
        if len(unique_codes) <= threshold:
            placeholders = ", ".join("?" for _ in unique_codes)
            yield f"{column} IN ({placeholders})", unique_codes
            return
        df = pd.DataFrame({"stock_code": unique_codes})
        self.conn.register(table_name, df)
        try:
            yield f"{column} IN (SELECT stock_code FROM {table_name})", []
        finally:
            self.conn.unregister(table_name)

    def _create_provider_daily_bars_table(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS provider_daily_bars (
                observation_id VARCHAR PRIMARY KEY,
                provider_name VARCHAR NOT NULL,
                stock_code VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                adjustment_type VARCHAR NOT NULL DEFAULT 'raw',
                version_num INTEGER NOT NULL DEFAULT 1,
                content_hash VARCHAR NOT NULL,
                currency VARCHAR,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                adj_close DOUBLE,
                volume BIGINT,
                amount DOUBLE,
                turnover_rate DOUBLE,
                suspended BOOLEAN,
                raw_file_path VARCHAR,
                raw_file_sha256 VARCHAR,
                logical_source VARCHAR,
                pulled_at TIMESTAMP NOT NULL
            )
        """)

    def _migrate_provider_daily_bars(self) -> None:
        columns = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info('provider_daily_bars')").fetchall()
        }
        if "observation_id" in columns:
            return
        legacy_df = self.conn.execute("SELECT * FROM provider_daily_bars").df()
        hash_cache: dict[str, str | None] = {}
        migrated_rows: list[dict[str, Any]] = []
        for rec in legacy_df.to_dict("records"):
            chash = _observation_content_hash(rec)
            prov = str(rec["provider_name"])
            code = str(rec["stock_code"])
            tdate = rec["trade_date"]
            adj = str(rec.get("adjustment_type") or "raw")
            obs_key = f"{prov}|{code}|{tdate}|{adj}|1|{chash}"
            obs_id = hashlib.sha256(obs_key.encode("utf-8")).hexdigest()
            raw_ccy = rec.get("currency")
            clean_ccy = (
                None
                if raw_ccy is None or pd.isna(raw_ccy)
                else (str(raw_ccy).strip().upper() or None)
            )
            raw_path_val = rec.get("raw_file_path")
            clean_raw_path = (
                None
                if raw_path_val is None or pd.isna(raw_path_val)
                else (str(raw_path_val).strip() or None)
            )
            migrated_rows.append(
                {
                    "observation_id": obs_id,
                    "provider_name": prov,
                    "stock_code": code,
                    "trade_date": tdate,
                    "adjustment_type": adj,
                    "version_num": 1,
                    "content_hash": chash,
                    "currency": clean_ccy,
                    "open": rec.get("open"),
                    "high": rec.get("high"),
                    "low": rec.get("low"),
                    "close": rec.get("close"),
                    "adj_close": rec.get("adj_close"),
                    "volume": rec.get("volume"),
                    "amount": rec.get("amount"),
                    "turnover_rate": rec.get("turnover_rate"),
                    "suspended": rec.get("suspended"),
                    "raw_file_path": clean_raw_path,
                    "raw_file_sha256": _sha256_file(clean_raw_path, hash_cache),
                    "logical_source": rec.get("logical_source") or prov,
                    "pulled_at": rec.get("pulled_at"),
                }
            )
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute("DROP TABLE provider_daily_bars")
            self._create_provider_daily_bars_table()
            if migrated_rows:
                mig_df = pd.DataFrame(migrated_rows)
                cols = list(mig_df.columns)
                col_list = ", ".join(cols)
                self.conn.register("_mig_provider_bars_df", mig_df[cols])
                try:
                    self.conn.execute(
                        f"INSERT INTO provider_daily_bars ({col_list}) SELECT {col_list} FROM _mig_provider_bars_df"
                    )
                finally:
                    self.conn.unregister("_mig_provider_bars_df")
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def _create_cross_source_audit_table(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS cross_source_audit (
                stock_code VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                adjustment_type VARCHAR NOT NULL DEFAULT 'raw',
                is_hkex_session BOOLEAN NOT NULL,
                providers_present VARCHAR NOT NULL,
                provider_count INTEGER NOT NULL,
                official_suspended BOOLEAN,
                close_min DOUBLE,
                close_max DOUBLE,
                close_rel_spread DOUBLE,
                volume_min BIGINT,
                volume_max BIGINT,
                amount_min DOUBLE,
                amount_max DOUBLE,
                amount_rel_spread DOUBLE,
                conflict_type VARCHAR NOT NULL,
                conflict_detail VARCHAR,
                audited_at TIMESTAMP NOT NULL,
                PRIMARY KEY (stock_code, trade_date, adjustment_type)
            )
        """)

    def _migrate_cross_source_audit(self) -> None:
        columns = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info('cross_source_audit')").fetchall()
        }
        if "adjustment_type" in columns:
            return
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute("ALTER TABLE cross_source_audit RENAME TO cross_source_audit_legacy")
            self._create_cross_source_audit_table()
            self.conn.execute("""
                INSERT INTO cross_source_audit (
                    stock_code, trade_date, adjustment_type, is_hkex_session,
                    providers_present, provider_count, official_suspended,
                    close_min, close_max, close_rel_spread, volume_min, volume_max,
                    amount_min, amount_max, amount_rel_spread, conflict_type,
                    conflict_detail, audited_at
                )
                SELECT
                    stock_code, trade_date, 'raw', is_hkex_session,
                    providers_present, provider_count, official_suspended,
                    close_min, close_max, close_rel_spread, volume_min, volume_max,
                    amount_min, amount_max, amount_rel_spread, conflict_type,
                    conflict_detail, audited_at
                FROM cross_source_audit_legacy
            """)
            self.conn.execute("DROP TABLE cross_source_audit_legacy")
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def _create_canonical_daily_bars_table(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS canonical_daily_bars (
                stock_code VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                adjustment_type VARCHAR NOT NULL DEFAULT 'raw',
                policy_version VARCHAR NOT NULL DEFAULT 'policy_v1',
                currency VARCHAR,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume BIGINT,
                amount DOUBLE,
                turnover_rate DOUBLE,
                suspended BOOLEAN,
                is_zero_trade BOOLEAN NOT NULL,
                is_odd_lot_only BOOLEAN NOT NULL,
                nominal_close_outside_hl BOOLEAN NOT NULL,
                primary_provider VARCHAR NOT NULL,
                primary_observation_id VARCHAR,
                primary_version_num INTEGER,
                amount_provider VARCHAR,
                amount_observation_id VARCHAR,
                amount_version_num INTEGER,
                selection_reason VARCHAR NOT NULL,
                built_at TIMESTAMP NOT NULL,
                PRIMARY KEY (stock_code, trade_date, adjustment_type, policy_version)
            )
        """)

    def _migrate_canonical_daily_bars(self) -> None:
        columns = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info('canonical_daily_bars')").fetchall()
        }
        if "policy_version" in columns:
            self._ensure_column("canonical_daily_bars", "primary_observation_id", "VARCHAR")
            self._ensure_column("canonical_daily_bars", "primary_version_num", "INTEGER")
            self._ensure_column("canonical_daily_bars", "amount_observation_id", "VARCHAR")
            self._ensure_column("canonical_daily_bars", "amount_version_num", "INTEGER")
            return
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute("ALTER TABLE canonical_daily_bars RENAME TO canonical_daily_bars_legacy")
            self._create_canonical_daily_bars_table()
            self.conn.execute("""
                INSERT INTO canonical_daily_bars (
                    stock_code, trade_date, adjustment_type, policy_version, currency,
                    open, high, low, close, volume, amount, turnover_rate,
                    suspended, is_zero_trade, is_odd_lot_only, nominal_close_outside_hl,
                    primary_provider, primary_observation_id, primary_version_num,
                    amount_provider, amount_observation_id, amount_version_num,
                    selection_reason, built_at
                )
                SELECT
                    stock_code, trade_date, adjustment_type, 'policy_v1', currency,
                    open, high, low, close, volume, amount, turnover_rate,
                    suspended, is_zero_trade, is_odd_lot_only, nominal_close_outside_hl,
                    primary_provider, NULL, NULL,
                    amount_provider, NULL, NULL,
                    selection_reason, built_at
                FROM canonical_daily_bars_legacy
            """)
            self.conn.execute("DROP TABLE canonical_daily_bars_legacy")
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def _init_schema(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS security_master (
                stock_code VARCHAR PRIMARY KEY, name VARCHAR, board VARCHAR, instrument_type VARCHAR,
                first_seen DATE, last_seen DATE, source VARCHAR, updated_at TIMESTAMP,
                security_category VARCHAR, board_lot BIGINT, isin VARCHAR, currency VARCHAR
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS universe_snapshot (
                stock_code VARCHAR, name VARCHAR, snapshot_date DATE, instrument_type VARCHAR,
                source VARCHAR, universe_mode VARCHAR, security_category VARCHAR,
                board_lot BIGINT, isin VARCHAR, currency VARCHAR
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_bars (
                stock_code VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
                volume BIGINT, amount DOUBLE, turnover_rate DOUBLE, adjustment_type VARCHAR,
                source VARCHAR, pulled_at TIMESTAMP, provider_used VARCHAR, currency VARCHAR,
                policy_version VARCHAR DEFAULT ''
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS historical_security_listing (
                source VARCHAR NOT NULL,
                listing_id BIGINT NOT NULL,
                issue_id BIGINT NOT NULL,
                stock_code VARCHAR,
                stock_exchange_id SMALLINT NOT NULL,
                first_trade_date DATE,
                final_trade_date DATE,
                delist_date DATE,
                delist_reason_id SMALLINT,
                second_counter BOOLEAN,
                sedol VARCHAR,
                isin VARCHAR,
                stock_id BIGINT,
                issuer_id BIGINT,
                issuer_name VARCHAR,
                security_type_id SMALLINT,
                security_type VARCHAR,
                imported_at TIMESTAMP NOT NULL,
                PRIMARY KEY (source, listing_id)
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS historical_security_quote (
                source VARCHAR NOT NULL,
                issue_id BIGINT NOT NULL,
                trade_date DATE NOT NULL,
                settlement_date DATE,
                suspended BOOLEAN,
                close DOUBLE,
                bid DOUBLE,
                ask DOUBLE,
                low DOUBLE,
                high DOUBLE,
                volume BIGINT,
                turnover_value DOUBLE,
                vwap DOUBLE,
                adj_close DOUBLE,
                adj_bid DOUBLE,
                adj_ask DOUBLE,
                adj_low DOUBLE,
                adj_high DOUBLE,
                adj_volume BIGINT,
                adj_vwap DOUBLE,
                source_total_return DOUBLE,
                adj_close_return_1d DOUBLE,
                pulled_at TIMESTAMP NOT NULL,
                PRIMARY KEY (source, issue_id, trade_date)
            )
        """)
        self._ensure_column("historical_security_quote", "source_total_return", "DOUBLE")
        self._ensure_column("historical_security_quote", "adj_close_return_1d", "DOUBLE")
        # Additive migrations keep existing local databases usable.
        self._ensure_column("security_master", "security_category", "VARCHAR")
        self._ensure_column("security_master", "board_lot", "BIGINT")
        self._ensure_column("security_master", "isin", "VARCHAR")
        self._ensure_column("security_master", "currency", "VARCHAR")
        self._ensure_column("security_master", "is_secondary_listing", "BOOLEAN")
        self._ensure_column("security_master", "public_float_shortfall_current", "BOOLEAN")
        self._ensure_column("universe_snapshot", "security_category", "VARCHAR")
        self._ensure_column("universe_snapshot", "board_lot", "BIGINT")
        self._ensure_column("universe_snapshot", "isin", "VARCHAR")
        self._ensure_column("universe_snapshot", "currency", "VARCHAR")
        self._ensure_column("daily_bars", "provider_used", "VARCHAR")
        self._ensure_column("daily_bars", "currency", "VARCHAR")
        self._ensure_column("daily_bars", "policy_version", "VARCHAR")
        self.conn.execute(
            "UPDATE daily_bars SET policy_version = CASE WHEN source = 'canonical' THEN 'policy_v1' ELSE '' END "
            "WHERE policy_version IS NULL"
        )
        self._create_ingestion_state_table()
        self._migrate_ingestion_state()
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_features (
                stock_code VARCHAR, trade_date DATE, return_1d DOUBLE, return_3d DOUBLE, return_5d DOUBLE,
                return_10d DOUBLE, return_20d DOUBLE, amount_ma_20_prev DOUBLE, amount_ma_60_prev DOUBLE,
                amount_ratio_1d DOUBLE, amount_ratio_3d DOUBLE, amount_zscore_20 DOUBLE,
                volume_ma_20_prev DOUBLE, volume_ratio_1d DOUBLE, volume_ratio_3d DOUBLE,
                volume_zscore_20 DOUBLE, active_days_20 DOUBLE, zero_volume_days_20 DOUBLE,
                zero_volume_ratio_20 DOUBLE, distance_to_20d_high DOUBLE, distance_to_60d_high DOUBLE,
                volatility_20 DOUBLE, volatility_60 DOUBLE, range_1d DOUBLE, close_location DOUBLE,
                consecutive_up_days DOUBLE, median_amount_20 DOUBLE, median_amount_60 DOUBLE,
                feature_version VARCHAR, source VARCHAR, adjustment_type VARCHAR,
                policy_version VARCHAR DEFAULT ''
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS forward_labels (
                stock_code VARCHAR, signal_date DATE, horizon INTEGER, entry_date DATE, entry_price DOUBLE,
                mfe DOUBLE, mae DOUBLE, days_to_20pct INTEGER, days_to_30pct INTEGER, days_to_50pct INTEGER,
                label_status VARCHAR, price_basis VARCHAR, source VARCHAR, adjustment_type VARCHAR,
                window_end_date DATE, window_obs_count INTEGER, window_span_sessions INTEGER, window_mode VARCHAR,
                window_coverage_ratio DOUBLE, window_coverage_status VARCHAR, policy_version VARCHAR DEFAULT ''
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS triple_barrier_labels (
                stock_code VARCHAR NOT NULL,
                signal_date DATE NOT NULL,
                horizon INTEGER NOT NULL,
                profit_take DOUBLE NOT NULL,
                stop_loss DOUBLE NOT NULL,
                entry_date DATE,
                entry_price DOUBLE,
                exit_date DATE,
                exit_price DOUBLE,
                first_touch_date DATE,
                holding_sessions INTEGER,
                barrier_outcome VARCHAR NOT NULL,
                barrier_label INTEGER,
                upper_hit_any BOOLEAN,
                is_ambiguous BOOLEAN,
                gross_return DOUBLE,
                mfe DOUBLE,
                mae DOUBLE,
                label_status VARCHAR NOT NULL,
                price_basis VARCHAR NOT NULL,
                window_end_date DATE,
                window_obs_count INTEGER,
                window_span_sessions INTEGER,
                window_mode VARCHAR,
                window_coverage_ratio DOUBLE,
                window_coverage_status VARCHAR,
                source VARCHAR NOT NULL,
                adjustment_type VARCHAR NOT NULL,
                policy_version VARCHAR NOT NULL DEFAULT ''
            )
        """)
        self._ensure_column("triple_barrier_labels", "entry_timing", "VARCHAR")
        self._ensure_column("daily_features", "source", "VARCHAR")
        self._ensure_column("daily_features", "adjustment_type", "VARCHAR")
        self._ensure_column("daily_features", "policy_version", "VARCHAR")
        self.conn.execute(
            "UPDATE daily_features SET policy_version = CASE WHEN COALESCE(source, 'hk_auto') = 'canonical' THEN 'policy_v1' ELSE '' END "
            "WHERE policy_version IS NULL"
        )
        self._ensure_column("forward_labels", "source", "VARCHAR")
        self._ensure_column("forward_labels", "adjustment_type", "VARCHAR")
        self._ensure_column("forward_labels", "window_end_date", "DATE")
        self._ensure_column("forward_labels", "window_obs_count", "INTEGER")
        self._ensure_column("forward_labels", "window_span_sessions", "INTEGER")
        self._ensure_column("forward_labels", "window_mode", "VARCHAR")
        self._ensure_column("forward_labels", "window_coverage_ratio", "DOUBLE")
        self._ensure_column("forward_labels", "window_coverage_status", "VARCHAR")
        self._ensure_column("forward_labels", "policy_version", "VARCHAR")
        self.conn.execute(
            "UPDATE forward_labels SET policy_version = CASE WHEN COALESCE(source, 'hk_auto') = 'canonical' THEN 'policy_v1' ELSE '' END "
            "WHERE policy_version IS NULL"
        )
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS trading_calendar (
                exchange VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                session_index INTEGER NOT NULL,
                prev_trade_date DATE,
                next_trade_date DATE,
                calendar_source VARCHAR,
                is_approximate BOOLEAN DEFAULT FALSE,
                PRIMARY KEY (exchange, trade_date)
            )
        """)
        self._ensure_column("trading_calendar", "calendar_source", "VARCHAR")
        self._ensure_column("trading_calendar", "is_approximate", "BOOLEAN")
        self._create_provider_daily_bars_table()
        self._migrate_provider_daily_bars()
        self.conn.execute("""
            CREATE OR REPLACE VIEW provider_daily_bars_latest AS
            SELECT * EXCLUDE (rn) FROM (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY provider_name, stock_code, trade_date, adjustment_type
                           ORDER BY version_num DESC, pulled_at DESC, observation_id DESC
                       ) AS rn
                FROM provider_daily_bars
            ) WHERE rn = 1
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS corporate_action_events (
                provider_name VARCHAR NOT NULL,
                stock_code VARCHAR NOT NULL,
                ex_date DATE NOT NULL,
                action_type VARCHAR NOT NULL,
                split_ratio DOUBLE,
                cash_dividend DOUBLE,
                raw_factor DOUBLE,
                description VARCHAR,
                pulled_at TIMESTAMP NOT NULL,
                PRIMARY KEY (provider_name, stock_code, ex_date, action_type)
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS hkex_official_quotes (
                trade_date DATE NOT NULL,
                board VARCHAR NOT NULL,
                stock_code VARCHAR NOT NULL,
                stock_name VARCHAR,
                currency VARCHAR,
                suspended BOOLEAN NOT NULL,
                prev_close DOUBLE,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                bid DOUBLE,
                ask DOUBLE,
                volume BIGINT,
                odd_lot_volume BIGINT,
                amount DOUBLE,
                raw_file_path VARCHAR,
                pulled_at TIMESTAMP NOT NULL,
                PRIMARY KEY (trade_date, stock_code)
            )
        """)
        self._create_cross_source_audit_table()
        self._migrate_cross_source_audit()
        self._create_canonical_daily_bars_table()
        self._migrate_canonical_daily_bars()

    def save_raw_frame(self, frame: pd.DataFrame, relative_path: str) -> str:
        path = self.raw_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        out = frame.copy(deep=False)
        safe_attrs = {
            k: v
            for k, v in (frame.attrs or {}).items()
            if k not in {"raw_payload", "raw_payloads", "corporate_actions"}
        }
        out.attrs = json.loads(json.dumps(safe_attrs, default=str)) if safe_attrs else {}
        out.to_parquet(path, index=False)
        return str(path)

    def save_raw_json(self, payload: dict[str, Any], relative_path: str) -> str:
        path = self.raw_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return str(path)

    def save_raw_text(self, text: str, relative_path: str) -> str:
        path = self.raw_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return str(path)

    def save_universe(self, frame: pd.DataFrame, snapshot_date, source: str, universe_mode: str) -> None:
        """Idempotently replace one provider's snapshot for a given date."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        snap = frame.copy()
        optional_defaults = {
            "security_category": None,
            "board_lot": None,
            "isin": None,
            "currency": None,
        }
        for column, default in optional_defaults.items():
            if column not in snap.columns:
                snap[column] = default
        snap["is_secondary_listing"] = snap["name"].map(is_secondary_listing_name).astype(bool)
        snap["public_float_shortfall_current"] = snap["name"].map(is_public_float_shortfall_name).astype(bool)
        snap["snapshot_date"] = snapshot_date
        snap["source"] = source
        snap["universe_mode"] = universe_mode
        self.conn.register("_universe_df", snap)
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(
                "DELETE FROM universe_snapshot WHERE snapshot_date = ? AND source = ?",
                [snapshot_date, source],
            )
            self.conn.execute("""
                INSERT INTO universe_snapshot (
                    stock_code, name, snapshot_date, instrument_type, source, universe_mode,
                    security_category, board_lot, isin, currency
                )
                SELECT
                    stock_code, name, snapshot_date, instrument_type, source, universe_mode,
                    security_category, board_lot, isin, currency
                FROM _universe_df
            """)
            self.conn.execute("""
                UPDATE security_master AS sm
                SET name = u.name,
                    board = CASE WHEN u.board IS NOT NULL AND lower(u.board) <> 'unknown' THEN u.board ELSE sm.board END,
                    instrument_type = CASE WHEN u.security_category IS NULL THEN sm.instrument_type ELSE u.instrument_type END,
                    security_category = COALESCE(u.security_category, sm.security_category),
                    board_lot = COALESCE(u.board_lot, sm.board_lot),
                    isin = COALESCE(u.isin, sm.isin),
                    currency = COALESCE(u.currency, sm.currency),
                    is_secondary_listing = u.is_secondary_listing,
                    public_float_shortfall_current = u.public_float_shortfall_current,
                    last_seen = ?, source = ?, updated_at = ?
                FROM _universe_df AS u
                WHERE sm.stock_code = u.stock_code
            """, [snapshot_date, source, now])
            self.conn.execute("""
                INSERT INTO security_master (
                    stock_code, name, board, instrument_type, first_seen, last_seen, source,
                    updated_at, security_category, board_lot, isin, currency,
                    is_secondary_listing, public_float_shortfall_current
                )
                SELECT
                    u.stock_code, u.name, u.board, u.instrument_type, ?, ?, ?, ?,
                    u.security_category, u.board_lot, u.isin, u.currency,
                    u.is_secondary_listing, u.public_float_shortfall_current
                FROM _universe_df AS u
                WHERE NOT EXISTS (SELECT 1 FROM security_master sm WHERE sm.stock_code = u.stock_code)
            """, [snapshot_date, snapshot_date, source, now])
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self.conn.unregister("_universe_df")

    def reclassify_security_master(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Re-apply current ``classify_instrument`` and listing-status rules to ``security_master``.

        Never deletes rows: non-ordinary securities (e.g. ``depositary_receipt``,
        ``stapled_security``) stay in ``security_master`` for full auditability, and
        ``-PF`` stays ordinary with ``public_float_shortfall_current=True``.
        """
        df = self.query_df(
            """
            SELECT stock_code, name, board, instrument_type, security_category, currency,
                   is_secondary_listing, public_float_shortfall_current
            FROM security_master
            ORDER BY stock_code
            """
        )
        changes: list[dict[str, Any]] = []
        pf_codes: list[str] = []
        sec_list_codes: list[str] = []
        updates: list[tuple[str, bool, bool, str]] = []
        for row in df.itertuples(index=False):
            code = str(row.stock_code)
            new_type = classify_instrument(
                str(row.name or ""),
                code,
                None if pd.isna(row.security_category) else str(row.security_category),
                board=None if pd.isna(row.board) else str(row.board),
                currency=None if pd.isna(row.currency) else str(row.currency),
            )
            new_sec = is_secondary_listing_name(row.name)
            new_pf = is_public_float_shortfall_name(row.name)
            if new_sec:
                sec_list_codes.append(code)
            if new_pf:
                pf_codes.append(code)
            old_type = "" if pd.isna(row.instrument_type) else str(row.instrument_type)
            old_sec = None if pd.isna(row.is_secondary_listing) else bool(row.is_secondary_listing)
            old_pf = None if pd.isna(row.public_float_shortfall_current) else bool(row.public_float_shortfall_current)
            if new_type != old_type or old_sec is not new_sec or old_pf is not new_pf:
                updates.append((new_type, new_sec, new_pf, code))
                if new_type != old_type:
                    changes.append({
                        "stock_code": code,
                        "name": str(row.name or ""),
                        "old_type": old_type,
                        "new_type": new_type,
                        "is_secondary_listing": new_sec,
                        "public_float_shortfall_current": new_pf,
                    })
        if updates and not dry_run:
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            self.conn.execute("BEGIN TRANSACTION")
            try:
                self.conn.executemany(
                    """
                    UPDATE security_master
                    SET instrument_type = ?, is_secondary_listing = ?,
                        public_float_shortfall_current = ?, updated_at = ?
                    WHERE stock_code = ?
                    """,
                    [(nt, ns, npf, now, code) for nt, ns, npf, code in updates],
                )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
        return {
            "total_checked": int(len(df)),
            "rows_updated": 0 if dry_run else int(len(updates)),
            "rows_needing_update": int(len(updates)),
            "type_changes_count": int(len(changes)),
            "type_changes": changes,
            "secondary_listing_codes": sec_list_codes,
            "public_float_shortfall_codes": pf_codes,
            "dry_run": bool(dry_run),
        }

    def save_historical_security_listings(
        self, frame: pd.DataFrame, source: str = "webbsite_ccby"
    ) -> int:
        """Atomically upsert Webb-site listing rows by source + listing ID.

        Stock code is not a key: it can be reused by a different issue over time.
        Partial imports replace only listing IDs present in the supplied file.
        """
        if frame.empty:
            return 0

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        fields = [
            "listing_id", "issue_id", "stock_code", "stock_exchange_id",
            "first_trade_date", "final_trade_date", "delist_date", "delist_reason_id",
            "second_counter", "sedol", "isin", "stock_id", "issuer_id", "issuer_name",
            "security_type_id", "security_type",
        ]
        data = frame.copy()
        for column in fields:
            if column not in data.columns:
                data[column] = None
        data["source"] = source
        data["imported_at"] = now
        data = data[["source", *fields, "imported_at"]]
        data = data.drop_duplicates(["source", "listing_id"], keep="last")
        self.conn.register("_registry_df", data)
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute("""
                DELETE FROM historical_security_listing
                WHERE EXISTS (
                    SELECT 1 FROM _registry_df r
                    WHERE historical_security_listing.source = r.source
                      AND historical_security_listing.listing_id = r.listing_id
                )
            """)
            self.conn.execute("""
                INSERT INTO historical_security_listing (
                    source, listing_id, issue_id, stock_code, stock_exchange_id,
                    first_trade_date, final_trade_date, delist_date, delist_reason_id,
                    second_counter, sedol, isin, stock_id, issuer_id, issuer_name,
                    security_type_id, security_type, imported_at
                )
                SELECT
                    source, listing_id, issue_id, stock_code, stock_exchange_id,
                    first_trade_date, final_trade_date, delist_date, delist_reason_id,
                    second_counter, sedol, isin, stock_id, issuer_id, issuer_name,
                    security_type_id, security_type, imported_at
                FROM _registry_df
            """)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self.conn.unregister("_registry_df")
        return len(data)

    def save_historical_security_quotes(
        self, frame: pd.DataFrame, source: str = "webbsite_ccby"
    ) -> int:
        """Atomically upsert issueID-keyed daily Webb-site quotes.

        There is intentionally no open-price column: pricesCSV.asp does not
        export one. Partial imports replace only matching issue/date keys.
        """
        if frame.empty:
            return 0

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        fields = [
            "issue_id", "trade_date", "settlement_date", "suspended", "close",
            "bid", "ask", "low", "high", "volume", "turnover_value", "vwap",
            "adj_close", "adj_bid", "adj_ask", "adj_low", "adj_high",
            "adj_volume", "adj_vwap", "source_total_return", "adj_close_return_1d",
        ]
        data = frame.copy()
        for column in fields:
            if column not in data.columns:
                data[column] = None
        data["source"] = source
        data["pulled_at"] = now
        data = data[["source", *fields, "pulled_at"]]
        data = data.drop_duplicates(["source", "issue_id", "trade_date"], keep="last")
        self.conn.register("_history_quotes_df", data)
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute("""
                DELETE FROM historical_security_quote
                WHERE EXISTS (
                    SELECT 1 FROM _history_quotes_df q
                    WHERE historical_security_quote.source = q.source
                      AND historical_security_quote.issue_id = q.issue_id
                      AND historical_security_quote.trade_date = q.trade_date
                )
            """)
            self.conn.execute("""
                INSERT INTO historical_security_quote (
                    source, issue_id, trade_date, settlement_date, suspended, close,
                    bid, ask, low, high, volume, turnover_value, vwap, adj_close,
                    adj_bid, adj_ask, adj_low, adj_high, adj_volume, adj_vwap,
                    source_total_return, adj_close_return_1d, pulled_at
                )
                SELECT
                    source, issue_id, trade_date, settlement_date, suspended, close,
                    bid, ask, low, high, volume, turnover_value, vwap, adj_close,
                    adj_bid, adj_ask, adj_low, adj_high, adj_volume, adj_vwap,
                    source_total_return, adj_close_return_1d, pulled_at
                FROM _history_quotes_df
            """)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self.conn.unregister("_history_quotes_df")
        return len(data)

    def get_universe(self, include_unknown: bool = True) -> list[str]:
        if include_unknown:
            rows = self.conn.execute("""
                SELECT stock_code FROM security_master
                WHERE instrument_type IN ('unknown', 'ordinary', 'ordinary_candidate', 'review_required')
                ORDER BY stock_code
            """).fetchall()
        else:
            rows = self.conn.execute("""
                SELECT stock_code FROM security_master
                WHERE instrument_type IN ('ordinary', 'ordinary_candidate') ORDER BY stock_code
            """).fetchall()
        return [row[0] for row in rows]

    def save_bars(
        self,
        frame: pd.DataFrame,
        source: str,
        adjustment_type: str = "raw",
        provider_used: str | None = None,
        *,
        currency: str | None = None,
        raw_file_path: str | None = None,
        mirror_provider_table: bool = True,
        policy_version: str | None = None,
        version_on_raw_sha_change: bool = True,
    ) -> int:
        """Atomically upsert only dates actually returned in this batch.

        Exact-key replacement is safer than deleting a min/max date range: an incomplete
        provider response must not erase valid dates missing from that response.
        Also mirrors rows into ``provider_daily_bars`` keyed by actual ``provider_name``
        so different providers never overwrite one another.
        """
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        normalized_adjustment = adjustment_type or "raw"
        actual_provider = provider_used or source
        norm_policy = normalize_policy_version(source, policy_version)
        data = frame.copy()
        data["adjustment_type"] = normalized_adjustment
        data["source"] = source
        data["pulled_at"] = now
        data["provider_used"] = actual_provider
        data["policy_version"] = norm_policy
        if currency is not None:
            data["currency"] = str(currency).strip().upper() or None
        elif "currency" in data.columns:
            data["currency"] = data["currency"].map(
                lambda v: None if v is None or pd.isna(v) else (str(v).strip().upper() or None)
            )
        else:
            data["currency"] = None
        fields = [
            "stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount",
            "turnover_rate", "adjustment_type", "source", "pulled_at", "provider_used",
            "currency", "policy_version",
        ]
        data = data[fields]
        data = data.sort_values(["stock_code", "trade_date"]).drop_duplicates(
            ["stock_code", "trade_date"], keep="last"
        )
        self.conn.register("_bars_df", data)
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute("""
                DELETE FROM daily_bars
                WHERE EXISTS (
                    SELECT 1 FROM _bars_df
                    WHERE daily_bars.stock_code = _bars_df.stock_code
                      AND daily_bars.trade_date = _bars_df.trade_date
                      AND daily_bars.source = _bars_df.source
                      AND daily_bars.adjustment_type = _bars_df.adjustment_type
                      AND COALESCE(daily_bars.policy_version, '') = _bars_df.policy_version
                )
            """)
            self.conn.execute("""
                INSERT INTO daily_bars (
                    stock_code, trade_date, open, high, low, close, volume, amount,
                    turnover_rate, adjustment_type, source, pulled_at, provider_used,
                    currency, policy_version
                )
                SELECT
                    stock_code, trade_date, open, high, low, close, volume, amount,
                    turnover_rate, adjustment_type, source, pulled_at, provider_used,
                    currency, policy_version
                FROM _bars_df
            """)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self.conn.unregister("_bars_df")
        if mirror_provider_table:
            self.save_provider_bars(
                frame,
                provider_name=actual_provider,
                adjustment_type=normalized_adjustment,
                currency=currency,
                raw_file_path=raw_file_path,
                logical_source=source,
                version_on_raw_sha_change=version_on_raw_sha_change,
            )
        return len(data)

    def _upsert_frame(
        self,
        table: str,
        frame: pd.DataFrame,
        columns: list[str],
        key_columns: list[str],
        temp_name: str,
    ) -> int:
        if frame.empty:
            return 0
        data = frame.copy()
        for column in columns:
            if column not in data.columns:
                data[column] = None
        data = data[columns].drop_duplicates(key_columns, keep="last").reset_index(drop=True)
        # Convert nullable pandas string/extension dtypes cleanly for DuckDB registration
        where_clause = " AND ".join(f"{table}.{col} = {temp_name}.{col}" for col in key_columns)
        col_list = ", ".join(columns)
        self.conn.register(temp_name, data)
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(
                f"DELETE FROM {table} WHERE EXISTS (SELECT 1 FROM {temp_name} WHERE {where_clause})"
            )
            self.conn.execute(
                f"INSERT INTO {table} ({col_list}) SELECT {col_list} FROM {temp_name}"
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self.conn.unregister(temp_name)
        return len(data)

    def save_trading_calendar(self, frame: pd.DataFrame) -> int:
        columns = [
            "exchange", "trade_date", "session_index", "prev_trade_date", "next_trade_date",
            "calendar_source", "is_approximate",
        ]
        return self._upsert_frame(
            "trading_calendar", frame, columns, ["exchange", "trade_date"], "_calendar_df"
        )

    def save_provider_bars(
        self,
        frame: pd.DataFrame,
        provider_name: str,
        adjustment_type: str = "raw",
        currency: str | None = None,
        raw_file_path: str | None = None,
        logical_source: str | None = None,
        *,
        version_on_raw_sha_change: bool = True,
    ) -> int:
        """Append immutable, versioned provider observations without deleting or overwriting.

        Identical re-fetches matching the latest observation's ``content_hash`` (and
        ``raw_file_sha256`` when ``version_on_raw_sha_change=True``) are no-ops so
        original ``pulled_at`` timestamps and ``raw_file_path`` stay intact.
        Rolling daily updates pass ``version_on_raw_sha_change=False`` so unchanged
        overlap bars inside a new daily JSON envelope do not create duplicate versions.
        Returns the number of newly appended observation versions.
        """
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        norm_adj = adjustment_type or "raw"
        norm_ccy = (
            None
            if currency is None or pd.isna(currency)
            else (str(currency).strip().upper() or None)
        )
        data = frame.copy()
        data["provider_name"] = provider_name
        data["adjustment_type"] = norm_adj
        data["trade_date"] = pd.to_datetime(data["trade_date"]).dt.date
        if "currency" not in data.columns:
            data["currency"] = norm_ccy
        elif norm_ccy is not None:
            data["currency"] = data["currency"].fillna(norm_ccy)
        if "raw_file_path" not in data.columns:
            data["raw_file_path"] = raw_file_path
        elif raw_file_path is not None:
            data["raw_file_path"] = data["raw_file_path"].fillna(raw_file_path)
        for col in ("adj_close", "turnover_rate", "suspended"):
            if col not in data.columns:
                data[col] = None
        data["logical_source"] = logical_source or provider_name
        data = data.drop_duplicates(
            ["provider_name", "stock_code", "trade_date", "adjustment_type"], keep="last"
        ).reset_index(drop=True)

        codes = sorted(data["stock_code"].astype(str).unique().tolist())
        min_d = data["trade_date"].min()
        max_d = data["trade_date"].max()
        with self.codes_filter_sql(
            codes, column="p.stock_code", table_name="_provider_bars_req_codes"
        ) as (code_sql, code_params):
            existing_rows = self.conn.execute(
                f"""
                SELECT p.stock_code, p.trade_date, p.version_num, p.content_hash, p.raw_file_sha256
                FROM provider_daily_bars_latest p
                WHERE p.provider_name = ?
                  AND p.adjustment_type = ?
                  AND {code_sql}
                  AND p.trade_date BETWEEN ? AND ?
                """,
                [provider_name, norm_adj, *code_params, min_d, max_d],
            ).fetchall()
        latest_map: dict[tuple[str, Any], tuple[int, str, str | None]] = {
            (str(r[0]), r[1]): (int(r[2]), str(r[3]), None if r[4] is None else str(r[4]))
            for r in existing_rows
        }

        hash_cache: dict[str, str | None] = {}
        to_insert: list[dict[str, Any]] = []
        for rec in data.to_dict("records"):
            code = str(rec["stock_code"])
            tdate = rec["trade_date"]
            raw_path_val = rec.get("raw_file_path")
            raw_path = (
                None
                if raw_path_val is None or pd.isna(raw_path_val)
                else (str(raw_path_val).strip() or None)
            )
            raw_sha = _sha256_file(raw_path, hash_cache)
            chash = _observation_content_hash(rec)
            prev = latest_map.get((code, tdate))
            if prev is not None and prev[1] == chash and (not version_on_raw_sha_change or prev[2] == raw_sha):
                continue
            next_version = (prev[0] + 1) if prev is not None else 1
            obs_key = f"{provider_name}|{code}|{tdate}|{norm_adj}|{next_version}|{chash}|{raw_sha or ''}"
            obs_id = hashlib.sha256(obs_key.encode("utf-8")).hexdigest()
            ccy_val = rec.get("currency")
            clean_ccy = (
                None
                if ccy_val is None or pd.isna(ccy_val)
                else (str(ccy_val).strip().upper() or None)
            )
            to_insert.append(
                {
                    "observation_id": obs_id,
                    "provider_name": provider_name,
                    "stock_code": code,
                    "trade_date": tdate,
                    "adjustment_type": norm_adj,
                    "version_num": next_version,
                    "content_hash": chash,
                    "currency": clean_ccy,
                    "open": rec.get("open"),
                    "high": rec.get("high"),
                    "low": rec.get("low"),
                    "close": rec.get("close"),
                    "adj_close": rec.get("adj_close"),
                    "volume": rec.get("volume"),
                    "amount": rec.get("amount"),
                    "turnover_rate": rec.get("turnover_rate"),
                    "suspended": rec.get("suspended"),
                    "raw_file_path": raw_path,
                    "raw_file_sha256": raw_sha,
                    "logical_source": str(rec.get("logical_source") or provider_name),
                    "pulled_at": now,
                }
            )
            latest_map[(code, tdate)] = (next_version, chash, raw_sha)

        if not to_insert:
            return 0

        insert_df = pd.DataFrame(to_insert)
        columns = [
            "observation_id", "provider_name", "stock_code", "trade_date", "adjustment_type",
            "version_num", "content_hash", "currency", "open", "high", "low", "close",
            "adj_close", "volume", "amount", "turnover_rate", "suspended",
            "raw_file_path", "raw_file_sha256", "logical_source", "pulled_at",
        ]
        col_list = ", ".join(columns)
        self.conn.register("_provider_bars_append_df", insert_df[columns])
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(
                f"INSERT INTO provider_daily_bars ({col_list}) SELECT {col_list} FROM _provider_bars_append_df"
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self.conn.unregister("_provider_bars_append_df")
        return len(to_insert)

    def save_corporate_actions(self, frame: pd.DataFrame) -> int:
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        data = frame.copy()
        if "pulled_at" not in data.columns:
            data["pulled_at"] = now
        else:
            data["pulled_at"] = data["pulled_at"].fillna(now)
        columns = [
            "provider_name", "stock_code", "ex_date", "action_type",
            "split_ratio", "cash_dividend", "raw_factor", "description", "pulled_at",
        ]
        return self._upsert_frame(
            "corporate_action_events",
            data,
            columns,
            ["provider_name", "stock_code", "ex_date", "action_type"],
            "_corp_actions_df",
        )

    def save_hkex_official_quotes(self, frame: pd.DataFrame) -> int:
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        data = frame.copy()
        if "pulled_at" not in data.columns:
            data["pulled_at"] = now
        else:
            data["pulled_at"] = data["pulled_at"].fillna(now)
        columns = [
            "trade_date", "board", "stock_code", "stock_name", "currency", "suspended",
            "prev_close", "open", "high", "low", "close", "bid", "ask",
            "volume", "odd_lot_volume", "amount", "raw_file_path", "pulled_at",
        ]
        return self._upsert_frame(
            "hkex_official_quotes",
            data,
            columns,
            ["trade_date", "stock_code"],
            "_hkex_quotes_df",
        )

    def save_cross_source_audit(self, frame: pd.DataFrame) -> int:
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        data = frame.copy()
        if "adjustment_type" not in data.columns:
            data["adjustment_type"] = "raw"
        else:
            data["adjustment_type"] = data["adjustment_type"].fillna("raw").map(
                lambda v: (str(v).strip().lower() or "raw")
            )
        if "audited_at" not in data.columns:
            data["audited_at"] = now
        else:
            data["audited_at"] = data["audited_at"].fillna(now)
        columns = [
            "stock_code", "trade_date", "adjustment_type", "is_hkex_session", "providers_present",
            "provider_count", "official_suspended", "close_min", "close_max",
            "close_rel_spread", "volume_min", "volume_max", "amount_min", "amount_max",
            "amount_rel_spread", "conflict_type", "conflict_detail", "audited_at",
        ]
        return self._upsert_frame(
            "cross_source_audit",
            data,
            columns,
            ["stock_code", "trade_date", "adjustment_type"],
            "_xsource_audit_df",
        )

    def save_canonical_bars(
        self,
        frame: pd.DataFrame,
        *,
        sync_to_daily_bars: bool = True,
        policy_version: str = "policy_v1",
        purge_scope: tuple[list[str], Any, Any, str] | None = None,
    ) -> int:
        """Persist versioned canonical bars and atomically sync eligible HKD rows to ``daily_bars``.

        ``canonical_daily_bars`` is keyed by ``(stock_code, trade_date, adjustment_type,
        policy_version)`` so multiple policies (e.g. ``policy_v1`` and ``policy_v2``)
        coexist cleanly. When ``purge_scope=(stock_codes, start_date, end_date,
        adjustment_type)`` is supplied, prior rows for that ``policy_version`` inside
        that exact scope (all dates when ``start_date``/``end_date`` are ``None``) are
        removed before inserting new rows. Only non-suspended, complete-OHLCV, explicitly
        HKD rows sync to ``daily_bars (source='canonical')``.
        """
        if frame.empty and purge_scope is None:
            return 0
        norm_policy = (policy_version or "policy_v1").strip() or "policy_v1"
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        columns = [
            "stock_code", "trade_date", "adjustment_type", "policy_version", "currency",
            "open", "high", "low", "close", "volume", "amount", "turnover_rate",
            "suspended", "is_zero_trade", "is_odd_lot_only", "nominal_close_outside_hl",
            "primary_provider", "primary_observation_id", "primary_version_num",
            "amount_provider", "amount_observation_id", "amount_version_num",
            "selection_reason", "built_at",
        ]
        data = pd.DataFrame(columns=columns)
        if not frame.empty:
            data = frame.copy()
            if "built_at" not in data.columns:
                data["built_at"] = now
            else:
                data["built_at"] = data["built_at"].fillna(now)
            if "adjustment_type" not in data.columns:
                data["adjustment_type"] = "raw"
            if "policy_version" not in data.columns:
                data["policy_version"] = norm_policy
            else:
                data["policy_version"] = data["policy_version"].fillna(norm_policy).map(
                    lambda v: (str(v).strip() or norm_policy)
                )
            if "currency" not in data.columns:
                data["currency"] = None
            else:
                data["currency"] = data["currency"].map(
                    lambda v: None if v is None or pd.isna(v) else (str(v).strip().upper() or None)
                )
            for column in columns:
                if column not in data.columns:
                    data[column] = None
            data = data[columns].drop_duplicates(
                ["stock_code", "trade_date", "adjustment_type", "policy_version"], keep="last"
            ).reset_index(drop=True)

        self.conn.execute("BEGIN TRANSACTION")
        try:
            if purge_scope is not None:
                scope_codes, scope_start, scope_end, scope_adj = purge_scope
                norm_adj = (scope_adj or "raw").strip().lower()
                if scope_codes:
                    date_clauses: list[str] = []
                    date_params: list[Any] = []
                    if scope_start is not None:
                        date_clauses.append("trade_date >= ?")
                        date_params.append(scope_start)
                    if scope_end is not None:
                        date_clauses.append("trade_date <= ?")
                        date_params.append(scope_end)
                    date_sql = (" AND " + " AND ".join(date_clauses)) if date_clauses else ""
                    with self.codes_filter_sql(
                        scope_codes, table_name="_purge_codes"
                    ) as (code_sql, code_params):
                        self.conn.execute(
                            f"DELETE FROM canonical_daily_bars WHERE adjustment_type = ? "
                            f"AND policy_version = ? AND {code_sql}{date_sql}",
                            [norm_adj, norm_policy, *code_params, *date_params],
                        )
                        if sync_to_daily_bars:
                            self.conn.execute(
                                f"DELETE FROM daily_bars WHERE source = 'canonical' AND adjustment_type = ? "
                                f"AND COALESCE(policy_version, '') = ? "
                                f"AND {code_sql}{date_sql}",
                                [norm_adj, norm_policy, *code_params, *date_params],
                            )

            if not data.empty:
                col_list = ", ".join(columns)
                self.conn.register("_canonical_bars_df", data)
                try:
                    self.conn.execute("""
                        DELETE FROM canonical_daily_bars
                        WHERE EXISTS (
                            SELECT 1 FROM _canonical_bars_df c
                            WHERE canonical_daily_bars.stock_code = c.stock_code
                              AND canonical_daily_bars.trade_date = c.trade_date
                              AND canonical_daily_bars.adjustment_type = c.adjustment_type
                              AND canonical_daily_bars.policy_version = c.policy_version
                        )
                    """)
                    self.conn.execute(
                        f"INSERT INTO canonical_daily_bars ({col_list}) SELECT {col_list} FROM _canonical_bars_df"
                    )
                finally:
                    self.conn.unregister("_canonical_bars_df")

                if sync_to_daily_bars:
                    keys_df = data[
                        ["stock_code", "trade_date", "adjustment_type", "policy_version"]
                    ].drop_duplicates().copy()
                    self.conn.register("_canon_keys_df", keys_df)
                    try:
                        self.conn.execute("""
                            DELETE FROM daily_bars
                            WHERE source = 'canonical'
                              AND EXISTS (
                                  SELECT 1 FROM _canon_keys_df k
                                  WHERE daily_bars.stock_code = k.stock_code
                                    AND daily_bars.trade_date = k.trade_date
                                    AND daily_bars.adjustment_type = k.adjustment_type
                                    AND COALESCE(daily_bars.policy_version, '') = k.policy_version
                              )
                        """)
                    finally:
                        self.conn.unregister("_canon_keys_df")

                    not_suspended = ~data["suspended"].fillna(False).astype(bool)
                    has_ohlcv = data[["open", "high", "low", "close", "volume"]].notna().all(axis=1)
                    is_hkd = data["currency"].map(is_hkd_currency)
                    eligible = data.loc[not_suspended & has_ohlcv & is_hkd].copy()
                    if not eligible.empty:
                        bar_rows = eligible[
                            [
                                "stock_code", "trade_date", "open", "high", "low", "close",
                                "volume", "amount", "turnover_rate", "adjustment_type",
                                "primary_provider", "currency", "policy_version",
                            ]
                        ].copy()
                        bar_rows = bar_rows.rename(columns={"primary_provider": "provider_used"})
                        bar_rows["source"] = "canonical"
                        bar_rows["pulled_at"] = now
                        daily_cols = [
                            "stock_code", "trade_date", "open", "high", "low", "close",
                            "volume", "amount", "turnover_rate", "adjustment_type",
                            "source", "pulled_at", "provider_used", "currency", "policy_version",
                        ]
                        daily_col_list = ", ".join(daily_cols)
                        self.conn.register("_canon_daily_df", bar_rows[daily_cols])
                        try:
                            self.conn.execute(
                                f"INSERT INTO daily_bars ({daily_col_list}) SELECT {daily_col_list} FROM _canon_daily_df"
                            )
                        finally:
                            self.conn.unregister("_canon_daily_df")
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return len(data)

    def get_security_currency(self, stock_code: str) -> str | None:
        rows = self.conn.execute(
            "SELECT currency FROM security_master WHERE stock_code = ?", [stock_code]
        ).fetchall()
        if not rows or rows[0][0] is None:
            return None
        value = str(rows[0][0]).strip().upper()
        return value or None

    def latest_bar_date(self, stock_code: str, source: str, adjustment_type: str = "raw"):
        rows = self.conn.execute("""
            SELECT MAX(trade_date) FROM daily_bars
            WHERE stock_code = ? AND source = ? AND adjustment_type = ?
        """, [stock_code, source, adjustment_type or "raw"]).fetchall()
        return rows[0][0] if rows else None

    def latest_bar_dates_map(self, source: str, adjustment_type: str = "raw") -> dict[str, date]:
        """Bulk-fetch MAX(trade_date) per security in one table scan."""
        rows = self.conn.execute("""
            SELECT stock_code, MAX(trade_date) FROM daily_bars
            WHERE source = ? AND adjustment_type = ?
            GROUP BY stock_code
        """, [source, adjustment_type or "raw"]).fetchall()
        result: dict[str, date] = {}
        for code, dt_val in rows:
            if dt_val is None or pd.isna(dt_val):
                continue
            result[str(code)] = (
                dt_val.date()
                if isinstance(dt_val, datetime)
                else (dt_val if isinstance(dt_val, date) else pd.Timestamp(dt_val).date())
            )
        return result

    @staticmethod
    def _coerce_opt_date(value: Any) -> date | None:
        if value is None or pd.isna(value):
            return None
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        return pd.Timestamp(value).date()

    def set_ingestion_state(
        self, stock_code: str, source: str, status: str, rows: int | None = None,
        first_date=None, last_date=None, last_error: str | None = None,
        adjustment_type: str = "raw",
        requested_start_date=None, requested_end_date=None,
    ) -> None:
        """Update status without erasing successful coverage metadata on a later failure."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        adjustment_type = adjustment_type or "raw"
        first_date = self._coerce_opt_date(first_date)
        last_date = self._coerce_opt_date(last_date)
        new_req_start = self._coerce_opt_date(requested_start_date)
        new_req_end = self._coerce_opt_date(requested_end_date)

        merged_req_start: date | None = None
        merged_req_end: date | None = None
        existing = self.conn.execute(
            "SELECT requested_start_date, requested_end_date FROM ingestion_state "
            "WHERE stock_code = ? AND source = ? AND adjustment_type = ?",
            [stock_code, source, adjustment_type],
        ).fetchall()
        old_start: date | None = None
        old_end: date | None = None
        if existing:
            old_start = self._coerce_opt_date(existing[0][0])
            old_end = self._coerce_opt_date(existing[0][1])

        if new_req_start is None or new_req_end is None:
            merged_req_start, merged_req_end = old_start, old_end
        elif old_start is None or old_end is None:
            merged_req_start, merged_req_end = new_req_start, new_req_end
        elif new_req_start <= old_end and new_req_end >= old_start:
            # Overlapping ranges merge directly.
            merged_req_start = min(old_start, new_req_start)
            merged_req_end = max(old_end, new_req_end)
        else:
            # Non-overlapping ranges merge iff zero XHKG trading sessions lie in the gap
            # (e.g., Friday -> Monday across a weekend or holiday closure).
            if new_req_start > old_end:
                gap_lo, gap_hi = old_end + timedelta(days=1), new_req_start - timedelta(days=1)
            else:
                gap_lo, gap_hi = new_req_end + timedelta(days=1), old_start - timedelta(days=1)
            if gap_lo > gap_hi:
                merged_req_start = min(old_start, new_req_start)
                merged_req_end = max(old_end, new_req_end)
            else:
                from ..calendar import get_hkex_calendar

                if not get_hkex_calendar().sessions_in_range(gap_lo, gap_hi, allow_approx=False):
                    merged_req_start = min(old_start, new_req_start)
                    merged_req_end = max(old_end, new_req_end)
                else:
                    merged_req_start, merged_req_end = new_req_start, new_req_end

        self.conn.execute("""
            INSERT INTO ingestion_state (
                stock_code, source, adjustment_type, status, rows, first_date,
                last_date, last_error, updated_at, requested_start_date, requested_end_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (stock_code, source, adjustment_type) DO UPDATE SET
                status = EXCLUDED.status,
                rows = COALESCE(EXCLUDED.rows, ingestion_state.rows),
                first_date = COALESCE(EXCLUDED.first_date, ingestion_state.first_date),
                last_date = COALESCE(EXCLUDED.last_date, ingestion_state.last_date),
                last_error = EXCLUDED.last_error,
                updated_at = EXCLUDED.updated_at,
                requested_start_date = EXCLUDED.requested_start_date,
                requested_end_date = EXCLUDED.requested_end_date
        """, [
            stock_code, source, adjustment_type, status, rows, first_date, last_date,
            last_error, now, merged_req_start, merged_req_end,
        ])

    def get_ingestion_status(
        self, stock_code: str, source: str, adjustment_type: str = "raw"
    ) -> str | None:
        rows = self.conn.execute(
            "SELECT status FROM ingestion_state "
            "WHERE stock_code = ? AND source = ? AND adjustment_type = ?",
            [stock_code, source, adjustment_type or "raw"],
        ).fetchall()
        return rows[0][0] if rows else None

    def query_df(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        return self.conn.execute(sql, params or []).df()

    def clear_table(self, table: str) -> None:
        if table not in {"daily_features", "forward_labels"}:
            raise ValueError(f"table clearing is not allowed: {table}")
        self.conn.execute(f"DELETE FROM {table}")

    def append_frame(self, table: str, frame: pd.DataFrame) -> None:
        if table not in {"daily_features", "forward_labels"}:
            raise ValueError(f"table append is not allowed: {table}")
        if frame.empty:
            return
        cols = [c for c in frame.columns]
        col_list = ", ".join(cols)
        self.conn.register("_append_df", frame[cols])
        try:
            self.conn.execute(f"INSERT INTO {table} ({col_list}) SELECT {col_list} FROM _append_df")
        finally:
            self.conn.unregister("_append_df")

    def replace_derived_table_scope(
        self,
        table: str,
        frame: pd.DataFrame,
        source: str,
        adjustment_type: str = "raw",
        policy_version: str | None = None,
    ) -> int:
        """Transactionally replace one (source, adjustment_type, policy_version) derived slice."""
        if table not in {"daily_features", "forward_labels"}:
            raise ValueError(f"table replacement is not allowed: {table}")
        norm_adj = adjustment_type or "raw"
        norm_policy = normalize_policy_version(source, policy_version)
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(
                f"DELETE FROM {table} WHERE COALESCE(source, 'hk_auto') = ? "
                "AND COALESCE(adjustment_type, 'raw') = ? "
                "AND COALESCE(policy_version, '') = ?",
                [source, norm_adj, norm_policy],
            )
            if not frame.empty:
                data = frame.copy()
                data["source"] = source
                data["adjustment_type"] = norm_adj
                data["policy_version"] = norm_policy
                col_list = ", ".join(data.columns)
                self.conn.register("_scope_df", data)
                try:
                    self.conn.execute(
                        f"INSERT INTO {table} ({col_list}) SELECT {col_list} FROM _scope_df"
                    )
                finally:
                    self.conn.unregister("_scope_df")
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return len(frame)

    def replace_adjusted_daily_bars_scope(
        self,
        frame: pd.DataFrame,
        *,
        adjustment_type: str = "tr_verified",
        source: str = "canonical",
        policy_version: str = "policy_v2",
        allow_empty: bool = False,
    ) -> int:
        """Transactionally replace one non-raw adjusted slice in ``daily_bars``."""
        norm_adj = (adjustment_type or "").strip().lower()
        if not norm_adj or norm_adj == "raw":
            raise ValueError("replace_adjusted_daily_bars_scope refuses empty or 'raw' adjustment_type")
        if frame.empty and not allow_empty:
            raise ValueError("replace_adjusted_daily_bars_scope refuses empty frame unless allow_empty=True")
        norm_policy = normalize_policy_version(source, policy_version)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        columns = [
            "stock_code", "trade_date", "open", "high", "low", "close",
            "volume", "amount", "turnover_rate", "adjustment_type",
            "source", "pulled_at", "provider_used", "currency", "policy_version",
        ]
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(
                "DELETE FROM daily_bars WHERE source = ? AND adjustment_type = ? "
                "AND COALESCE(policy_version, '') = ?",
                [source, norm_adj, norm_policy],
            )
            inserted = 0
            if not frame.empty:
                data = frame.copy()
                data["trade_date"] = pd.to_datetime(data["trade_date"]).dt.date
                data["adjustment_type"] = norm_adj
                data["source"] = source
                data["policy_version"] = norm_policy
                if "pulled_at" not in data.columns:
                    data["pulled_at"] = now
                else:
                    data["pulled_at"] = data["pulled_at"].fillna(now)
                if "currency" not in data.columns:
                    data["currency"] = "HKD"
                if "provider_used" not in data.columns:
                    data["provider_used"] = "tr_verified_qfq"
                data = data.drop_duplicates(["stock_code", "trade_date"], keep="last").reset_index(drop=True)
                data = data[columns]
                self.conn.register("_adj_daily_bars_df", data)
                try:
                    cols_sql = ", ".join(columns)
                    self.conn.execute(
                        f"INSERT INTO daily_bars ({cols_sql}) SELECT {cols_sql} FROM _adj_daily_bars_df"
                    )
                finally:
                    self.conn.unregister("_adj_daily_bars_df")
                inserted = int(len(data))
            self.conn.execute("COMMIT")
            return inserted
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def replace_triple_barrier_scope(
        self,
        frame: pd.DataFrame,
        source: str,
        adjustment_type: str,
        *,
        policy_version: str = "",
        profit_take: float,
        stop_loss: float,
        horizons: tuple[int, ...] | None = None,
        allow_empty: bool = False,
    ) -> int:
        """Transactionally replace one triple_barrier_labels configuration slice."""
        if frame.empty and not allow_empty:
            raise ValueError(
                "replace_triple_barrier_scope refuses empty frame unless allow_empty=True"
            )
        norm_adj = (adjustment_type or "raw").strip().lower()
        norm_policy = normalize_policy_version(source, policy_version)
        pt = float(profit_take)
        sl = float(stop_loss)
        where = (
            "source = ? AND adjustment_type = ? AND COALESCE(policy_version, '') = ? "
            "AND ABS(profit_take - ?) < 1e-9 AND ABS(stop_loss - ?) < 1e-9"
        )
        params: list = [source, norm_adj, norm_policy, pt, sl]
        if horizons:
            h_list = sorted({int(h) for h in horizons})
            ph = ", ".join(["?"] * len(h_list))
            where = f"{where} AND horizon IN ({ph})"
            params.extend(h_list)
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(f"DELETE FROM triple_barrier_labels WHERE {where}", params)
            inserted = 0
            if not frame.empty:
                data = frame.copy()
                data["source"] = source
                data["adjustment_type"] = norm_adj
                data["policy_version"] = norm_policy
                data["profit_take"] = pt
                data["stop_loss"] = sl
                col_list = ", ".join(data.columns)
                self.conn.register("_tb_scope_df", data)
                try:
                    self.conn.execute(
                        f"INSERT INTO triple_barrier_labels ({col_list}) SELECT {col_list} FROM _tb_scope_df"
                    )
                finally:
                    self.conn.unregister("_tb_scope_df")
                inserted = int(len(data))
            self.conn.execute("COMMIT")
            return inserted
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

