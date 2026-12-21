from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


class DuckDBStore:
    """Local analytical store. Provider responses are archived separately."""

    def __init__(self, db_path: str | Path, raw_dir: str | Path) -> None:
        self.db_path = Path(db_path)
        self.raw_dir = Path(raw_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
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
                updated_at TIMESTAMP,
                PRIMARY KEY (stock_code, source, adjustment_type)
            )
        """)

    def _migrate_ingestion_state(self) -> None:
        columns = {
            row[1] for row in self.conn.execute("PRAGMA table_info('ingestion_state')").fetchall()
        }
        if "adjustment_type" in columns:
            return

        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute("ALTER TABLE ingestion_state RENAME TO ingestion_state_legacy")
            self._create_ingestion_state_table()
            self.conn.execute("""
                INSERT INTO ingestion_state (
                    stock_code, source, adjustment_type, status, rows, first_date,
                    last_date, last_error, updated_at
                )
                SELECT stock_code, source, 'raw', status, rows, first_date,
                       last_date, last_error, updated_at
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
                source VARCHAR, pulled_at TIMESTAMP, provider_used VARCHAR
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
        self._ensure_column("universe_snapshot", "security_category", "VARCHAR")
        self._ensure_column("universe_snapshot", "board_lot", "BIGINT")
        self._ensure_column("universe_snapshot", "isin", "VARCHAR")
        self._ensure_column("universe_snapshot", "currency", "VARCHAR")
        self._ensure_column("daily_bars", "provider_used", "VARCHAR")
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
                feature_version VARCHAR
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS forward_labels (
                stock_code VARCHAR, signal_date DATE, horizon INTEGER, entry_date DATE, entry_price DOUBLE,
                mfe DOUBLE, mae DOUBLE, days_to_20pct INTEGER, days_to_30pct INTEGER, days_to_50pct INTEGER,
                label_status VARCHAR, price_basis VARCHAR
            )
        """)

    def save_raw_frame(self, frame: pd.DataFrame, relative_path: str) -> str:
        path = self.raw_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        return str(path)

    def save_raw_json(self, payload: dict[str, Any], relative_path: str) -> str:
        path = self.raw_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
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
                    last_seen = ?, source = ?, updated_at = ?
                FROM _universe_df AS u
                WHERE sm.stock_code = u.stock_code
            """, [snapshot_date, source, now])
            self.conn.execute("""
                INSERT INTO security_master (
                    stock_code, name, board, instrument_type, first_seen, last_seen, source,
                    updated_at, security_category, board_lot, isin, currency
                )
                SELECT
                    u.stock_code, u.name, u.board, u.instrument_type, ?, ?, ?, ?,
                    u.security_category, u.board_lot, u.isin, u.currency
                FROM _universe_df AS u
                WHERE NOT EXISTS (SELECT 1 FROM security_master sm WHERE sm.stock_code = u.stock_code)
            """, [snapshot_date, snapshot_date, source, now])
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self.conn.unregister("_universe_df")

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
    ) -> int:
        """Atomically upsert only dates actually returned in this batch.

        Exact-key replacement is safer than deleting a min/max date range: an incomplete
        provider response must not erase valid dates missing from that response.
        """
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        normalized_adjustment = adjustment_type or "raw"
        data = frame.copy()
        data["adjustment_type"] = normalized_adjustment
        data["source"] = source
        data["pulled_at"] = now
        data["provider_used"] = provider_used or source
        fields = [
            "stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount",
            "turnover_rate", "adjustment_type", "source", "pulled_at", "provider_used",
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
                )
            """)
            self.conn.execute("""
                INSERT INTO daily_bars (
                    stock_code, trade_date, open, high, low, close, volume, amount,
                    turnover_rate, adjustment_type, source, pulled_at, provider_used
                )
                SELECT
                    stock_code, trade_date, open, high, low, close, volume, amount,
                    turnover_rate, adjustment_type, source, pulled_at, provider_used
                FROM _bars_df
            """)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self.conn.unregister("_bars_df")
        return len(data)

    def latest_bar_date(self, stock_code: str, source: str, adjustment_type: str = "raw"):
        rows = self.conn.execute("""
            SELECT MAX(trade_date) FROM daily_bars
            WHERE stock_code = ? AND source = ? AND adjustment_type = ?
        """, [stock_code, source, adjustment_type or "raw"]).fetchall()
        return rows[0][0] if rows else None

    def set_ingestion_state(
        self, stock_code: str, source: str, status: str, rows: int | None = None,
        first_date=None, last_date=None, last_error: str | None = None,
        adjustment_type: str = "raw",
    ) -> None:
        """Update status without erasing successful coverage metadata on a later failure."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        adjustment_type = adjustment_type or "raw"
        self.conn.execute("""
            INSERT INTO ingestion_state
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (stock_code, source, adjustment_type) DO UPDATE SET
                status = EXCLUDED.status,
                rows = COALESCE(EXCLUDED.rows, ingestion_state.rows),
                first_date = COALESCE(EXCLUDED.first_date, ingestion_state.first_date),
                last_date = COALESCE(EXCLUDED.last_date, ingestion_state.last_date),
                last_error = EXCLUDED.last_error,
                updated_at = EXCLUDED.updated_at
        """, [
            stock_code, source, adjustment_type, status, rows, first_date, last_date, last_error, now,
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
        self.conn.register("_append_df", frame)
        try:
            self.conn.execute(f"INSERT INTO {table} SELECT * FROM _append_df")
        finally:
            self.conn.unregister("_append_df")
