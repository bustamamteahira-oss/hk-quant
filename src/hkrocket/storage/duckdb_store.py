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
                feature_version VARCHAR, source VARCHAR, adjustment_type VARCHAR
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS forward_labels (
                stock_code VARCHAR, signal_date DATE, horizon INTEGER, entry_date DATE, entry_price DOUBLE,
                mfe DOUBLE, mae DOUBLE, days_to_20pct INTEGER, days_to_30pct INTEGER, days_to_50pct INTEGER,
                label_status VARCHAR, price_basis VARCHAR, source VARCHAR, adjustment_type VARCHAR
            )
        """)
        self._ensure_column("daily_features", "source", "VARCHAR")
        self._ensure_column("daily_features", "adjustment_type", "VARCHAR")
        self._ensure_column("forward_labels", "source", "VARCHAR")
        self._ensure_column("forward_labels", "adjustment_type", "VARCHAR")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS trading_calendar (
                exchange VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                session_index INTEGER NOT NULL,
                prev_trade_date DATE,
                next_trade_date DATE,
                PRIMARY KEY (exchange, trade_date)
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS provider_daily_bars (
                provider_name VARCHAR NOT NULL,
                stock_code VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                adjustment_type VARCHAR NOT NULL DEFAULT 'raw',
                currency VARCHAR DEFAULT 'HKD',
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
                logical_source VARCHAR,
                pulled_at TIMESTAMP NOT NULL,
                PRIMARY KEY (provider_name, stock_code, trade_date, adjustment_type)
            )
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
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS cross_source_audit (
                stock_code VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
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
                PRIMARY KEY (stock_code, trade_date)
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS canonical_daily_bars (
                stock_code VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                adjustment_type VARCHAR NOT NULL DEFAULT 'raw',
                currency VARCHAR NOT NULL DEFAULT 'HKD',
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
                amount_provider VARCHAR,
                selection_reason VARCHAR NOT NULL,
                built_at TIMESTAMP NOT NULL,
                PRIMARY KEY (stock_code, trade_date, adjustment_type)
            )
        """)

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
        *,
        currency: str | None = None,
        raw_file_path: str | None = None,
        mirror_provider_table: bool = True,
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
        data = frame.copy()
        data["adjustment_type"] = normalized_adjustment
        data["source"] = source
        data["pulled_at"] = now
        data["provider_used"] = actual_provider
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
        if mirror_provider_table:
            self.save_provider_bars(
                frame,
                provider_name=actual_provider,
                adjustment_type=normalized_adjustment,
                currency=currency or "HKD",
                raw_file_path=raw_file_path,
                logical_source=source,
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
        columns = ["exchange", "trade_date", "session_index", "prev_trade_date", "next_trade_date"]
        return self._upsert_frame(
            "trading_calendar", frame, columns, ["exchange", "trade_date"], "_calendar_df"
        )

    def save_provider_bars(
        self,
        frame: pd.DataFrame,
        provider_name: str,
        adjustment_type: str = "raw",
        currency: str = "HKD",
        raw_file_path: str | None = None,
        logical_source: str | None = None,
    ) -> int:
        """Persist immutable provider-specific daily observations keyed by provider identity."""
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        data = frame.copy()
        data["provider_name"] = provider_name
        data["adjustment_type"] = adjustment_type or "raw"
        if "currency" not in data.columns or data["currency"].isna().all():
            data["currency"] = currency or "HKD"
        else:
            data["currency"] = data["currency"].fillna(currency or "HKD")
        if "raw_file_path" not in data.columns:
            data["raw_file_path"] = raw_file_path
        elif raw_file_path is not None:
            data["raw_file_path"] = data["raw_file_path"].fillna(raw_file_path)
        data["logical_source"] = logical_source or provider_name
        data["pulled_at"] = now
        columns = [
            "provider_name", "stock_code", "trade_date", "adjustment_type", "currency",
            "open", "high", "low", "close", "adj_close", "volume", "amount",
            "turnover_rate", "suspended", "raw_file_path", "logical_source", "pulled_at",
        ]
        return self._upsert_frame(
            "provider_daily_bars",
            data,
            columns,
            ["provider_name", "stock_code", "trade_date", "adjustment_type"],
            "_provider_bars_df",
        )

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
        if "audited_at" not in data.columns:
            data["audited_at"] = now
        else:
            data["audited_at"] = data["audited_at"].fillna(now)
        columns = [
            "stock_code", "trade_date", "is_hkex_session", "providers_present",
            "provider_count", "official_suspended", "close_min", "close_max",
            "close_rel_spread", "volume_min", "volume_max", "amount_min", "amount_max",
            "amount_rel_spread", "conflict_type", "conflict_detail", "audited_at",
        ]
        return self._upsert_frame(
            "cross_source_audit",
            data,
            columns,
            ["stock_code", "trade_date"],
            "_xsource_audit_df",
        )

    def save_canonical_bars(
        self, frame: pd.DataFrame, *, sync_to_daily_bars: bool = True
    ) -> int:
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        data = frame.copy()
        if "built_at" not in data.columns:
            data["built_at"] = now
        else:
            data["built_at"] = data["built_at"].fillna(now)
        if "adjustment_type" not in data.columns:
            data["adjustment_type"] = "raw"
        columns = [
            "stock_code", "trade_date", "adjustment_type", "currency",
            "open", "high", "low", "close", "volume", "amount", "turnover_rate",
            "suspended", "is_zero_trade", "is_odd_lot_only", "nominal_close_outside_hl",
            "primary_provider", "amount_provider", "selection_reason", "built_at",
        ]
        saved = self._upsert_frame(
            "canonical_daily_bars",
            data,
            columns,
            ["stock_code", "trade_date", "adjustment_type"],
            "_canonical_bars_df",
        )
        if sync_to_daily_bars:
            not_suspended = ~data["suspended"].fillna(False).astype(bool)
            has_ohlcv = data[["open", "high", "low", "close", "volume"]].notna().all(axis=1)
            eligible = data.loc[not_suspended & has_ohlcv].copy()
            if not eligible.empty:
                for adj_type, grp in eligible.groupby("adjustment_type", sort=False):
                    # Delete and replace exact keys in daily_bars under source='canonical'
                    # without mirroring canonical back into provider_daily_bars.
                    now_ts = datetime.now(timezone.utc).replace(tzinfo=None)
                    bar_rows = grp[
                        ["stock_code", "trade_date", "open", "high", "low", "close",
                         "volume", "amount", "turnover_rate", "primary_provider"]
                    ].copy()
                    bar_rows = bar_rows.rename(columns={"primary_provider": "provider_used"})
                    bar_rows["adjustment_type"] = str(adj_type or "raw")
                    bar_rows["source"] = "canonical"
                    bar_rows["pulled_at"] = now_ts
                    self._upsert_frame(
                        "daily_bars",
                        bar_rows,
                        [
                            "stock_code", "trade_date", "open", "high", "low", "close",
                            "volume", "amount", "turnover_rate", "adjustment_type",
                            "source", "pulled_at", "provider_used",
                        ],
                        ["stock_code", "trade_date", "source", "adjustment_type"],
                        "_canon_daily_df",
                    )
        return saved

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
        cols = [c for c in frame.columns]
        col_list = ", ".join(cols)
        self.conn.register("_append_df", frame[cols])
        try:
            self.conn.execute(f"INSERT INTO {table} ({col_list}) SELECT {col_list} FROM _append_df")
        finally:
            self.conn.unregister("_append_df")

    def replace_derived_table_scope(
        self, table: str, frame: pd.DataFrame, source: str, adjustment_type: str = "raw"
    ) -> int:
        """Transactionally replace only one (source, adjustment_type) slice of a derived table."""
        if table not in {"daily_features", "forward_labels"}:
            raise ValueError(f"table replacement is not allowed: {table}")
        norm_adj = adjustment_type or "raw"
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(
                f"DELETE FROM {table} WHERE COALESCE(source, 'hk_auto') = ? "
                "AND COALESCE(adjustment_type, 'raw') = ?",
                [source, norm_adj],
            )
            if not frame.empty:
                data = frame.copy()
                data["source"] = source
                data["adjustment_type"] = norm_adj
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
