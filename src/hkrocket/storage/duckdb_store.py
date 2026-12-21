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

    def _init_schema(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS security_master (
                stock_code VARCHAR PRIMARY KEY, name VARCHAR, board VARCHAR, instrument_type VARCHAR,
                first_seen DATE, last_seen DATE, source VARCHAR, updated_at TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS universe_snapshot (
                stock_code VARCHAR, name VARCHAR, snapshot_date DATE, instrument_type VARCHAR,
                source VARCHAR, universe_mode VARCHAR
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_bars (
                stock_code VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
                volume BIGINT, amount DOUBLE, turnover_rate DOUBLE, adjustment_type VARCHAR,
                source VARCHAR, pulled_at TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_state (
                stock_code VARCHAR, source VARCHAR, status VARCHAR, rows BIGINT, first_date DATE,
                last_date DATE, last_error VARCHAR, updated_at TIMESTAMP,
                PRIMARY KEY (stock_code, source)
            )
        """)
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
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        snap = frame.copy()
        snap["snapshot_date"] = snapshot_date
        snap["source"] = source
        snap["universe_mode"] = universe_mode
        self.conn.register("_universe_df", snap)
        try:
            self.conn.execute("""
                INSERT INTO universe_snapshot
                SELECT stock_code, name, snapshot_date, instrument_type, source, universe_mode FROM _universe_df
            """)
            self.conn.execute("""
                UPDATE security_master AS sm
                SET name = u.name, board = u.board, instrument_type = u.instrument_type,
                    last_seen = ?, source = ?, updated_at = ?
                FROM _universe_df AS u
                WHERE sm.stock_code = u.stock_code
            """, [snapshot_date, source, now])
            self.conn.execute("""
                INSERT INTO security_master
                SELECT u.stock_code, u.name, u.board, u.instrument_type, ?, ?, ?, ?
                FROM _universe_df AS u
                WHERE NOT EXISTS (SELECT 1 FROM security_master sm WHERE sm.stock_code = u.stock_code)
            """, [snapshot_date, snapshot_date, source, now])
        finally:
            self.conn.unregister("_universe_df")

    def get_universe(self, include_unknown: bool = True) -> list[str]:
        if include_unknown:
            rows = self.conn.execute("""
                SELECT stock_code FROM security_master
                WHERE instrument_type IN ('unknown', 'ordinary', 'ordinary_candidate')
                ORDER BY stock_code
            """).fetchall()
        else:
            rows = self.conn.execute("""
                SELECT stock_code FROM security_master
                WHERE instrument_type IN ('ordinary', 'ordinary_candidate') ORDER BY stock_code
            """).fetchall()
        return [row[0] for row in rows]

    def save_bars(self, frame: pd.DataFrame, source: str, adjustment_type: str = "raw") -> int:
        if frame.empty:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        data = frame.copy()
        data["adjustment_type"] = adjustment_type or "raw"
        data["source"] = source
        data["pulled_at"] = now
        fields = [
            "stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount",
            "turnover_rate", "adjustment_type", "source", "pulled_at",
        ]
        data = data[fields]
        data = data.sort_values(["stock_code", "trade_date"]).drop_duplicates(
            ["stock_code", "trade_date"], keep="last"
        )
        self.conn.register("_bars_df", data)
        try:
            for code in data["stock_code"].unique().tolist():
                minimum = data.loc[data.stock_code == code, "trade_date"].min()
                self.conn.execute("""
                    DELETE FROM daily_bars
                    WHERE stock_code = ? AND source = ? AND adjustment_type = ? AND trade_date >= ?
                """, [code, source, adjustment_type or "raw", minimum])
            self.conn.execute("INSERT INTO daily_bars SELECT * FROM _bars_df")
        finally:
            self.conn.unregister("_bars_df")
        return len(data)

    def latest_bar_date(self, stock_code: str, source: str, adjustment_type: str = "raw"):
        row = self.conn.execute("""
            SELECT MAX(trade_date) FROM daily_bars
            WHERE stock_code = ? AND source = ? AND adjustment_type = ?
        """, [stock_code, source, adjustment_type]).fetchone()
        return row[0] if row else None

    def set_ingestion_state(
        self, stock_code: str, source: str, status: str, rows: int = 0,
        first_date=None, last_date=None, last_error: str | None = None,
    ) -> None:
        self.conn.execute("""
            INSERT OR REPLACE INTO ingestion_state
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            stock_code, source, status, rows, first_date, last_date, last_error,
            datetime.now(timezone.utc).replace(tzinfo=None),
        ])

    def get_ingestion_status(self, stock_code: str, source: str) -> str | None:
        row = self.conn.execute(
            "SELECT status FROM ingestion_state WHERE stock_code = ? AND source = ?",
            [stock_code, source],
        ).fetchone()
        return row[0] if row else None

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
