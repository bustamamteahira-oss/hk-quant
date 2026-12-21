import pandas as pd
import pytest

pytest.importorskip("duckdb")

from hkrocket.storage.duckdb_store import DuckDBStore


def test_store_universe_bars_and_ingestion_state(tmp_path):
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        universe = pd.DataFrame({
            "stock_code": ["00001"], "name": ["Test Holdings"],
            "board": ["unknown"], "instrument_type": ["ordinary_candidate"],
        })
        store.save_universe(universe, pd.Timestamp("2024-01-02").date(), "test", "current_survivors_backfill")
        assert store.get_universe() == ["00001"]

        bars = pd.DataFrame({
            "stock_code": ["00001"], "trade_date": [pd.Timestamp("2024-01-02").date()],
            "open": [1.0], "high": [1.2], "low": [0.9], "close": [1.1],
            "volume": [1000], "amount": [1100.0], "turnover_rate": [None],
        })
        assert store.save_bars(bars, "test") == 1
        assert store.latest_bar_date("00001", "test").isoformat() == "2024-01-02"
        store.set_ingestion_state("00001", "test", "success", rows=1)
        assert store.get_ingestion_status("00001", "test") == "success"
