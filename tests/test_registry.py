import pandas as pd

from hkrocket.ingestion.registry import (
    import_webbsite_quotes,
    import_webbsite_registry,
    normalize_webbsite_quotes,
    normalize_webbsite_registry,
)
from hkrocket.storage.duckdb_store import DuckDBStore


def _registry_frame():
    return pd.DataFrame(
        {
            "id": ["1001", "1002", "1003"],
            "issueID": ["501", "502", "503"],
            "stockCode": ["00001", "00001", "00388"],
            "stockExID": ["1", "1", "20"],
            "firstTradeDate": ["1994-01-03", "2010-05-12", "2008-01-02"],
            "finalTradeDate": ["2005-08-18", "", ""],
            "delistDate": ["2005-08-19", "", ""],
            "reasonID": ["2", "", ""],
            "2ndCtr": ["0", "false", "1"],
            "ISIN": ["HK0000000001", "HK0000000002", "HK0000000003"],
            "SEDOL": ["1234567", "2345678", "3456789"],
            "issuer": ["901", "902", "903"],
            "issuer_name": ["Old Company", "New Company", "GEM Company"],
            "typeID": ["10", "10", "10"],
            "security_type": ["Ordinary share", "Ordinary share", "Ordinary share"],
        }
    )


def test_normalize_webbsite_registry_keeps_recycled_stock_codes_separate():
    result = normalize_webbsite_registry(_registry_frame())
    assert result["listing_id"].tolist() == [1001, 1002, 1003]
    assert result["issue_id"].tolist() == [501, 502, 503]
    assert result["stock_code"].tolist() == ["00001", "00001", "00388"]
    assert result["second_counter"].tolist() == [False, False, True]
    assert result["first_trade_date"].iloc[0] == pd.Timestamp("1994-01-03").date()
    assert pd.isna(result["delist_date"].iloc[1])


def test_store_historical_registry_uses_listing_id_not_stock_code(tmp_path):
    frame = normalize_webbsite_registry(_registry_frame())
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        assert store.save_historical_security_listings(frame, source="webbsite_ccby") == 3
        result = store.query_df(
            """
            SELECT issue_id, stock_code, first_trade_date, delist_date
            FROM historical_security_listing
            WHERE stock_code = '00001'
            ORDER BY first_trade_date
            """
        )
        assert result["issue_id"].tolist() == [501, 502]
        assert result["stock_code"].tolist() == ["00001", "00001"]
        assert len(result) == 2


def test_registry_upsert_replaces_only_incoming_listing_ids(tmp_path):
    frame = normalize_webbsite_registry(_registry_frame())
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        store.save_historical_security_listings(frame, source="webbsite_ccby")
        changed = frame.iloc[[0]].copy()
        changed["issuer_name"] = "Corrected Old Company"
        store.save_historical_security_listings(changed, source="webbsite_ccby")
        rows = store.query_df(
            "SELECT listing_id, issuer_name FROM historical_security_listing "
            "ORDER BY listing_id"
        )
        assert rows["listing_id"].tolist() == [1001, 1002, 1003]
        assert rows["issuer_name"].tolist() == [
            "Corrected Old Company", "New Company", "GEM Company"
        ]


def test_import_webbsite_registry_dry_run_does_not_write_to_database(tmp_path):
    csv_path = tmp_path / "webbsite_registry.csv"
    _registry_frame().to_csv(csv_path, index=False)
    settings = type(
        "SettingsStub",
        (),
        {"db_path": tmp_path / "research.duckdb", "raw_dir": tmp_path / "raw"},
    )()
    result = import_webbsite_registry(settings, csv_path, dry_run=True)
    assert result == {"rows": 3, "issues": 3, "listing_ids": 3, "recycled_codes": 1}
    assert not (tmp_path / "research.duckdb").exists()


def test_registry_requires_stable_ids_and_exchange_id():
    bad = pd.DataFrame({"stockCode": ["00001"], "issueID": ["123"]})
    try:
        normalize_webbsite_registry(bad)
    except ValueError as exc:
        assert "listing_id" in str(exc)
        assert "stock_exchange_id" in str(exc)
    else:
        raise AssertionError("missing stable listing IDs should be rejected")


def _webbsite_quotes_frame():
    return pd.DataFrame(
        {
            "atDate": ["2024-01-03", "2024-01-02"],
            "settleDate": ["2024-01-05", "2024-01-04"],
            "susp": ["0", "1"],
            "closing": ["1.20000", "1.10000"],
            "bid": ["1.19000", "1.08000"],
            "ask": ["1.21000", "1.12000"],
            "low": ["1.15000", "1.00000"],
            "high": ["1.25000", "1.15000"],
            "vol": ["10,000", "0"],
            "turn": ["12,000", "0"],
            "vwap": ["1.20000", "0"],
            "adjClose": ["0.60000", "0.55000"],
            "adjBid": ["0.59500", "0.54000"],
            "adjAsk": ["0.60500", "0.56000"],
            "adjLow": ["0.57500", "0"],
            "adjHigh": ["0.62500", "0.57500"],
            "adjVol": ["20,000", "0"],
            "adjVWAP": ["0.60000", "0"],
            "totalRet": ["", "-0.08333"],
        }
    )


def test_normalize_webbsite_quotes_preserves_raw_adjusted_and_suspension_fields():
    result = normalize_webbsite_quotes(_webbsite_quotes_frame(), issue_id=3601)
    assert result["issue_id"].tolist() == [3601, 3601]
    assert result["trade_date"].tolist() == [
        pd.Timestamp("2024-01-02").date(),
        pd.Timestamp("2024-01-03").date(),
    ]
    assert result["suspended"].tolist() == [True, False]
    assert result["volume"].tolist() == [0, 10000]
    assert result["turnover_value"].tolist() == [0, 12000]
    assert result["adj_close"].tolist() == [0.55, 0.60]
    assert result["source_total_return"].iloc[0] == -0.08333
    assert pd.isna(result["adj_close_return_1d"].iloc[0])
    assert abs(result["adj_close_return_1d"].iloc[1] - (0.60 / 0.55 - 1.0)) < 1e-9
    assert "open" not in result.columns


def test_store_webbsite_quotes_by_issue_id_and_never_fabricates_open(tmp_path):
    quotes = normalize_webbsite_quotes(_webbsite_quotes_frame(), issue_id=3601)
    with DuckDBStore(tmp_path / "research.duckdb", tmp_path / "raw") as store:
        assert store.save_historical_security_quotes(quotes) == 2
        result = store.query_df(
            "SELECT issue_id, trade_date, close, high, low, turnover_value, adj_close "
            "FROM historical_security_quote ORDER BY trade_date"
        )
        assert result["issue_id"].tolist() == [3601, 3601]
        assert result["close"].tolist() == [1.1, 1.2]
        columns = store.query_df("PRAGMA table_info('historical_security_quote')")["name"].tolist()
        assert "open" not in columns


def test_import_webbsite_quotes_dry_run_reports_date_range_and_zero_open_rows(tmp_path):
    csv_path = tmp_path / "pricesd3601.csv"
    _webbsite_quotes_frame().to_csv(csv_path, index=False)
    settings = type(
        "SettingsStub",
        (),
        {"db_path": tmp_path / "research.duckdb", "raw_dir": tmp_path / "raw"},
    )()
    summary = import_webbsite_quotes(settings, csv_path, issue_id=3601, dry_run=True)
    assert summary["rows"] == 2
    assert summary["issue_id"] == 3601
    assert summary["first_date"] == "2024-01-02"
    assert summary["last_date"] == "2024-01-03"
    assert summary["open_rows"] == 0
    assert not (tmp_path / "research.duckdb").exists()



def test_suspended_quote_does_not_distort_next_adjusted_close_return():
    frame = pd.DataFrame({
        "atDate": ["2024-01-02", "2024-01-03", "2024-01-04"],
        "susp": ["0", "1", "0"],
        "closing": ["1.0", "1.0", "1.2"],
        "adjClose": ["1.0", "0", "1.2"],
    })
    result = normalize_webbsite_quotes(frame, issue_id=9001)
    assert pd.isna(result.loc[1, "adj_close_return_1d"])
    assert abs(result.loc[2, "adj_close_return_1d"] - 0.20) < 1e-9
