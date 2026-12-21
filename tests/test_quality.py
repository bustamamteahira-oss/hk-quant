from pathlib import Path

from hkrocket.ingestion.quality import audit_bars


def test_audit_bars_handles_empty_database(tmp_path: Path):
    settings = type(
        "SettingsStub",
        (),
        {
            "db_path": tmp_path / "research.duckdb",
            "raw_dir": tmp_path / "raw",
            "reports_dir": tmp_path / "reports",
            "adjustment": "raw",
            "universe_mode": "current_survivors_backfill",
        },
    )()
    summary = audit_bars(settings, source="hk_auto")
    assert summary["rows"] == 0
    assert summary["securities"] == 0
    assert summary["invalid_ohlc_rows"] == 0
    report = (settings.reports_dir / "data_quality_latest.md").read_text()
    assert "Rows: 0" in report
    assert "Invalid OHLC rows: 0" in report
