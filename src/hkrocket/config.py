from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    db_path: Path = Path("data/research.duckdb")
    raw_dir: Path = Path("data/raw")
    reports_dir: Path = Path("reports")
    request_interval_seconds: float = 1.0
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0
    default_start_date: str = "2000-01-01"
    adjustment: str = ""
    universe_mode: str = "current_survivors_backfill"


def hong_kong_today():
    """Return the current calendar date in the Hong Kong market timezone."""
    return datetime.now(ZoneInfo("Asia/Hong_Kong")).date()


def load_settings(path: str | Path | None = None) -> Settings:
    """Load .env and YAML defaults, then apply environment overrides."""
    load_dotenv()
    payload: dict = {}
    config_path = Path(path) if path else Path("config/settings.yaml")
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}

    data = payload.get("data", {})
    provider = payload.get("provider", {})
    project = payload.get("project", {})
    data_dir = Path(os.getenv("HKROCKET_DATA_DIR", data.get("directory", "./data")))
    db_path = Path(os.getenv("HKROCKET_DB_PATH", data.get("database", str(data_dir / "research.duckdb"))))
    return Settings(
        data_dir=data_dir,
        db_path=db_path,
        raw_dir=Path(data.get("raw_directory", str(data_dir / "raw"))),
        reports_dir=Path(data.get("reports_directory", "./reports")),
        request_interval_seconds=float(os.getenv("HKROCKET_REQUEST_INTERVAL", provider.get("request_interval_seconds", 1.0))),
        max_retries=int(provider.get("max_retries", 3)),
        retry_backoff_seconds=float(provider.get("retry_backoff_seconds", 2.0)),
        default_start_date=str(provider.get("default_start_date", "2000-01-01")),
        adjustment=str(provider.get("adjustment", "")),
        universe_mode=str(project.get("universe_mode", "current_survivors_backfill")),
    )
