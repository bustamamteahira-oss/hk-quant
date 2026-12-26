from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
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
    request_interval_seconds: float = 2.0
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0
    default_start_date: str = "2007-01-02"
    default_source: str = "auto"
    adjustment: str = ""
    universe_mode: str = "current_survivors_backfill"
    rolling_windows: tuple[int, ...] = (20, 60)
    horizons: tuple[int, ...] = (10, 20, 30)
    event_cooldown_sessions: int = 10
    max_entry_session_gap: int = 5
    min_window_coverage: float = 1.0


def hong_kong_now() -> datetime:
    """Return the current datetime in the Hong Kong market timezone."""
    return datetime.now(ZoneInfo("Asia/Hong_Kong"))


def hong_kong_today() -> date:
    """Return the current calendar date in the Hong Kong market timezone."""
    return hong_kong_now().date()


def completed_hk_date(
    now_hk: datetime | None = None,
    cutoff_hour: int | None = None,
    cutoff_minute: int | None = None,
    *,
    cas_buffer_minutes: int | None = None,
) -> date:
    """Return the latest completed XHKG trading date.

    By default uses authoritative ``exchange_calendars:XHKG`` session close
    times plus ``DEFAULT_CAS_BUFFER_MINUTES`` (10 min) so half-day sessions
    (12:00 HKT -> 12:10 HKT) and full-day sessions (16:00 HKT -> 16:10 HKT)
    match the freshness guard. Passing ``cutoff_hour`` or ``cutoff_minute``
    explicitly preserves a fixed HKT wall-clock cutoff.
    """
    from .calendar import DEFAULT_CAS_BUFFER_MINUTES, get_hkex_calendar

    ts = now_hk if now_hk is not None else hong_kong_now()
    if ts.tzinfo is not None:
        ts = ts.astimezone(ZoneInfo("Asia/Hong_Kong"))
    cal = get_hkex_calendar()
    if cutoff_hour is None and cutoff_minute is None:
        buf = DEFAULT_CAS_BUFFER_MINUTES if cas_buffer_minutes is None else int(cas_buffer_minutes)
        return cal.latest_closed_session(now_hk=ts, cas_buffer_minutes=buf)

    eff_hour = 16 if cutoff_hour is None else int(cutoff_hour)
    eff_min = 30 if cutoff_minute is None else int(cutoff_minute)
    cap = ts.date() - timedelta(days=1) if (ts.hour, ts.minute) < (eff_hour, eff_min) else ts.date()
    sessions = cal.sessions_in_range(cap - timedelta(days=30), cap, allow_approx=False)
    if not sessions:
        raise RuntimeError(f"No authoritative XHKG trading sessions found in range [{cap - timedelta(days=30)}, {cap}]")
    return sessions[-1]


def load_settings(path: str | Path | None = None) -> Settings:
    """Load .env and YAML defaults, then apply environment overrides."""
    load_dotenv()
    payload: dict = {}
    config_path = Path(path) if path else Path("config/settings.yaml")
    if path is not None and not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}

    data = payload.get("data", {})
    provider = payload.get("provider", {})
    project = payload.get("project", {})
    features = payload.get("features", {})

    env_data_dir = os.getenv("HKROCKET_DATA_DIR") or None
    data_dir = Path(env_data_dir or data.get("directory", "./data"))
    # An explicit data-root override relocates all default data files together.
    db_default = data_dir / "research.duckdb" if env_data_dir else data.get("database", data_dir / "research.duckdb")
    raw_default = data_dir / "raw" if env_data_dir else data.get("raw_directory", data_dir / "raw")
    db_path = Path(os.getenv("HKROCKET_DB_PATH") or db_default)
    raw_dir = Path(os.getenv("HKROCKET_RAW_DIR") or raw_default)
    reports_default = data_dir / "reports" if env_data_dir else data.get("reports_directory", "./reports")

    rolling_windows = tuple(sorted({int(value) for value in features.get("rolling_windows", [20, 60])}))
    unsupported_windows = set(rolling_windows) - {20, 60}
    if not rolling_windows or unsupported_windows:
        raise ValueError(
            f"rolling_windows currently supports only 20 and 60; unsupported={sorted(unsupported_windows)}"
        )
    horizons = tuple(sorted({int(value) for value in features.get("horizons", [10, 20, 30])}))
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("features.horizons must contain positive integers")
    event_cooldown = int(features.get("event_cooldown_sessions", 10))
    if event_cooldown < 1:
        raise ValueError("features.event_cooldown_sessions must be >= 1")
    max_entry_session_gap = int(features.get("max_entry_session_gap", 5))
    if max_entry_session_gap < 1:
        raise ValueError("features.max_entry_session_gap must be >= 1")
    min_window_coverage = float(features.get("min_window_coverage", 1.0))
    if not (0.0 < min_window_coverage <= 1.0):
        raise ValueError("features.min_window_coverage must be in (0.0, 1.0]")

    return Settings(
        data_dir=data_dir,
        db_path=db_path,
        raw_dir=raw_dir,
        reports_dir=Path(os.getenv("HKROCKET_REPORTS_DIR") or reports_default),
        request_interval_seconds=float(os.getenv("HKROCKET_REQUEST_INTERVAL") or provider.get("request_interval_seconds", 2.0)),
        max_retries=int(provider.get("max_retries", 3)),
        retry_backoff_seconds=float(provider.get("retry_backoff_seconds", 2.0)),
        default_start_date=str(provider.get("default_start_date", "2007-01-02")),
        default_source=str(project.get("default_source", "auto")),
        adjustment=str(provider.get("adjustment", "")),
        universe_mode=str(project.get("universe_mode", "current_survivors_backfill")),
        rolling_windows=rolling_windows,
        horizons=horizons,
        event_cooldown_sessions=event_cooldown,
        max_entry_session_gap=max_entry_session_gap,
        min_window_coverage=min_window_coverage,
    )
