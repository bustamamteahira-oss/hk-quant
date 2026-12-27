from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from .adjustment import build_adjusted_bars
from .calendar import HKEXCalendar
from .config import hong_kong_today, load_settings
from .data_product import export_data_product
from .features.price_volume import build_features
from .ingestion import (
    audit_bars,
    backfill_bars,
    create_validation_batch,
    import_webbsite_quotes,
    import_webbsite_registry,
    read_codes_file,
    reconcile_bars,
    sync_hkex_quotations,
    sync_sina_factors,
    sync_universe,
    update_daily,
)
from .ingestion.common import normalize_source_name, provider_storage_name
from .ingestion.validation import validate_candidate_codes
from .labels.mfe_mae import build_labels, price_basis_label
from .labels.triple_barrier import build_triple_barrier_labels
from .providers.base import RateLimitError
from .research.daily_monitor import (
    DEFAULT_TRACKED_RULES,
    merge_paper_track_ledgers,
    run_daily_scan,
    update_paper_track,
)
from .research.event_study import run_event_study, write_event_study_report
from .research.monte_carlo import run_monte_carlo_search
from .research.surge_study import run_surge_study
from .research.touch_study import run_touch_study
from .storage.duckdb_store import DuckDBStore, normalize_policy_version
from .web.server import run_server


SOURCE_CHOICES = [
    "auto", "tencent", "yahoo", "yahoo_finance", "tickflow", "sina", "akshare_sina",
    "eastmoney", "akshare", "akshare_eastmoney", "stooq", "stooq_archive",
    "369", "provider_369", "canonical",
]


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hkrocket",
        description="Hong Kong microcap daily-bar ingestion and event research toolkit",
    )
    parser.add_argument("--config", default=None, help="YAML config path")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    universe = sub.add_parser("sync-universe", help="Fetch and store current HK stock list")
    universe.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    universe.add_argument("--dry-run", action="store_true")

    hkex_q = sub.add_parser(
        "sync-hkex-quotations",
        help="Download or import official HKEX Daily Quotations HTML reports (Main Board & GEM)",
    )
    hkex_q.add_argument("--start", type=_date, default=None)
    hkex_q.add_argument("--end", type=_date, default=None)
    hkex_q.add_argument("--from-dir", default=None, help="Import archived local .htm files instead of downloading")
    hkex_q.add_argument("--boards", default="main,gem", help="Comma-separated boards: main,gem")
    hkex_q.add_argument("--codes-file", default=None, help="Optional CSV manifest to filter saved rows")
    hkex_q.add_argument("--force", action="store_true")
    hkex_q.add_argument("--dry-run", action="store_true")

    factors = sub.add_parser(
        "sync-factors",
        help="Fetch or reparse Sina HK corporate-action adjustment factor series (hfq/qfq)",
    )
    factors.add_argument("--codes-file", default=None)
    factors.add_argument(
        "--from-dir",
        default=None,
        help="Reparse archived local *_qfq.js / *_hfq.js files offline instead of fetching",
    )
    factors.add_argument("--limit", type=int, default=None)
    factors.add_argument("--allow-unlisted", action="store_true")
    factors.add_argument("--dry-run", action="store_true")

    backfill = sub.add_parser("backfill-bars", help="Backfill daily bars with resume support")
    backfill.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    backfill.add_argument("--start", type=_date, default=None)
    backfill.add_argument("--end", type=_date, default=None)
    backfill.add_argument("--limit", type=int, default=None)
    backfill.add_argument("--exclude-unknown", action="store_true", help="Use only classified ordinary candidates")
    backfill.add_argument("--force", action="store_true")
    backfill.add_argument("--retry-failed", action="store_true")
    backfill.add_argument("--codes-file", default=None, help="CSV manifest with a stock_code column")
    backfill.add_argument("--allow-unlisted", action="store_true", help="Allow review_required or unlisted codes in --codes-file")
    backfill.add_argument("--dry-run", action="store_true")

    batch = sub.add_parser(
        "prepare-validation-batch",
        help="Create a reproducible, board-stratified ordinary-equity validation manifest",
    )
    batch.add_argument("--size", type=int, default=50)
    batch.add_argument("--seed", type=int, default=20261222)
    batch.add_argument("--output", default=None)
    batch.add_argument("--include-existing-bars", action="store_true")
    batch.add_argument("--existing-source", default="hk_auto", help="Exclude securities already in this source (or 'any')")
    batch.add_argument("--dry-run", action="store_true")

    update = sub.add_parser("update-daily", help="Refresh current universe and recent bars")
    update.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    update.add_argument("--lookback-days", type=int, default=10)
    update.add_argument("--dry-run", action="store_true")

    audit = sub.add_parser("audit-bars", help="Write bar coverage and data-quality reports")
    audit.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    audit.add_argument("--adjustment", default=None, help="Adjustment basis (defaults to config: raw)")
    audit.add_argument("--policy-version", default=None, help="Canonical policy version (canonical source only)")
    audit.add_argument("--sample-size", type=int, default=50)
    audit.add_argument("--codes-file", default=None, help="Audit only securities in this CSV manifest")
    audit.add_argument("--allow-unlisted", action="store_true")
    audit.add_argument("--dry-run", action="store_true")

    reconcile = sub.add_parser(
        "reconcile-bars",
        help="Reconcile immutable provider_daily_bars across sources and optionally build canonical_daily_bars",
    )
    reconcile.add_argument("--codes-file", default=None)
    reconcile.add_argument("--start", type=_date, default=None)
    reconcile.add_argument("--end", type=_date, default=None)
    reconcile.add_argument("--build-canonical", action="store_true")
    reconcile.add_argument("--policy-version", default="policy_v1", help="Canonical policy version tag")
    reconcile.add_argument(
        "--ordinary-only",
        action="store_true",
        help="Reconcile only classified ordinary/ordinary_candidate securities",
    )
    reconcile.add_argument("--allow-unlisted", action="store_true")
    reconcile.add_argument("--dry-run", action="store_true")

    adj = sub.add_parser(
        "build-adjusted-bars",
        help="Build pure-multiplicative Sina qfq total-return adjusted bars (tr_verified) from canonical/raw",
    )
    adj.add_argument("--policy-version", default="policy_v2", help="Canonical policy version tag")
    adj.add_argument("--target-adjustment", default="tr_verified", help="Target adjustment_type (default: tr_verified)")
    adj.add_argument(
        "--ordinary-only",
        action="store_true",
        help="Adjust only classified ordinary/ordinary_candidate securities",
    )
    adj.add_argument("--report-tag", default=None, help="Optional report filename suffix")
    adj.add_argument("--dry-run", action="store_true")

    features = sub.add_parser("build-features", help="Build price/volume features")
    features.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    features.add_argument("--adjustment", default=None, help="Adjustment basis (defaults to config: raw)")
    features.add_argument("--policy-version", default=None, help="Canonical policy version (canonical source only)")
    features.add_argument(
        "--ordinary-only",
        action="store_true",
        help="Compute features only for classified ordinary/ordinary_candidate securities",
    )
    features.add_argument("--dry-run", action="store_true")

    labels = sub.add_parser("build-labels", help="Build forward MFE/MAE labels")
    labels.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    labels.add_argument("--adjustment", default=None, help="Adjustment basis (defaults to config: raw)")
    labels.add_argument("--policy-version", default=None, help="Canonical policy version (canonical source only)")
    labels.add_argument(
        "--ordinary-only",
        action="store_true",
        help="Compute labels only for classified ordinary/ordinary_candidate securities",
    )
    labels.add_argument("--horizons", default=None)
    labels.add_argument(
        "--max-entry-session-gap",
        type=int,
        default=None,
        help="Maximum allowed XHKG session distance between signal and entry/adjacent bars (defaults to config)",
    )
    labels.add_argument(
        "--min-window-coverage",
        type=float,
        default=None,
        help="Minimum observed-bar ratio (window_obs_count / horizon) required for complete label status (default from config: 1.0)",
    )
    labels.add_argument("--dry-run", action="store_true")

    tb = sub.add_parser(
        "build-triple-barrier",
        help="Build gross (pre-cost) upside-surge Triple-Barrier labels on fixed XHKG sessions",
    )
    tb.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    tb.add_argument("--adjustment", default="tr_verified", help="Adjustment basis (default: tr_verified)")
    tb.add_argument("--policy-version", default=None, help="Canonical policy version (canonical source only)")
    tb.add_argument(
        "--ordinary-only",
        action="store_true",
        help="Compute Triple-Barrier labels only for classified ordinary/ordinary_candidate securities",
    )
    tb.add_argument("--horizons", default=None)
    tb.add_argument("--profit-take", type=float, default=0.30, help="Gross upside surge threshold (e.g. 0.30 for +30%%)")
    tb.add_argument("--stop-loss", type=float, default=-0.15, help="Gross downside stop threshold (e.g. -0.15 for -15%%)")
    tb.add_argument("--max-entry-session-gap", type=int, default=None)
    tb.add_argument("--min-window-coverage", type=float, default=None)
    tb.add_argument("--dry-run", action="store_true")

    dp = sub.add_parser(
        "export-data-product",
        help="Export a versioned, read-only ZSTD Parquet + manifest.json HK market data product",
    )
    dp.add_argument("--output-dir", default="dist/hk_market_data", help="Root export directory")
    dp.add_argument("--version", default=None, help="Dataset version tag (default: vYYYYMMDD)")
    dp.add_argument("--policy-version", default="policy_v2", help="Canonical policy version to export")
    dp.add_argument("--include-all-types", action="store_true", help="Include non-ordinary securities")
    dp.add_argument("--allow-missing-tr", action="store_true", help="Export even if tr_verified bars are absent")
    dp.add_argument("--tr-audit-csv", default=None, help="Optional tr_verified audit CSV path")
    dp.add_argument("--overwrite", action="store_true", help="Overwrite an existing version directory")

    study = sub.add_parser("event-study", help="Evaluate volume/price event conditions")
    study.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    study.add_argument("--adjustment", default=None, help="Adjustment basis (defaults to config: raw)")
    study.add_argument("--policy-version", default=None, help="Canonical policy version (canonical source only)")
    study.add_argument("--horizon", type=int, default=20)
    study.add_argument("--cooldown", type=int, default=None)
    study.add_argument(
        "--min-window-coverage",
        type=float,
        default=None,
        help="Minimum observed-bar ratio required for labels entering event study (default from config: 1.0)",
    )
    study.add_argument("--dry-run", action="store_true")

    surge = sub.add_parser(
        "surge-study",
        help="Run Phase 2A-3 gross upside-surge research suite (VAS/PVB/A2I/SurgeScore + Walk-Forward) on a v1.0.0 Parquet bundle",
    )
    surge.add_argument("--bundle", required=True, help="Path to exported v1.0.0 data product bundle dir")
    surge.add_argument("--output-dir", default="reports/phase2a3_surge_study", help="Directory for CSV/Markdown outputs")
    surge.add_argument("--horizons", default="10,20,30", help="Comma-separated Triple-Barrier horizons")
    surge.add_argument("--primary-horizon", type=int, default=20)
    surge.add_argument("--profit-take", type=float, default=0.30)
    surge.add_argument("--stop-loss", type=float, default=-0.15)
    surge.add_argument("--cooldown", type=int, default=10)
    surge.add_argument("--ca-proximity-sessions", type=int, default=5)
    surge.add_argument("--n-splits", type=int, default=4)
    surge.add_argument("--min-train-sessions", type=int, default=250)
    surge.add_argument("--test-sessions", type=int, default=120)
    surge.add_argument("--embargo-sessions", type=int, default=20)
    surge.add_argument("--save-features", action="store_true", help="Also write surge_features.parquet (ZSTD)")

    dscan = sub.add_parser(
        "daily-scan",
        help="Fast tail-window after-close candidate scan (G/I_TOP5/F/D) with causal market regime",
    )
    dscan.add_argument("--bundle", required=True, help="Path to exported v1.0.0 data product bundle dir")
    dscan.add_argument("--output-dir", default="reports/daily_monitor", help="Directory for scan CSV/MD outputs")
    dscan.add_argument("--as-of", type=_date, default=None, help="Optional YYYY-MM-DD replay date")
    dscan.add_argument("--lookback-calendar-days", type=int, default=180, help="Tail calendar days to load (default: 180)")
    dscan.add_argument("--update-ledger", action="store_true", help="Also append today's candidates and backfill paper-track ledger")
    dscan.add_argument("--ledger", default=None, help="Optional custom paper-track ledger CSV path")
    dscan.add_argument("--rules", default=",".join(DEFAULT_TRACKED_RULES), help="Comma-separated rules tracked in ledger")
    dscan.add_argument("--profit-take", type=float, default=0.30, help="Gross upside barrier (e.g. 0.30 for +30%%)")
    dscan.add_argument("--stop-loss", type=float, default=-0.15, help="Gross downside barrier (e.g. -0.15 for -15%%)")
    dscan.add_argument("--horizon", type=int, default=20, help="Forward XHKG session window (default: 20)")

    ptrack = sub.add_parser(
        "paper-track",
        help="Append daily candidates to an idempotent CSV ledger and backfill realized gross forward outcomes",
    )
    ptrack.add_argument("--bundle", required=True, help="Path to exported v1.0.0 data product bundle dir")
    ptrack.add_argument("--ledger", default="reports/daily_monitor/paper_track_ledger.csv", help="Paper-track ledger CSV path")
    ptrack.add_argument("--as-of", type=_date, default=None, help="Optional YYYY-MM-DD replay cutoff date")
    ptrack.add_argument("--backfill-sessions", type=int, default=0, help="Seed last N XHKG sessions as seeded_replay (0=latest only)")
    ptrack.add_argument("--lookback-calendar-days", type=int, default=200, help="Tail calendar days for feature calculation")
    ptrack.add_argument("--rules", default=",".join(DEFAULT_TRACKED_RULES), help="Comma-separated rules tracked in ledger")
    ptrack.add_argument("--profit-take", type=float, default=0.30, help="Gross upside barrier (e.g. 0.30 for +30%%)")
    ptrack.add_argument("--stop-loss", type=float, default=-0.15, help="Gross downside barrier (e.g. -0.15 for -15%%)")
    ptrack.add_argument("--horizon", type=int, default=20, help="Forward XHKG session window (default: 20)")
    ptrack.add_argument("--max-entry-gap", type=int, default=1, help="Max XHKG session gap for entry (default: 1 = strict T+1)")

    srv = sub.add_parser(
        "serve",
        help="Start integrated local HK Quant Research Workbench (web UI + local REST API + job runner)",
    )
    srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    srv.add_argument("--repo-root", default=None, help="Repository root directory (default: cwd)")
    srv.add_argument("--open", action="store_true", help="Open workbench URL in default browser")

    mc = sub.add_parser(
        "monte-carlo",
        help="Run 2-stage leak-free Monte Carlo parameter search (signals x exits) with purged 3-way split",
    )
    mc.add_argument("--bundle", required=True, help="Exported HK market data bundle directory")
    mc.add_argument("--output-dir", default="reports/monte_carlo_latest", help="Output directory for MC reports")
    mc.add_argument("--n-signals", type=int, default=2000, help="Number of random causal entry signal configs")
    mc.add_argument("--n-exits", type=int, default=50, help="Number of barrier exit configs (default 50 -> 100k pairs)")
    mc.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    mc.add_argument("--min-train-signals", type=int, default=150, help="Minimum valid training signals per trial")
    mc.add_argument("--top-k", type=int, default=200, help="Top candidates promoted to dedup Val/Test check")
    mc.add_argument("--cooldown", type=int, default=10, help="Causal cooldown sessions for Stage 2 dedup")
    mc.add_argument("--train-frac", type=float, default=0.60, help="Chronological train split fraction")
    mc.add_argument("--val-frac", type=float, default=0.20, help="Chronological validation split fraction")

    ts = sub.add_parser(
        "touch-study",
        help="Fast Monte Carlo study for upside touch probability within x sessions (MFE_x >= y)",
    )
    ts.add_argument("--bundle", required=True, help="Exported HK market data bundle directory")
    ts.add_argument("--output-dir", default="reports/touch_study_latest", help="Output directory for touch reports")
    ts.add_argument("--n-signals", type=int, default=5000, help="Number of random causal entry signal configs")
    ts.add_argument("--horizons", default="3,5,10,15,20,25", help="Comma-separated session horizons x (under 30)")
    ts.add_argument("--targets", default="0.12,0.15,0.20,0.25,0.30,0.35,0.40,0.50", help="Comma-separated decimal upside targets y (e.g. 0.15 for +15pct)")
    ts.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    ts.add_argument("--min-train-signals", type=int, default=500, help="Minimum valid training signals per trial")
    ts.add_argument("--per-xy-top", type=int, default=5, help="Top discovered signals validated per (x, y) bucket")
    ts.add_argument("--cooldown", type=int, default=10, help="Causal cooldown sessions for Stage 2 dedup")
    ts.add_argument("--clean-stop", type=float, default=-0.15, help="Drawdown threshold used to measure clean_hit_rate")
    ts.add_argument("--train-frac", type=float, default=0.60, help="Chronological train split fraction")
    ts.add_argument("--val-frac", type=float, default=0.20, help="Chronological validation split fraction")

    pb = sub.add_parser(
        "pullback-study",
        help="Compare chase T+1 open vs causal pullback entries with opportunity-adjusted returns",
    )
    pb.add_argument("--bundle", required=True, help="Exported HK market data bundle directory")
    pb.add_argument("--output-dir", default="reports/pullback_study_latest", help="Output directory for pullback reports")
    pb.add_argument("--cooldown", type=int, default=10, help="Causal cooldown sessions for signal dedup")
    pb.add_argument("--train-frac", type=float, default=0.60, help="Chronological train split fraction")
    pb.add_argument("--val-frac", type=float, default=0.20, help="Chronological validation split fraction")

    mla = sub.add_parser(
        "ml-alpha",
        help="Multi-head ML alpha + daily-OHLC-honest Ratchet/Chandelier trailing exit benchmark (gross only)",
    )
    mla.add_argument("--bundle", required=True, help="Exported HK market data bundle directory")
    mla.add_argument("--output-dir", default="reports/ml_alpha_latest", help="Output directory for ML alpha reports")
    mla.add_argument(
        "--backend",
        choices=("all", "ensemble", "auto", "lightgbm", "sklearn", "numpy_linear"),
        default="all",
        help="Model backend: all/ensemble runs every available model + equal-weight z-score ensemble (default: all)",
    )
    mla.add_argument("--horizon", type=int, default=30, help="Max holding XHKG sessions (default: 30)")
    mla.add_argument("--initial-sl", type=float, default=-0.15, help="Initial hard stop-loss decimal (e.g. -0.15 for -15%%)")
    mla.add_argument("--ratchet-arm", type=float, default=0.20, help="Prior peak gain decimal to arm ratchet stop (e.g. 0.20 for +20%%)")
    mla.add_argument("--ratchet-lock", type=float, default=0.05, help="Ratchet locked gain floor decimal (e.g. 0.05 for +5%%)")
    mla.add_argument("--trail-arm", type=float, default=0.30, help="Prior peak gain decimal to activate chandelier trail (e.g. 0.30 for +30%%)")
    mla.add_argument("--trail-pct", type=float, default=0.12, help="Chandelier pullback ratio from prior peak (e.g. 0.12 for 12%%)")
    mla.add_argument("--fixed-pt", type=float, default=0.30, help="Fixed TB profit-take benchmark decimal (e.g. 0.30 for +30%%)")
    mla.add_argument("--fixed-sl", type=float, default=-0.15, help="Fixed TB stop-loss benchmark decimal (e.g. -0.15 for -15%%)")
    mla.add_argument("--top-k", type=int, default=5, help="Daily Top-K ML picks evaluated in OOS portfolio")
    mla.add_argument("--max-slots", type=int, default=10, help="Equal-weight rolling portfolio slots")
    mla.add_argument("--max-entry-gap", type=int, default=1, help="Max XHKG sessions gap for entry (default: 1 = strict T+1)")
    mla.add_argument("--n-folds", type=int, default=4, help="Expanding Purged Walk-Forward folds")
    mla.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    mla.add_argument("--record-paper", action="store_true", help="Append latest ML Top-K picks to paper_track_ledger.csv as live_recorded")
    mla.add_argument("--paper-dir", default="reports/daily_monitor", help="Directory holding paper_track_ledger.csv")

    mled = sub.add_parser(
        "merge-ledgers",
        help="Fail-closed merge of two paper_track_ledger.csv files using the 6-column business key",
    )
    mled.add_argument("--ledger-a", required=True, help="First ledger CSV path")
    mled.add_argument("--ledger-b", required=True, help="Second ledger CSV path")
    mled.add_argument("--output", required=True, help="Output merged ledger CSV path")
    mled.add_argument("--expected-a", type=int, default=None, help="Assert exact row count of ledger-a")
    mled.add_argument("--expected-b", type=int, default=None, help="Assert exact row count of ledger-b")
    mled.add_argument("--expected-overlap", type=int, default=None, help="Assert exact business-key overlap count")
    mled.add_argument("--expected-total", type=int, default=None, help="Assert exact merged unique business-key count")
    mled.add_argument("--report", default=None, help="Optional JSON merge/conflict report path")
    mled.add_argument("--dry-run", action="store_true", help="Validate only without modifying output")
    mled.add_argument(
        "--allow-default-exit-mode",
        action="store_true",
        help="Allow blank exit_mode rows to default to fixed_tb (fail-closed by default)",
    )

    rgs = sub.add_parser(
        "rule-g-study",
        help="Stage A Rule G attribution, open-gap buckets, liquidity decay, and high-liquidity archetype study",
    )
    rgs.add_argument("--bundle", required=True, help="Exported HK market data bundle directory")
    rgs.add_argument("--output-dir", default="reports/rule_g_study_latest", help="Output directory for study reports")
    rgs.add_argument("--horizon", type=int, default=30, help="Forward holding XHKG sessions (default: 30)")
    rgs.add_argument("--fixed-pt", type=float, default=0.30, help="Fixed TB profit-take decimal (e.g. 0.30 for +30%%)")
    rgs.add_argument("--fixed-sl", type=float, default=-0.15, help="Fixed TB stop-loss decimal (e.g. -0.15 for -15%%)")
    rgs.add_argument("--cooldown", type=int, default=10, help="Causal cooldown sessions (default: 10)")
    rgs.add_argument("--discovery-frac", type=float, default=0.75, help="Purged chronological Discovery split fraction")
    rgs.add_argument("--block-len", type=int, default=30, help="Date-block bootstrap block length in sessions")
    rgs.add_argument("--n-boot", type=int, default=10000, help="Moving-block bootstrap iterations (default: 10000)")
    rgs.add_argument("--n-random-seeds", type=int, default=200, help="Matched random baseline seeds")
    rgs.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")

    scan = sub.add_parser("scan", help="Export latest rule-based volume/price candidates")
    scan.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    scan.add_argument("--adjustment", default=None, help="Adjustment basis (defaults to config: raw)")
    scan.add_argument("--policy-version", default=None, help="Canonical policy version (canonical source only)")
    scan.add_argument("--min-amount-ratio", type=float, default=2.0)
    scan.add_argument("--min-return-1d", type=float, default=0.03)
    scan.add_argument("--limit", type=int, default=100)
    scan.add_argument("--dry-run", action="store_true")

    registry = sub.add_parser(
        "import-webbsite-registry",
        help="Import a user-supplied Webb-site stockListings CSV by stable issue/listing IDs",
    )
    registry.add_argument("--file", required=True, help="Joined stockListings/issue CSV path")
    registry.add_argument("--source", default="webbsite_ccby")
    registry.add_argument("--dry-run", action="store_true")

    quotes = sub.add_parser(
        "import-webbsite-quotes",
        help="Import a downloaded daily pricesCSV.asp file for one Webb-site issueID",
    )
    quotes.add_argument("--file", required=True, help="Downloaded daily CSV path")
    quotes.add_argument("--issue-id", required=True, type=int)
    quotes.add_argument("--source", default="webbsite_ccby")
    quotes.add_argument("--dry-run", action="store_true")

    recls = sub.add_parser(
        "reclassify-securities",
        help="Re-apply current DRS/SS/PF/S classification and listing-status rules to security_master without deleting rows",
    )
    recls.add_argument("--dry-run", action="store_true", help="Print proposed changes without updating DuckDB")

    sub.add_parser("status", help="Show local database coverage")
    return parser


def _provider_name(source: str) -> str:
    return provider_storage_name(source)


def _selected_source(args: argparse.Namespace, settings) -> str:
    return normalize_source_name(args.source or settings.default_source)


def _selected_policy(source_name: str, raw_policy: str | None) -> str:
    if source_name != "canonical" and raw_policy is not None and raw_policy.strip():
        raise SystemExit("--policy-version only applies to --source canonical")
    return normalize_policy_version(source_name, raw_policy)


def _run(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "import-webbsite-quotes":
        summary = import_webbsite_quotes(
            settings,
            args.file,
            issue_id=args.issue_id,
            source=args.source,
            dry_run=args.dry_run,
        )
        action = "Would import" if args.dry_run else "Imported"
        print(
            f"{action} {summary['rows']:,} Webb-site daily quote rows for issue "
            f"{summary['issue_id']}; {summary['first_date']} to {summary['last_date']}; "
            f"open-price rows={summary['open_rows']} (not provided by source)."
        )
        return 0

    if args.command == "import-webbsite-registry":
        summary = import_webbsite_registry(
            settings, args.file, source=args.source, dry_run=args.dry_run
        )
        action = "Would import" if args.dry_run else "Imported"
        print(
            f"{action} {summary['rows']:,} Webb-site listing rows across "
            f"{summary['issues']:,} issues; recycled stock codes="
            f"{summary['recycled_codes']:,}."
        )
        return 0

    if args.command == "sync-hkex-quotations":
        boards = tuple(
            part.strip().lower() for part in args.boards.split(",") if part.strip()
        )
        if not boards or any(b not in {"main", "gem"} for b in boards):
            raise SystemExit("--boards must contain 'main' and/or 'gem'")
        stock_codes = None
        if args.codes_file:
            manifest_codes = read_codes_file(args.codes_file)
            stock_codes = manifest_codes
        end_date = args.end
        if args.from_dir is None and args.start is not None and end_date is None:
            end_date = hong_kong_today()
        summary = sync_hkex_quotations(
            settings,
            start_date=args.start,
            end_date=end_date,
            boards=boards,
            local_dir=args.from_dir,
            stock_codes=stock_codes,
            force=args.force,
            dry_run=args.dry_run,
        )
        print(summary)
        return 0

    if args.command == "sync-factors":
        if args.from_dir:
            if args.limit is not None and not args.codes_file:
                raise SystemExit("--limit cannot be combined with --from-dir without --codes-file")
            if args.codes_file:
                with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                    codes = validate_candidate_codes(
                        store, read_codes_file(args.codes_file), allow_unlisted=args.allow_unlisted
                    )
            else:
                codes = None
        else:
            with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                if args.codes_file:
                    codes = validate_candidate_codes(
                        store, read_codes_file(args.codes_file), allow_unlisted=args.allow_unlisted
                    )
                else:
                    codes = store.get_universe(include_unknown=False)
        if args.limit is not None:
            if args.limit <= 0:
                raise SystemExit("--limit must be positive")
            if codes is not None:
                codes = codes[:args.limit]
        summary = sync_sina_factors(
            settings, codes, local_dir=args.from_dir, dry_run=args.dry_run
        )
        print(summary)
        return 0 if summary["failed"] == 0 else 2

    if args.command == "build-adjusted-bars":
        summary = build_adjusted_bars(
            settings,
            policy_version=args.policy_version,
            target_adjustment=args.target_adjustment,
            ordinary_only=args.ordinary_only,
            dry_run=args.dry_run,
            report_tag=args.report_tag,
        )
        print(summary)
        return 0

    if args.command == "reconcile-bars":
        if args.ordinary_only and args.codes_file:
            raise SystemExit("--ordinary-only cannot be combined with --codes-file")
        stock_codes = None
        report_tag = None
        if args.codes_file:
            manifest_codes = read_codes_file(args.codes_file)
            with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                stock_codes = validate_candidate_codes(
                    store, manifest_codes, allow_unlisted=args.allow_unlisted
                )
            report_tag = Path(args.codes_file).stem
        if args.dry_run:
            if stock_codes is not None:
                scope = f"{len(stock_codes)} manifest securities"
            elif args.ordinary_only:
                with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                    ord_n = len(store.get_universe(include_unknown=False))
                scope = f"{ord_n:,} ordinary/ordinary_candidate securities (--ordinary-only)"
            else:
                scope = "all ingested securities"
            print(
                f"Would reconcile provider_daily_bars for {scope} "
                f"(build_canonical={args.build_canonical}, policy={args.policy_version})."
            )
            return 0
        summary = reconcile_bars(
            settings,
            stock_codes=stock_codes,
            start_date=args.start,
            end_date=args.end,
            adjustment_type=settings.adjustment or "raw",
            policy_version=args.policy_version,
            build_canonical=args.build_canonical,
            ordinary_only=args.ordinary_only,
            report_tag=report_tag,
        )
        print(summary)
        return 0

    if args.command == "prepare-validation-batch":
        if args.size <= 0:
            raise SystemExit("--size must be positive")
        result = create_validation_batch(
            settings,
            size=args.size,
            seed=args.seed,
            output_path=args.output,
            include_existing_bars=args.include_existing_bars,
            dry_run=args.dry_run,
            existing_source=args.existing_source,
        )
        action = "Would create" if args.dry_run else "Created"
        distribution = ", ".join(
            f"{key}={value}" for key, value in sorted(result["board_counts"].items())
        )
        print(
            f"{action} validation batch: {result['size']} securities "
            f"({distribution}); seed={result['seed']}; "
            f"excluded existing={result['excluded_existing_bars']}; "
            f"selection={result['selection_basis']}."
        )
        if not args.dry_run:
            print(f"Wrote {result['output_path']}")
        return 0

    if args.command == "sync-universe":
        source = _selected_source(args, settings)
        if args.dry_run:
            print(f"Would fetch current HK securities from {source}.")
            return 0
        frame = sync_universe(settings, source)
        print(f"Saved {len(frame):,} securities: {frame.instrument_type.value_counts().to_dict()}")
        return 0

    if args.command == "backfill-bars":
        source = _selected_source(args, settings)
        start_date = args.start or date.fromisoformat(settings.default_start_date)
        end_date = args.end or hong_kong_today()
        if args.limit is not None and args.limit <= 0:
            raise SystemExit("--limit must be positive")
        if args.codes_file and args.limit is not None:
            raise SystemExit("--limit cannot be combined with --codes-file")
        if args.dry_run:
            if args.codes_file:
                manifest_codes = read_codes_file(args.codes_file)
                with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                    codes = validate_candidate_codes(
                        store, manifest_codes, allow_unlisted=args.allow_unlisted
                    )
            else:
                with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                    codes = store.get_universe(include_unknown=not args.exclude_unknown)
            count = min(len(codes), args.limit) if args.limit else len(codes)
            print(f"Would backfill {count:,} securities from {start_date} to {end_date} using {source}.")
            return 0
        counts = backfill_bars(
            settings, source=source, start_date=start_date, end_date=end_date,
            limit=args.limit, include_unknown=not args.exclude_unknown,
            force=args.force, retry_failed=args.retry_failed,
            codes_file=args.codes_file,
            allow_unlisted=args.allow_unlisted,
        )
        print(counts)
        return 0 if counts["failed"] == 0 and counts.get("rate_limited", 0) == 0 else 2

    if args.command == "update-daily":
        source = _selected_source(args, settings)
        if args.lookback_days < 1:
            raise SystemExit("--lookback-days must be >= 1")
        if args.dry_run:
            print(f"Would refresh current universe and recent bars (lookback={args.lookback_days} days).")
            return 0
        counts = update_daily(settings, source=source, lookback_days=args.lookback_days)
        print(counts)
        return 0 if counts["failed"] == 0 and counts.get("rate_limited", 0) == 0 else 2

    if args.command == "audit-bars":
        source_name = _provider_name(_selected_source(args, settings))
        adjustment_type = (args.adjustment or settings.adjustment or "raw").strip().lower()
        policy_version = _selected_policy(source_name, args.policy_version)
        if args.dry_run:
            if args.codes_file:
                manifest_codes = read_codes_file(args.codes_file)
                with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                    manifest_codes = validate_candidate_codes(
                        store, manifest_codes, allow_unlisted=args.allow_unlisted
                    )
                print(
                    f"Would audit {source_name}/{adjustment_type} (policy={policy_version or 'n/a'}) bars for "
                    f"{len(manifest_codes)} manifest securities."
                )
            else:
                print(
                    f"Would audit {source_name}/{adjustment_type} (policy={policy_version or 'n/a'}) bars "
                    f"and sample {args.sample_size} securities."
                )
            return 0
        stock_codes = None
        report_tag = None
        if args.codes_file:
            manifest_codes = read_codes_file(args.codes_file)
            with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                stock_codes = validate_candidate_codes(
                    store, manifest_codes, allow_unlisted=args.allow_unlisted
                )
            report_tag = Path(args.codes_file).stem
        summary = audit_bars(
            settings, sample_size=args.sample_size, source=source_name,
            adjustment_type=adjustment_type, stock_codes=stock_codes,
            report_tag=report_tag, policy_version=policy_version,
        )
        print(summary)
        report_name = f"data_quality_{report_tag}.md" if report_tag else "data_quality_latest.md"
        print(f"Wrote {settings.reports_dir / report_name}")
        return 0

    if args.command == "build-features":
        source_name = _provider_name(_selected_source(args, settings))
        adjustment_type = (args.adjustment or settings.adjustment or "raw").strip().lower()
        policy_version = _selected_policy(source_name, args.policy_version)
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            if args.ordinary_only:
                ord_codes = store.get_universe(include_unknown=False)
                if not ord_codes:
                    raise SystemExit("No ordinary/ordinary_candidate securities found in security_master")
                with store.codes_filter_sql(ord_codes, table_name="_feat_ord_codes") as (code_sql, code_params):
                    bars = store.query_df(
                        "SELECT stock_code, trade_date, open, high, low, close, volume, amount, turnover_rate "
                        "FROM daily_bars WHERE source = ? AND adjustment_type = ? "
                        f"AND COALESCE(policy_version, '') = ? AND {code_sql} ORDER BY stock_code, trade_date",
                        [source_name, adjustment_type, policy_version, *code_params],
                    )
            else:
                bars = store.query_df(
                    "SELECT stock_code, trade_date, open, high, low, close, volume, amount, turnover_rate "
                    "FROM daily_bars WHERE source = ? AND adjustment_type = ? "
                    "AND COALESCE(policy_version, '') = ? ORDER BY stock_code, trade_date",
                    [source_name, adjustment_type, policy_version],
                )
            num_codes = int(bars["stock_code"].nunique()) if not bars.empty else 0
            if args.dry_run:
                print(
                    f"Would compute features for {len(bars):,} bars across {num_codes:,} securities "
                    f"({source_name}/{adjustment_type}, policy={policy_version or 'n/a'}, ordinary_only={args.ordinary_only})."
                )
                return 0
            if bars.empty:
                store.replace_derived_table_scope(
                    "daily_features", pd.DataFrame(), source_name, adjustment_type,
                    policy_version=policy_version,
                )
                print(f"Built 0 feature rows for {source_name}/{adjustment_type} (policy={policy_version or 'n/a'}).")
                return 0
            features_df = build_features(bars)
            total_rows = store.replace_derived_table_scope(
                "daily_features", features_df, source_name, adjustment_type,
                policy_version=policy_version,
            )
        print(
            f"Built {total_rows:,} feature rows across {num_codes:,} securities "
            f"({source_name}/{adjustment_type}, policy={policy_version or 'n/a'})."
        )
        return 0

    if args.command == "build-labels":
        source_name = _provider_name(_selected_source(args, settings))
        adjustment_type = (args.adjustment or settings.adjustment or "raw").strip().lower()
        policy_version = _selected_policy(source_name, args.policy_version)
        raw_horizons = args.horizons or ",".join(str(value) for value in settings.horizons)
        try:
            horizons = tuple(sorted({int(x.strip()) for x in raw_horizons.split(",") if x.strip()}))
            if not horizons or any(x <= 0 for x in horizons):
                raise ValueError
        except ValueError as exc:
            raise SystemExit("--horizons must contain positive integers, e.g. 10,20,30") from exc
        max_entry_session_gap = (
            args.max_entry_session_gap
            if args.max_entry_session_gap is not None
            else getattr(settings, "max_entry_session_gap", 5)
        )
        if max_entry_session_gap < 1:
            raise SystemExit("--max-entry-session-gap must be >= 1")
        min_window_coverage = (
            args.min_window_coverage
            if args.min_window_coverage is not None
            else getattr(settings, "min_window_coverage", 1.0)
        )
        if not (0.0 < min_window_coverage <= 1.0):
            raise SystemExit("--min-window-coverage must be in (0.0, 1.0]")
        calendar = HKEXCalendar()
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            if args.ordinary_only:
                ord_codes = store.get_universe(include_unknown=False)
                if not ord_codes:
                    raise SystemExit("No ordinary/ordinary_candidate securities found in security_master")
                with store.codes_filter_sql(ord_codes, table_name="_lbl_ord_codes") as (code_sql, code_params):
                    bars = store.query_df(
                        "SELECT stock_code, trade_date, open, high, low, close, volume "
                        "FROM daily_bars WHERE source = ? AND adjustment_type = ? "
                        f"AND COALESCE(policy_version, '') = ? AND {code_sql} ORDER BY stock_code, trade_date",
                        [source_name, adjustment_type, policy_version, *code_params],
                    )
            else:
                bars = store.query_df(
                    "SELECT stock_code, trade_date, open, high, low, close, volume "
                    "FROM daily_bars WHERE source = ? AND adjustment_type = ? "
                    "AND COALESCE(policy_version, '') = ? ORDER BY stock_code, trade_date",
                    [source_name, adjustment_type, policy_version],
                )
            num_codes = int(bars["stock_code"].nunique()) if not bars.empty else 0
            if args.dry_run:
                print(
                    f"Would compute horizons {horizons} for {len(bars):,} bars across {num_codes:,} "
                    f"securities ({source_name}/{adjustment_type}, policy={policy_version or 'n/a'}, "
                    f"ordinary_only={args.ordinary_only}, "
                    f"max_entry_session_gap={max_entry_session_gap}, min_window_coverage={min_window_coverage:.2f})."
                )
                return 0
            if bars.empty:
                store.replace_derived_table_scope(
                    "forward_labels", pd.DataFrame(), source_name, adjustment_type,
                    policy_version=policy_version,
                )
                print(f"Built 0 label rows for {source_name}/{adjustment_type} (policy={policy_version or 'n/a'}).")
                return 0
            bar_dates = pd.to_datetime(bars["trade_date"], errors="coerce").dt.date.dropna()
            is_approx = False
            if not bar_dates.empty:
                first_d, last_d = bar_dates.min(), bar_dates.max()
                is_approx = not calendar.is_authoritative_range(first_d, last_d)
                store.save_trading_calendar(calendar.build_calendar_frame(first_d, last_d))
            labels_df = build_labels(
                bars,
                horizons=horizons,
                adjustment_type=adjustment_type,
                calendar=calendar,
                max_entry_session_gap=max_entry_session_gap,
                min_window_coverage=min_window_coverage,
            )
            total_rows = store.replace_derived_table_scope(
                "forward_labels", labels_df, source_name, adjustment_type,
                policy_version=policy_version,
            )
        cal_note = "approx_mon_fri_outside_xhkg_horizon" if is_approx else "exchange_calendars:XHKG"
        print(
            f"Built {total_rows:,} label rows across {num_codes:,} securities "
            f"({source_name}/{adjustment_type}, policy={policy_version or 'n/a'}, "
            f"max_entry_session_gap={max_entry_session_gap}, "
            f"min_window_coverage={min_window_coverage:.2f}, calendar={cal_note})."
        )
        return 0

    if args.command == "build-triple-barrier":
        source_name = _provider_name(_selected_source(args, settings))
        adjustment_type = (args.adjustment or "tr_verified").strip().lower()
        policy_version = _selected_policy(source_name, args.policy_version)
        raw_horizons = args.horizons or ",".join(str(value) for value in settings.horizons)
        try:
            horizons = tuple(sorted({int(x.strip()) for x in raw_horizons.split(",") if x.strip()}))
            if not horizons or any(x <= 0 for x in horizons):
                raise ValueError
        except ValueError as exc:
            raise SystemExit("--horizons must contain positive integers, e.g. 10,20,30") from exc
        if args.profit_take <= 0.0:
            raise SystemExit("--profit-take must be > 0 (e.g. 0.30 for +30%)")
        if not (-1.0 < args.stop_loss < 0.0):
            raise SystemExit("--stop-loss must be in (-1.0, 0.0) (e.g. -0.15 for -15%)")
        max_entry_session_gap = (
            args.max_entry_session_gap
            if args.max_entry_session_gap is not None
            else getattr(settings, "max_entry_session_gap", 5)
        )
        if max_entry_session_gap < 1:
            raise SystemExit("--max-entry-session-gap must be >= 1")
        min_window_coverage = (
            args.min_window_coverage
            if args.min_window_coverage is not None
            else getattr(settings, "min_window_coverage", 1.0)
        )
        if not (0.0 < min_window_coverage <= 1.0):
            raise SystemExit("--min-window-coverage must be in (0.0, 1.0]")
        calendar = HKEXCalendar()
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            if args.ordinary_only:
                ord_codes = store.get_universe(include_unknown=False)
                if not ord_codes:
                    raise SystemExit("No ordinary/ordinary_candidate securities found in security_master")
                with store.codes_filter_sql(ord_codes, table_name="_tb_ord_codes") as (code_sql, code_params):
                    bars = store.query_df(
                        "SELECT stock_code, trade_date, open, high, low, close, volume "
                        "FROM daily_bars WHERE source = ? AND adjustment_type = ? "
                        f"AND COALESCE(policy_version, '') = ? AND {code_sql} ORDER BY stock_code, trade_date",
                        [source_name, adjustment_type, policy_version, *code_params],
                    )
            else:
                bars = store.query_df(
                    "SELECT stock_code, trade_date, open, high, low, close, volume "
                    "FROM daily_bars WHERE source = ? AND adjustment_type = ? "
                    "AND COALESCE(policy_version, '') = ? ORDER BY stock_code, trade_date",
                    [source_name, adjustment_type, policy_version],
                )
            num_codes = int(bars["stock_code"].nunique()) if not bars.empty else 0
            if args.dry_run:
                print(
                    f"Would compute gross Triple-Barrier labels (horizons={horizons}, "
                    f"profit_take={args.profit_take:.2%}, stop_loss={args.stop_loss:.2%}, no costs) "
                    f"for {len(bars):,} bars across {num_codes:,} securities "
                    f"({source_name}/{adjustment_type}, policy={policy_version or 'n/a'})."
                )
                return 0
            if bars.empty:
                raise SystemExit(
                    f"No bars found for {source_name}/{adjustment_type} (policy={policy_version or 'n/a'}); "
                    "refusing to replace existing triple_barrier_labels slice."
                )
            bar_dates = pd.to_datetime(bars["trade_date"], errors="coerce").dt.date.dropna()
            if not bar_dates.empty:
                store.save_trading_calendar(calendar.build_calendar_frame(bar_dates.min(), bar_dates.max()))
            tb_df = build_triple_barrier_labels(
                bars,
                horizons=horizons,
                profit_take=args.profit_take,
                stop_loss=args.stop_loss,
                adjustment_type=adjustment_type,
                calendar=calendar,
                max_entry_session_gap=max_entry_session_gap,
                min_window_coverage=min_window_coverage,
            )
            total_rows = store.replace_triple_barrier_scope(
                tb_df,
                source_name,
                adjustment_type,
                policy_version=policy_version,
                profit_take=args.profit_take,
                stop_loss=args.stop_loss,
                horizons=horizons,
                allow_empty=True,
            )
        print(
            f"Built {total_rows:,} gross Triple-Barrier rows across {num_codes:,} securities "
            f"({source_name}/{adjustment_type}, policy={policy_version or 'n/a'}, "
            f"pt={args.profit_take:.2%}, sl={args.stop_loss:.2%}, horizons={horizons}, no costs)."
        )
        return 0

    if args.command == "export-data-product":
        summary = export_data_product(
            settings,
            output_dir=args.output_dir,
            version=args.version,
            policy_version=args.policy_version,
            require_tr_verified=not args.allow_missing_tr,
            ordinary_only=not args.include_all_types,
            tr_audit_csv=args.tr_audit_csv,
            overwrite=args.overwrite,
        )
        print(summary)
        return 0

    if args.command == "event-study":
        if args.horizon <= 0:
            raise SystemExit("--horizon must be positive")
        cooldown = args.cooldown if args.cooldown is not None else settings.event_cooldown_sessions
        if cooldown < 1:
            raise SystemExit("--cooldown must be >= 1")
        min_window_coverage = (
            args.min_window_coverage
            if args.min_window_coverage is not None
            else getattr(settings, "min_window_coverage", 1.0)
        )
        if not (0.0 < min_window_coverage <= 1.0):
            raise SystemExit("--min-window-coverage must be in (0.0, 1.0]")
        source_name = _provider_name(_selected_source(args, settings))
        adjustment_type = (args.adjustment or settings.adjustment or "raw").strip().lower()
        policy_version = _selected_policy(source_name, args.policy_version)
        _, complete_status = price_basis_label(adjustment_type)
        calendar = HKEXCalendar()
        calendar_source = "exchange_calendars:XHKG"
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            if args.dry_run:
                features_n = store.query_df(
                    "SELECT COUNT(*) AS n FROM daily_features "
                    "WHERE COALESCE(source, 'hk_auto') = ? AND COALESCE(adjustment_type, 'raw') = ? "
                    "AND COALESCE(policy_version, '') = ?",
                    [source_name, adjustment_type, policy_version],
                ).iloc[0, 0]
                labels_n = store.query_df(
                    "SELECT COUNT(*) AS n FROM forward_labels "
                    "WHERE horizon = ? AND COALESCE(source, 'hk_auto') = ? "
                    "AND COALESCE(adjustment_type, 'raw') = ? AND COALESCE(policy_version, '') = ?",
                    [args.horizon, source_name, adjustment_type, policy_version],
                ).iloc[0, 0]
                print(
                    f"Would run {args.horizon}-session event study ({source_name}/{adjustment_type}, "
                    f"policy={policy_version or 'n/a'}, min_window_coverage={min_window_coverage:.2f}) over "
                    f"{features_n:,} features and {labels_n:,} labels."
                )
                return 0
            baseline = store.query_df(
                "SELECT COUNT(*) AS baseline_n, "
                "AVG(CASE WHEN l.mfe >= 0.20 THEN 1.0 ELSE 0.0 END) AS baseline_hit20, "
                "AVG(CASE WHEN l.mfe >= 0.30 THEN 1.0 ELSE 0.0 END) AS baseline_hit30, "
                "AVG(CASE WHEN l.mfe >= 0.50 THEN 1.0 ELSE 0.0 END) AS baseline_hit50 "
                "FROM daily_features f JOIN forward_labels l "
                "ON f.stock_code = l.stock_code AND f.trade_date = l.signal_date "
                "AND COALESCE(f.source, 'hk_auto') = COALESCE(l.source, 'hk_auto') "
                "AND COALESCE(f.adjustment_type, 'raw') = COALESCE(l.adjustment_type, 'raw') "
                "AND COALESCE(f.policy_version, '') = COALESCE(l.policy_version, '') "
                "JOIN security_master sm ON sm.stock_code = f.stock_code "
                "AND sm.instrument_type IN ('ordinary', 'ordinary_candidate') "
                "WHERE l.horizon = ? AND l.label_status = ? "
                "AND COALESCE(l.window_coverage_ratio, 0.0) >= ? "
                "AND COALESCE(f.source, 'hk_auto') = ? AND COALESCE(f.adjustment_type, 'raw') = ? "
                "AND COALESCE(f.policy_version, '') = ? "
                "AND f.amount_ratio_1d IS NOT NULL AND f.return_1d IS NOT NULL "
                "AND l.mfe IS NOT NULL AND l.mae IS NOT NULL",
                [args.horizon, complete_status, min_window_coverage, source_name, adjustment_type, policy_version],
            ).iloc[0].to_dict()
            baseline = {key: (0 if pd.isna(value) else value) for key, value in baseline.items()}
            span_row = store.query_df(
                "SELECT MIN(trade_date) AS min_d, MAX(trade_date) AS max_d FROM daily_features "
                "WHERE COALESCE(source, 'hk_auto') = ? AND COALESCE(adjustment_type, 'raw') = ? "
                "AND COALESCE(policy_version, '') = ?",
                [source_name, adjustment_type, policy_version],
            ).iloc[0]
            if pd.isna(span_row["min_d"]) or pd.isna(span_row["max_d"]):
                sessions: list = []
            else:
                min_d = pd.Timestamp(span_row["min_d"]).date()
                max_d = pd.Timestamp(span_row["max_d"]).date()
                if not calendar.is_authoritative_range(min_d, max_d):
                    calendar_source = "approx_mon_fri_outside_xhkg_horizon"
                cal_frame = calendar.build_calendar_frame(min_d, max_d)
                store.save_trading_calendar(cal_frame)
                sessions = cal_frame["trade_date"].tolist()
            candidates = store.query_df(
                "SELECT f.stock_code, f.trade_date, f.amount_ratio_1d, f.return_1d, "
                "l.signal_date, l.horizon, l.mfe, l.mae, l.label_status, l.window_coverage_ratio "
                "FROM daily_features f JOIN forward_labels l "
                "ON f.stock_code = l.stock_code AND f.trade_date = l.signal_date "
                "AND COALESCE(f.source, 'hk_auto') = COALESCE(l.source, 'hk_auto') "
                "AND COALESCE(f.adjustment_type, 'raw') = COALESCE(l.adjustment_type, 'raw') "
                "AND COALESCE(f.policy_version, '') = COALESCE(l.policy_version, '') "
                "JOIN security_master sm ON sm.stock_code = f.stock_code "
                "AND sm.instrument_type IN ('ordinary', 'ordinary_candidate') "
                "WHERE l.horizon = ? AND l.label_status = ? "
                "AND COALESCE(l.window_coverage_ratio, 0.0) >= ? "
                "AND COALESCE(f.source, 'hk_auto') = ? AND COALESCE(f.adjustment_type, 'raw') = ? "
                "AND COALESCE(f.policy_version, '') = ? "
                "AND f.amount_ratio_1d >= 2.0 AND f.return_1d >= 0.03",
                [args.horizon, complete_status, min_window_coverage, source_name, adjustment_type, policy_version],
            )
        result = run_event_study(
            candidates[["stock_code", "trade_date", "amount_ratio_1d", "return_1d"]],
            candidates[["stock_code", "signal_date", "horizon", "mfe", "mae", "label_status", "window_coverage_ratio"]],
            cooldown_sessions=cooldown, baseline=baseline, session_dates=sessions,
            horizon=args.horizon, complete_status=complete_status,
            min_window_coverage=min_window_coverage,
        )
        csv_path, md_path = write_event_study_report(
            result, settings.reports_dir,
            policy_version=policy_version,
            min_window_coverage=min_window_coverage,
            calendar_source=calendar_source,
        )
        print(
            f"Wrote {csv_path} and {md_path}; configurations={len(result)} "
            f"(policy={policy_version or 'n/a'}, min_window_coverage={min_window_coverage:.2f}, calendar={calendar_source})"
        )
        return 0

    if args.command == "surge-study":
        horizons = tuple(int(x.strip()) for x in args.horizons.split(",") if x.strip())
        if not horizons or any(h <= 0 for h in horizons):
            raise SystemExit("--horizons must be comma-separated positive integers")
        summary = run_surge_study(
            args.bundle,
            output_dir=args.output_dir,
            horizons=horizons,
            primary_horizon=args.primary_horizon,
            profit_take=args.profit_take,
            stop_loss=args.stop_loss,
            cooldown_sessions=args.cooldown,
            ca_proximity_sessions=args.ca_proximity_sessions,
            n_splits=args.n_splits,
            min_train_sessions=args.min_train_sessions,
            test_sessions=args.test_sessions,
            embargo_sessions=args.embargo_sessions,
            save_features=args.save_features,
        )
        print(summary)
        return 0

    if args.command == "daily-scan":
        rules = tuple(x.strip() for x in args.rules.split(",") if x.strip())
        summary = run_daily_scan(
            args.bundle,
            output_dir=args.output_dir,
            as_of=args.as_of,
            lookback_calendar_days=args.lookback_calendar_days,
            update_ledger=args.update_ledger,
            ledger_path=args.ledger,
            tracked_rules=rules or DEFAULT_TRACKED_RULES,
            profit_take=args.profit_take,
            stop_loss=args.stop_loss,
            horizon=args.horizon,
        )
        print(summary)
        return 0

    if args.command == "paper-track":
        rules = tuple(x.strip() for x in args.rules.split(",") if x.strip())
        summary = update_paper_track(
            args.bundle,
            ledger_path=args.ledger,
            as_of=args.as_of,
            backfill_sessions=args.backfill_sessions,
            lookback_calendar_days=args.lookback_calendar_days,
            rules=rules or DEFAULT_TRACKED_RULES,
            profit_take=args.profit_take,
            stop_loss=args.stop_loss,
            horizon=args.horizon,
            max_entry_session_gap=args.max_entry_gap,
        )
        print(summary)
        return 0

    if args.command == "merge-ledgers":
        report = merge_paper_track_ledgers(
            args.ledger_a,
            args.ledger_b,
            args.output,
            expected_a=args.expected_a,
            expected_b=args.expected_b,
            expected_overlap=args.expected_overlap,
            expected_total=args.expected_total,
            report_path=args.report,
            dry_run=args.dry_run,
            allow_default_exit_mode=args.allow_default_exit_mode,
        )
        print(report)
        return 0

    if args.command == "rule-g-study":
        from .research.rule_g_study import run_rule_g_study

        def _rgs_progress(step: int, total: int, msg: str) -> None:
            pct = int(round(100.0 * step / max(1, total)))
            filled = int(round(20.0 * step / max(1, total)))
            bar = "█" * filled + "░" * (20 - filled)
            print(f"[{bar}] {pct:3d}% ({step}/{total}) {msg}", flush=True)

        res = run_rule_g_study(
            args.bundle,
            output_dir=args.output_dir,
            horizon=args.horizon,
            fixed_pt=args.fixed_pt,
            fixed_sl=args.fixed_sl,
            cooldown_sessions=args.cooldown,
            discovery_frac=args.discovery_frac,
            block_len=args.block_len,
            n_boot=args.n_boot,
            n_random_seeds=args.n_random_seeds,
            seed=args.seed,
            progress_cb=_rgs_progress,
        )
        print(res)
        return 0

    if args.command == "scan":
        if args.limit <= 0:
            raise SystemExit("--limit must be positive")
        source_name = _provider_name(_selected_source(args, settings))
        adjustment_type = (args.adjustment or settings.adjustment or "raw").strip().lower()
        policy_version = _selected_policy(source_name, args.policy_version)
        if args.dry_run:
            print(
                f"Would export latest-session candidates ({source_name}/{adjustment_type}, "
                f"policy={policy_version or 'n/a'}) with amount_ratio_1d >= "
                f"{args.min_amount_ratio:.2f} and return_1d >= {args.min_return_1d:.2%}."
            )
            return 0
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            candidates = store.query_df(
                "SELECT f.stock_code, sm.name, sm.instrument_type, f.trade_date, "
                "f.amount_ratio_1d, f.amount_ratio_3d, f.return_1d, f.return_3d, f.return_5d, "
                "f.median_amount_20, f.active_days_20, f.zero_volume_ratio_20, "
                "f.distance_to_20d_high, f.volatility_20 "
                "FROM daily_features f "
                "JOIN security_master sm ON f.stock_code = sm.stock_code "
                "WHERE sm.instrument_type IN ('ordinary', 'ordinary_candidate') "
                "AND COALESCE(f.source, 'hk_auto') = ? AND COALESCE(f.adjustment_type, 'raw') = ? "
                "AND COALESCE(f.policy_version, '') = ? "
                "AND f.trade_date = ("
                "  SELECT MAX(trade_date) FROM daily_features "
                "  WHERE COALESCE(source, 'hk_auto') = ? AND COALESCE(adjustment_type, 'raw') = ? "
                "  AND COALESCE(policy_version, '') = ?"
                ") "
                "AND f.amount_ratio_1d >= ? AND f.return_1d >= ? "
                "ORDER BY f.amount_ratio_1d DESC, f.return_1d DESC LIMIT ?",
                [
                    source_name, adjustment_type, policy_version,
                    source_name, adjustment_type, policy_version,
                    args.min_amount_ratio, args.min_return_1d, args.limit,
                ],
            )
        path = settings.reports_dir / "daily_candidates_latest.csv"
        candidates.to_csv(path, index=False)
        print(f"Exported {len(candidates):,} candidates to {path}")
        return 0

    if args.command == "monte-carlo":
        res = run_monte_carlo_search(
            args.bundle,
            output_dir=args.output_dir,
            n_signals=args.n_signals,
            n_exits=args.n_exits,
            seed=args.seed,
            min_train_signals=args.min_train_signals,
            top_k=args.top_k,
            cooldown_sessions=args.cooldown,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        )
        print(
            f"Monte Carlo finished in {res['elapsed_seconds']}s: "
            f"{res['n_trials_evaluated']:,}/{res['n_trials_total']:,} evaluated, "
            f"z_bar={res['bonferroni_z_bar']}, robust_discovered={res['robust_discovered_count']}"
        )
        print(f"Report: {res['report_md']}")
        return 0

    if args.command == "touch-study":
        horizons = tuple(int(x.strip()) for x in str(args.horizons).split(",") if x.strip())
        targets = tuple(float(x.strip()) for x in str(args.targets).split(",") if x.strip())
        res = run_touch_study(
            args.bundle,
            output_dir=args.output_dir,
            n_signals=args.n_signals,
            horizons=horizons,
            targets=targets,
            seed=args.seed,
            min_train_signals=args.min_train_signals,
            per_xy_top=args.per_xy_top,
            cooldown_sessions=args.cooldown,
            clean_stop=args.clean_stop,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        )
        s = res["summary"]
        print(
            f"Touch study finished in {s['elapsed_seconds']}s: "
            f"{s['n_trials_evaluated']:,}/{s['n_trials_total']:,} evaluated, "
            f"z_bar={s['bonferroni_z_bar']}, robust_liquid={s['robust_liquid_discovered_count']}"
        )
        print(f"Report: {res['report_md']}")
        return 0

    if args.command == "pullback-study":
        from .research.pullback_study import run_pullback_study

        res = run_pullback_study(
            args.bundle,
            output_dir=args.output_dir,
            cooldown_sessions=args.cooldown,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        )
        s = res["summary"]
        print(f"Pullback study finished in {s['elapsed_seconds']}s: {len(s['rules_evaluated'])} rules x {len(s['entry_modes'])} modes")
        print(f"Report: {res['report_md']}")
        return 0

    if args.command == "ml-alpha":
        from .research.ml_alpha import run_ml_alpha_study

        res = run_ml_alpha_study(
            args.bundle,
            output_dir=args.output_dir,
            backend=args.backend,
            horizon=args.horizon,
            initial_sl=args.initial_sl,
            ratchet_arm=args.ratchet_arm,
            ratchet_lock=args.ratchet_lock,
            trail_arm=args.trail_arm,
            trail_pct=args.trail_pct,
            fixed_pt=args.fixed_pt,
            fixed_sl=args.fixed_sl,
            max_entry_session_gap=args.max_entry_gap,
            top_k_daily=args.top_k,
            max_slots=args.max_slots,
            n_folds=args.n_folds,
            seed=args.seed,
            record_paper=args.record_paper,
            paper_dir=args.paper_dir,
        )
        s = res["summary"]
        ic_s = f"{s['mean_rank_ic']:.4f}" if s.get("mean_rank_ic") is not None else "n/a"
        models_run = s.get("models_run") or [s["backend"]]
        unavail = s.get("unavailable_backends") or {}
        rb_d = s.get("random_baseline_200seed") or {}
        rep_err = rb_d.get("rep_seed_replay_abs_diff")
        rep_s = f"{float(rep_err):.1e}" if rep_err is not None else "n/a"
        print(
            f"ML Alpha v4.1 finished in {s['elapsed_seconds']}s: primary={s['backend']}, "
            f"models_run={','.join(models_run)}, ensemble={bool(s.get('ensemble_included'))}, "
            f"mtm={s.get('mtm_mode', 'legacy')}, entry=T+{s.get('max_entry_session_gap', 1)}, "
            f"delayed_excl={s.get('delayed_resume_excluded_count', 0)}, "
            f"tail_censored_excl={s.get('tail_right_censored_excluded_count', 0)}, "
            f"post_halt_ret={s.get('early_exit_post_halt_or_gap_retained_count', 0)}, "
            f"post_bad_ret={s.get('early_exit_post_bad_bar_retained_count', 0)}, "
            f"nav_ok={s.get('nav_bridge_all_passed', True)}, rep_err={rep_s}, "
            f"daily_rank_ic={ic_s}, audit_trades={s.get('oos_audit_trade_count', 0)}, "
            f"paper_live={s.get('paper_live_recorded_count', 0)}"
        )
        for bn, err_txt in unavail.items():
            print(f"[WARN] Optional backend '{bn}' skipped: {err_txt}")
        print(f"Report: {res['report_md']}")
        print(f"Trades: {res.get('oos_trades_csv', '')}")
        print(f"Attribution: {res.get('daily_attribution_csv', '')}")
        print(f"PositionPnL: {res.get('daily_position_pnl_csv', '')}")
        print(f"ExclusionAudit: {res.get('data_exclusion_audit_csv', '')}")
        print(f"Liquidity: {res.get('liquidity_tiers_csv', '')}")
        return 0

    if args.command == "serve":
        repo_root = Path(args.repo_root).resolve() if args.repo_root else Path.cwd().resolve()
        cfg_path = Path(args.config).resolve() if args.config else None
        run_server(
            repo_root,
            host=args.host,
            port=args.port,
            open_browser=args.open,
            config_path=cfg_path,
            db_path=settings.db_path,
        )
        return 0

    if args.command == "reclassify-securities":
        import json

        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            res = store.reclassify_security_master(dry_run=bool(args.dry_run))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "status":
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            counts = store.query_df(
                "SELECT source, adjustment_type, COALESCE(policy_version, '') AS policy_version, "
                "COUNT(*) AS rows, COUNT(DISTINCT stock_code) AS securities, "
                "MIN(trade_date) AS first_date, MAX(trade_date) AS last_date "
                "FROM daily_bars GROUP BY source, adjustment_type, COALESCE(policy_version, '') "
                "ORDER BY source, adjustment_type, policy_version"
            )
            pcounts = store.query_df(
                "SELECT provider_name, adjustment_type, "
                "COUNT(*) AS versions, "
                "COUNT(DISTINCT (stock_code, trade_date)) AS latest_rows, "
                "COUNT(DISTINCT stock_code) AS securities, "
                "MIN(trade_date) AS first_date, MAX(trade_date) AS last_date "
                "FROM provider_daily_bars GROUP BY provider_name, adjustment_type ORDER BY provider_name, adjustment_type"
            )
            hkex_q_df = store.query_df(
                "SELECT COUNT(*) AS rows, COUNT(DISTINCT stock_code) AS securities, "
                "SUM(CASE WHEN suspended THEN 1 ELSE 0 END) AS suspended_rows, "
                "MIN(trade_date) AS first_date, MAX(trade_date) AS last_date "
                "FROM hkex_official_quotes"
            )
            ca_count = store.query_df("SELECT COUNT(*) AS n FROM corporate_action_events").iloc[0, 0]
            audit_df = store.query_df(
                "SELECT adjustment_type, conflict_type, COUNT(*) AS rows FROM cross_source_audit "
                "GROUP BY adjustment_type, conflict_type ORDER BY adjustment_type, rows DESC"
            )
            canon_count = store.query_df("SELECT COUNT(*) AS n FROM canonical_daily_bars").iloc[0, 0]
            universe = store.query_df("SELECT COUNT(*) AS securities FROM security_master")
            registry = store.query_df("""
                SELECT COUNT(*) AS listing_rows,
                       COUNT(DISTINCT issue_id) AS issues,
                       COUNT(DISTINCT stock_code) AS stock_codes
                FROM historical_security_listing
            """)
            historical_quotes = store.query_df("""
                SELECT COUNT(*) AS rows,
                       COUNT(DISTINCT issue_id) AS issues,
                       MIN(trade_date) AS first_date,
                       MAX(trade_date) AS last_date
                FROM historical_security_quote
            """)
            states = store.query_df("SELECT status, COUNT(*) AS count FROM ingestion_state GROUP BY status")
            feature_count = store.query_df("SELECT COUNT(*) AS n FROM daily_features").iloc[0, 0]
            label_count = store.query_df("SELECT COUNT(*) AS n FROM forward_labels").iloc[0, 0]
        print(f"Universe securities: {int(universe.iloc[0, 0]) if not universe.empty else 0}")
        if not registry.empty:
            registry_row = registry.iloc[0]
            print(
                f"Historical registry: {int(registry_row['listing_rows']):,} listing rows; "
                f"{int(registry_row['issues']):,} issues; "
                f"{int(registry_row['stock_codes']):,} codes."
            )
        if not historical_quotes.empty:
            quotes_row = historical_quotes.iloc[0]
            print(
                f"Webb-site quotes: {int(quotes_row['rows']):,} rows; "
                f"{int(quotes_row['issues']):,} issues; "
                f"{quotes_row['first_date']} to {quotes_row['last_date']}."
            )
        print("\n[daily_bars]")
        print(counts.to_string(index=False) if not counts.empty else "No daily bars stored yet.")
        print("\n[provider_daily_bars]")
        print(pcounts.to_string(index=False) if not pcounts.empty else "No provider daily bars stored yet.")
        if not hkex_q_df.empty and int(hkex_q_df.iloc[0]["rows"]) > 0:
            hq = hkex_q_df.iloc[0]
            print(
                f"\nHKEX official quotes: {int(hq['rows']):,} rows; "
                f"{int(hq['securities']):,} securities; "
                f"suspended={int(hq['suspended_rows'] or 0):,}; "
                f"{hq['first_date']} to {hq['last_date']}"
            )
        print(f"Corporate actions: {int(ca_count):,}; canonical daily bars: {int(canon_count):,}")
        if not audit_df.empty:
            print("\n[cross_source_audit]")
            print(audit_df.to_string(index=False))
        print("\n[ingestion_state]")
        print(states.to_string(index=False) if not states.empty else "No ingestion states yet.")
        print(f"\nFeature rows: {feature_count:,}; label rows: {label_count:,}")
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        raise SystemExit(_run(args))
    except RateLimitError as exc:
        logging.getLogger(__name__).error("%s", exc)
        raise SystemExit(2) from exc
    except KeyboardInterrupt:
        logging.getLogger(__name__).warning("Interrupted. Progress is persisted; rerun to resume.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
