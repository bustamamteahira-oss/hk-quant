from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from .config import hong_kong_today, load_settings
from .features.price_volume import compute_features_for_security
from .ingestion import audit_bars, backfill_bars, create_validation_batch, import_webbsite_quotes, import_webbsite_registry, read_codes_file, sync_universe, update_daily
from .ingestion.validation import validate_candidate_codes
from .ingestion.common import normalize_source_name, provider_storage_name
from .labels.mfe_mae import compute_labels_for_security
from .providers.base import RateLimitError
from .research.event_study import run_event_study, write_event_study_report
from .storage.duckdb_store import DuckDBStore


SOURCE_CHOICES = [
    "auto", "tencent", "tickflow", "sina", "akshare_sina",
    "eastmoney", "akshare", "akshare_eastmoney", "stooq", "stooq_archive",
    "369", "provider_369",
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

    backfill = sub.add_parser("backfill-bars", help="Backfill daily bars with resume support")
    backfill.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    backfill.add_argument("--start", type=_date, default=None)
    backfill.add_argument("--end", type=_date, default=None)
    backfill.add_argument("--limit", type=int, default=None)
    backfill.add_argument("--exclude-unknown", action="store_true", help="Use only classified ordinary candidates")
    backfill.add_argument("--force", action="store_true")
    backfill.add_argument("--retry-failed", action="store_true")
    backfill.add_argument("--codes-file", default=None, help="CSV manifest with a stock_code column")
    backfill.add_argument("--dry-run", action="store_true")

    batch = sub.add_parser(
        "prepare-validation-batch",
        help="Create a reproducible, board-stratified ordinary-equity validation manifest",
    )
    batch.add_argument("--size", type=int, default=50)
    batch.add_argument("--seed", type=int, default=20261222)
    batch.add_argument("--output", default=None)
    batch.add_argument("--include-existing-bars", action="store_true")
    batch.add_argument("--dry-run", action="store_true")

    update = sub.add_parser("update-daily", help="Refresh current universe and recent bars")
    update.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    update.add_argument("--lookback-days", type=int, default=10)
    update.add_argument("--dry-run", action="store_true")

    audit = sub.add_parser("audit-bars", help="Write bar coverage and data-quality reports")
    audit.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    audit.add_argument("--sample-size", type=int, default=50)
    audit.add_argument("--codes-file", default=None, help="Audit only securities in this CSV manifest")
    audit.add_argument("--dry-run", action="store_true")

    features = sub.add_parser("build-features", help="Build price/volume features")
    features.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    features.add_argument("--dry-run", action="store_true")

    labels = sub.add_parser("build-labels", help="Build forward MFE/MAE labels")
    labels.add_argument("--source", choices=SOURCE_CHOICES, default=None)
    labels.add_argument("--horizons", default=None)
    labels.add_argument("--dry-run", action="store_true")

    study = sub.add_parser("event-study", help="Evaluate volume/price event conditions")
    study.add_argument("--horizon", type=int, default=20)
    study.add_argument("--cooldown", type=int, default=None)
    study.add_argument("--dry-run", action="store_true")

    scan = sub.add_parser("scan", help="Export latest rule-based volume/price candidates")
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

    sub.add_parser("status", help="Show local database coverage")
    return parser


def _provider_name(source: str) -> str:
    return provider_storage_name(source)


def _selected_source(args: argparse.Namespace, settings) -> str:
    return normalize_source_name(args.source or settings.default_source)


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
                    codes = validate_candidate_codes(store, manifest_codes)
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
        adjustment_type = settings.adjustment or "raw"
        if args.dry_run:
            if args.codes_file:
                manifest_codes = read_codes_file(args.codes_file)
                with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                    manifest_codes = validate_candidate_codes(store, manifest_codes)
                print(
                    f"Would audit {source_name}/{adjustment_type} bars for "
                    f"{len(manifest_codes)} manifest securities."
                )
            else:
                print(f"Would audit {source_name}/{adjustment_type} bars and sample {args.sample_size} securities.")
            return 0
        stock_codes = None
        report_tag = None
        if args.codes_file:
            manifest_codes = read_codes_file(args.codes_file)
            with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                stock_codes = validate_candidate_codes(store, manifest_codes)
            report_tag = Path(args.codes_file).stem
        summary = audit_bars(
            settings, sample_size=args.sample_size, source=source_name,
            adjustment_type=adjustment_type, stock_codes=stock_codes,
            report_tag=report_tag,
        )
        print(summary)
        report_name = f"data_quality_{report_tag}.md" if report_tag else "data_quality_latest.md"
        print(f"Wrote {settings.reports_dir / report_name}")
        return 0

    if args.command == "build-features":
        source_name = _provider_name(_selected_source(args, settings))
        adjustment_type = settings.adjustment or "raw"
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            codes = store.query_df(
                "SELECT DISTINCT stock_code FROM daily_bars "
                "WHERE source = ? AND adjustment_type = ? ORDER BY stock_code",
                [source_name, adjustment_type],
            )["stock_code"].tolist()
            total = store.query_df(
                "SELECT COUNT(*) AS n FROM daily_bars WHERE source = ? AND adjustment_type = ?",
                [source_name, adjustment_type],
            ).iloc[0, 0]
            if args.dry_run:
                print(f"Would compute features for {total:,} bars across {len(codes):,} securities.")
                return 0
            store.clear_table("daily_features")
            total_rows = 0
            for code in codes:
                bars = store.query_df(
                    "SELECT stock_code, trade_date, open, high, low, close, volume, amount, turnover_rate "
                    "FROM daily_bars WHERE source = ? AND adjustment_type = ? AND stock_code = ? ORDER BY trade_date",
                    [source_name, adjustment_type, code],
                )
                frame = compute_features_for_security(bars, rolling_windows=settings.rolling_windows)
                store.append_frame("daily_features", frame)
                total_rows += len(frame)
        print(f"Built {total_rows:,} feature rows across {len(codes):,} securities.")
        return 0

    if args.command == "build-labels":
        source_name = _provider_name(_selected_source(args, settings))
        adjustment_type = settings.adjustment or "raw"
        raw_horizons = args.horizons or ",".join(str(value) for value in settings.horizons)
        try:
            horizons = tuple(sorted({int(x.strip()) for x in raw_horizons.split(",") if x.strip()}))
            if not horizons or any(x <= 0 for x in horizons):
                raise ValueError
        except ValueError as exc:
            raise SystemExit("--horizons must contain positive integers, e.g. 10,20,30") from exc
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            codes = store.query_df(
                "SELECT DISTINCT stock_code FROM daily_bars "
                "WHERE source = ? AND adjustment_type = ? ORDER BY stock_code",
                [source_name, adjustment_type],
            )["stock_code"].tolist()
            total = store.query_df(
                "SELECT COUNT(*) AS n FROM daily_bars WHERE source = ? AND adjustment_type = ?",
                [source_name, adjustment_type],
            ).iloc[0, 0]
            if args.dry_run:
                print(f"Would compute horizons {horizons} for {total:,} bars across {len(codes):,} securities.")
                return 0
            store.clear_table("forward_labels")
            total_rows = 0
            for code in codes:
                bars = store.query_df(
                    "SELECT stock_code, trade_date, open, high, low, close, volume "
                    "FROM daily_bars WHERE source = ? AND adjustment_type = ? AND stock_code = ? ORDER BY trade_date",
                    [source_name, adjustment_type, code],
                )
                frame = compute_labels_for_security(bars, horizons=horizons)
                store.append_frame("forward_labels", frame)
                total_rows += len(frame)
        print(f"Built {total_rows:,} label rows across {len(codes):,} securities.")
        return 0

    if args.command == "event-study":
        if args.horizon <= 0:
            raise SystemExit("--horizon must be positive")
        cooldown = args.cooldown if args.cooldown is not None else settings.event_cooldown_sessions
        if cooldown < 1:
            raise SystemExit("--cooldown must be >= 1")
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            if args.dry_run:
                features_n = store.query_df("SELECT COUNT(*) AS n FROM daily_features").iloc[0, 0]
                labels_n = store.query_df(
                    "SELECT COUNT(*) AS n FROM forward_labels WHERE horizon = ?", [args.horizon]
                ).iloc[0, 0]
                print(
                    f"Would run {args.horizon}-session event study over "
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
                "JOIN security_master sm ON sm.stock_code = f.stock_code "
                "AND sm.instrument_type IN ('ordinary', 'ordinary_candidate') "
                "WHERE l.horizon = ? AND l.label_status = 'complete_raw_unadjusted' "
                "AND f.amount_ratio_1d IS NOT NULL AND f.return_1d IS NOT NULL "
                "AND l.mfe IS NOT NULL AND l.mae IS NOT NULL",
                [args.horizon],
            ).iloc[0].to_dict()
            baseline = {key: (0 if pd.isna(value) else value) for key, value in baseline.items()}
            sessions = store.query_df(
                "SELECT DISTINCT trade_date FROM daily_features ORDER BY trade_date"
            )["trade_date"].tolist()
            candidates = store.query_df(
                "SELECT f.stock_code, f.trade_date, f.amount_ratio_1d, f.return_1d, "
                "l.signal_date, l.horizon, l.mfe, l.mae, l.label_status "
                "FROM daily_features f JOIN forward_labels l "
                "ON f.stock_code = l.stock_code AND f.trade_date = l.signal_date "
                "JOIN security_master sm ON sm.stock_code = f.stock_code "
                "AND sm.instrument_type IN ('ordinary', 'ordinary_candidate') "
                "WHERE l.horizon = ? AND l.label_status = 'complete_raw_unadjusted' "
                "AND f.amount_ratio_1d >= 2.0 AND f.return_1d >= 0.03",
                [args.horizon],
            )
        result = run_event_study(
            candidates[["stock_code", "trade_date", "amount_ratio_1d", "return_1d"]],
            candidates[["stock_code", "signal_date", "horizon", "mfe", "mae", "label_status"]],
            cooldown_sessions=cooldown, baseline=baseline, session_dates=sessions,
            horizon=args.horizon,
        )
        csv_path, md_path = write_event_study_report(result, settings.reports_dir)
        print(f"Wrote {csv_path} and {md_path}; configurations={len(result)}")
        return 0

    if args.command == "scan":
        if args.limit <= 0:
            raise SystemExit("--limit must be positive")
        if args.dry_run:
            print(
                f"Would export latest-session candidates with amount_ratio_1d >= "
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
                "AND f.trade_date = (SELECT MAX(trade_date) FROM daily_features) "
                "AND f.amount_ratio_1d >= ? AND f.return_1d >= ? "
                "ORDER BY f.amount_ratio_1d DESC, f.return_1d DESC LIMIT ?",
                [args.min_amount_ratio, args.min_return_1d, args.limit],
            )
        path = settings.reports_dir / "daily_candidates_latest.csv"
        candidates.to_csv(path, index=False)
        print(f"Exported {len(candidates):,} candidates to {path}")
        return 0

    if args.command == "status":
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            counts = store.query_df(
                "SELECT source, adjustment_type, COUNT(*) AS rows, COUNT(DISTINCT stock_code) AS securities, "
                "MIN(trade_date) AS first_date, MAX(trade_date) AS last_date "
                "FROM daily_bars GROUP BY source, adjustment_type ORDER BY source, adjustment_type"
            )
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
        print(counts.to_string(index=False) if not counts.empty else "No daily bars stored yet.")
        print(states.to_string(index=False) if not states.empty else "No ingestion states yet.")
        print(f"Feature rows: {feature_count:,}; label rows: {label_count:,}")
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
