from __future__ import annotations

import argparse
import logging
from datetime import date

from .config import hong_kong_today, load_settings
from .features.price_volume import compute_features_for_security
from .ingestion import audit_bars, backfill_bars, sync_universe, update_daily
from .labels.mfe_mae import compute_labels_for_security
from .research.event_study import run_event_study, write_event_study_report
from .storage.duckdb_store import DuckDBStore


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
    universe.add_argument("--source", choices=["akshare", "369"], default="akshare")
    universe.add_argument("--dry-run", action="store_true")

    backfill = sub.add_parser("backfill-bars", help="Backfill daily bars with resume support")
    backfill.add_argument("--source", choices=["akshare", "369"], default="akshare")
    backfill.add_argument("--start", type=_date, default=date(2000, 1, 1))
    backfill.add_argument("--end", type=_date, default=hong_kong_today())
    backfill.add_argument("--limit", type=int, default=None)
    backfill.add_argument("--exclude-unknown", action="store_true", help="Use only classified ordinary candidates")
    backfill.add_argument("--force", action="store_true")
    backfill.add_argument("--retry-failed", action="store_true")
    backfill.add_argument("--dry-run", action="store_true")

    update = sub.add_parser("update-daily", help="Refresh current universe and recent bars")
    update.add_argument("--source", choices=["akshare", "369"], default="akshare")
    update.add_argument("--lookback-days", type=int, default=10)
    update.add_argument("--dry-run", action="store_true")

    audit = sub.add_parser("audit-bars", help="Write bar coverage and data-quality reports")
    audit.add_argument("--source", default="akshare_eastmoney")
    audit.add_argument("--sample-size", type=int, default=50)
    audit.add_argument("--dry-run", action="store_true")

    features = sub.add_parser("build-features", help="Build price/volume features")
    features.add_argument("--source", default="akshare_eastmoney")
    features.add_argument("--dry-run", action="store_true")

    labels = sub.add_parser("build-labels", help="Build forward MFE/MAE labels")
    labels.add_argument("--source", default="akshare_eastmoney")
    labels.add_argument("--horizons", default="10,20,30")
    labels.add_argument("--dry-run", action="store_true")

    study = sub.add_parser("event-study", help="Evaluate volume/price event conditions")
    study.add_argument("--cooldown", type=int, default=10)
    study.add_argument("--dry-run", action="store_true")

    scan = sub.add_parser("scan", help="Export latest rule-based volume/price candidates")
    scan.add_argument("--min-amount-ratio", type=float, default=2.0)
    scan.add_argument("--min-return-1d", type=float, default=0.03)
    scan.add_argument("--limit", type=int, default=100)
    scan.add_argument("--dry-run", action="store_true")

    status = sub.add_parser("status", help="Show local database coverage")
    status.add_argument("--dry-run", action="store_true")
    return parser


def _provider_name(source: str) -> str:
    return "akshare_eastmoney" if source == "akshare" else "provider_369"


def _run(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "sync-universe":
        if args.dry_run:
            print(f"Would fetch current HK securities from {args.source}.")
            return 0
        frame = sync_universe(settings, args.source)
        print(f"Saved {len(frame):,} securities: {frame.instrument_type.value_counts().to_dict()}")
        return 0

    if args.command == "backfill-bars":
        if args.limit is not None and args.limit <= 0:
            raise SystemExit("--limit must be positive")
        if args.dry_run:
            with DuckDBStore(settings.db_path, settings.raw_dir) as store:
                codes = store.get_universe(include_unknown=not args.exclude_unknown)
            count = min(len(codes), args.limit) if args.limit else len(codes)
            print(f"Would backfill {count:,} securities from {args.start} to {args.end} using {args.source}.")
            return 0
        counts = backfill_bars(
            settings, source=args.source, start_date=args.start, end_date=args.end,
            limit=args.limit, include_unknown=not args.exclude_unknown,
            force=args.force, retry_failed=args.retry_failed,
        )
        print(counts)
        return 0 if counts["failed"] == 0 else 2

    if args.command == "update-daily":
        if args.lookback_days < 1:
            raise SystemExit("--lookback-days must be >= 1")
        if args.dry_run:
            print(f"Would refresh current universe and recent bars (lookback={args.lookback_days} days).")
            return 0
        counts = update_daily(settings, source=args.source, lookback_days=args.lookback_days)
        print(counts)
        return 0 if counts["failed"] == 0 else 2

    if args.command == "audit-bars":
        if args.dry_run:
            print(f"Would audit {args.source} bars and sample {args.sample_size} securities.")
            return 0
        summary = audit_bars(settings, sample_size=args.sample_size, source=args.source)
        print(summary)
        print(f"Wrote {settings.reports_dir / 'data_quality_latest.md'}")
        return 0

    if args.command == "build-features":
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            codes = store.query_df(
                "SELECT DISTINCT stock_code FROM daily_bars WHERE source = ? AND adjustment_type = 'raw' ORDER BY stock_code",
                [args.source],
            )["stock_code"].tolist()
            total = store.query_df(
                "SELECT COUNT(*) AS n FROM daily_bars WHERE source = ? AND adjustment_type = 'raw'",
                [args.source],
            ).iloc[0, 0]
            if args.dry_run:
                print(f"Would compute features for {total:,} bars across {len(codes):,} securities.")
                return 0
            store.clear_table("daily_features")
            total_rows = 0
            for code in codes:
                bars = store.query_df(
                    "SELECT stock_code, trade_date, open, high, low, close, volume, amount, turnover_rate "
                    "FROM daily_bars WHERE source = ? AND adjustment_type = 'raw' AND stock_code = ? ORDER BY trade_date",
                    [args.source, code],
                )
                frame = compute_features_for_security(bars)
                store.append_frame("daily_features", frame)
                total_rows += len(frame)
        print(f"Built {total_rows:,} feature rows across {len(codes):,} securities.")
        return 0

    if args.command == "build-labels":
        try:
            horizons = tuple(sorted({int(x.strip()) for x in args.horizons.split(",") if x.strip()}))
            if not horizons or any(x <= 0 for x in horizons):
                raise ValueError
        except ValueError as exc:
            raise SystemExit("--horizons must contain positive integers, e.g. 10,20,30") from exc
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            codes = store.query_df(
                "SELECT DISTINCT stock_code FROM daily_bars WHERE source = ? AND adjustment_type = 'raw' ORDER BY stock_code",
                [args.source],
            )["stock_code"].tolist()
            total = store.query_df(
                "SELECT COUNT(*) AS n FROM daily_bars WHERE source = ? AND adjustment_type = 'raw'",
                [args.source],
            ).iloc[0, 0]
            if args.dry_run:
                print(f"Would compute horizons {horizons} for {total:,} bars across {len(codes):,} securities.")
                return 0
            store.clear_table("forward_labels")
            total_rows = 0
            for code in codes:
                bars = store.query_df(
                    "SELECT stock_code, trade_date, open, high, low, close, volume "
                    "FROM daily_bars WHERE source = ? AND adjustment_type = 'raw' AND stock_code = ? ORDER BY trade_date",
                    [args.source, code],
                )
                frame = compute_labels_for_security(bars, horizons=horizons)
                store.append_frame("forward_labels", frame)
                total_rows += len(frame)
        print(f"Built {total_rows:,} label rows across {len(codes):,} securities.")
        return 0

    if args.command == "event-study":
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            if args.dry_run:
                features_n = store.query_df("SELECT COUNT(*) AS n FROM daily_features").iloc[0, 0]
                labels_n = store.query_df("SELECT COUNT(*) AS n FROM forward_labels").iloc[0, 0]
                print(f"Would run event study over {features_n:,} features and {labels_n:,} labels.")
                return 0
            baseline = store.query_df(
                "SELECT COUNT(*) AS baseline_n, "
                "AVG(CASE WHEN l.mfe >= 0.20 THEN 1.0 ELSE 0.0 END) AS baseline_hit20, "
                "AVG(CASE WHEN l.mfe >= 0.30 THEN 1.0 ELSE 0.0 END) AS baseline_hit30, "
                "AVG(CASE WHEN l.mfe >= 0.50 THEN 1.0 ELSE 0.0 END) AS baseline_hit50 "
                "FROM daily_features f JOIN forward_labels l "
                "ON f.stock_code = l.stock_code AND f.trade_date = l.signal_date "
                "WHERE l.horizon = 20 AND l.label_status = 'complete_raw_unadjusted' "
                "AND f.amount_ratio_1d IS NOT NULL AND f.return_1d IS NOT NULL "
                "AND l.mfe IS NOT NULL AND l.mae IS NOT NULL"
            ).iloc[0].to_dict()
            baseline = {key: (0 if value is None else value) for key, value in baseline.items()}
            sessions = store.query_df("SELECT DISTINCT trade_date FROM daily_features ORDER BY trade_date")["trade_date"].tolist()
            candidates = store.query_df(
                "SELECT f.stock_code, f.trade_date, f.amount_ratio_1d, f.return_1d, "
                "l.signal_date, l.horizon, l.mfe, l.mae, l.label_status "
                "FROM daily_features f JOIN forward_labels l "
                "ON f.stock_code = l.stock_code AND f.trade_date = l.signal_date "
                "WHERE l.horizon = 20 AND l.label_status = 'complete_raw_unadjusted' "
                "AND f.amount_ratio_1d >= 2.0 AND f.return_1d >= 0.03"
            )
        result = run_event_study(
            candidates[["stock_code", "trade_date", "amount_ratio_1d", "return_1d"]],
            candidates[["stock_code", "signal_date", "horizon", "mfe", "mae", "label_status"]],
            cooldown_sessions=args.cooldown, baseline=baseline, session_dates=sessions,
        )
        csv_path, md_path = write_event_study_report(result, settings.reports_dir)
        print(f"Wrote {csv_path} and {md_path}; configurations={len(result)}")
        return 0

    if args.command == "scan":
        if args.limit <= 0:
            raise SystemExit("--limit must be positive")
        if args.dry_run:
            print(f"Would export latest candidates with amount_ratio_1d >= {args.min_amount_ratio:.2f} and return_1d >= {args.min_return_1d:.2%}.")
            return 0
        with DuckDBStore(settings.db_path, settings.raw_dir) as store:
            candidates = store.query_df(
                "WITH latest AS (SELECT stock_code, MAX(trade_date) AS trade_date FROM daily_features GROUP BY stock_code) "
                "SELECT f.stock_code, sm.name, f.trade_date, f.amount_ratio_1d, f.amount_ratio_3d, "
                "f.return_1d, f.return_3d, f.return_5d, f.median_amount_20, f.active_days_20, "
                "f.zero_volume_ratio_20, f.distance_to_20d_high, f.volatility_20 "
                "FROM daily_features f JOIN latest x ON f.stock_code = x.stock_code AND f.trade_date = x.trade_date "
                "LEFT JOIN security_master sm ON f.stock_code = sm.stock_code "
                "WHERE f.amount_ratio_1d >= ? AND f.return_1d >= ? "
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
            states = store.query_df("SELECT status, COUNT(*) AS count FROM ingestion_state GROUP BY status")
            feature_count = store.query_df("SELECT COUNT(*) AS n FROM daily_features").iloc[0, 0]
            label_count = store.query_df("SELECT COUNT(*) AS n FROM forward_labels").iloc[0, 0]
        print(f"Universe securities: {int(universe.iloc[0, 0]) if not universe.empty else 0}")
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
    except KeyboardInterrupt:
        logging.getLogger(__name__).warning("Interrupted. Progress is persisted; rerun to resume.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
