# Development specification v0.1

## Objective

Build a reproducible daily research pipeline for Hong Kong listed shares to investigate whether low-attention securities with unusual turnover and price activity have elevated odds of large favorable excursions over the next 10/20/30 sessions.

This is not an order execution system. Human review remains responsible for entry/exit decisions.

## Scope

- HKEX current securities snapshot plus replaceable daily providers (Tencent, Sina, Eastmoney, TickFlow) and local Stooq archive.
- Raw Parquet archive and DuckDB normalized store.
- Data-quality reporting and resumable backfill.
- Price/volume feature generation.
- Forward MFE/MAE labels using next-observed-session open with a suspension-gap guard.
- Simple volume/price event study and latest candidate export.
- Optional 369 provider adapter; offline Webb-site stockListings CSV importer stored separately from daily_bars.

Out of scope: automated trading, intraday order-book impact model, complete delisted security history, complete corporate actions, announcement NLP, full PIT fundamentals, and neural networks.

## Selected free-data source architecture

### Multi-provider daily data

Use the HKEX List of Securities workbook for the current master. Daily bars default to Tencent raw HK K-line, then Sina, Eastmoney and TickFlow fallbacks. Preserve provider-native responses before transformation and stop calling any provider immediately after a throttle response.

Tencent is the first provider in the default auto route. One response is capped at 2,000 bars; the adapter pages backwards to retrieve longer periods. Provider-specific raw files and actual provider provenance must be retained. Amount remains NULL unless provided and validated; never synthesize it as close times volume.

TickFlow is optional and installed through the tickflow extra. Stooq is a manually downloaded local archive and must not be filtered by the current security list.

### Optional 369

## Repository design

- \`providers/\`: replaceable market-data source adapters.
- \`normalization.py\`: five-digit security code, field mapping, bilingual instrument-type hints.
- \`storage/\`: DuckDB tables, legacy schema migration and raw Parquet archive.
- \`ingestion/\`: universe sync, rate-limited backfill, incremental update, audit.
- \`features/\`: point-in-time price/volume features.
- \`labels/\`: vectorized forward MFE/MAE and target time.
- \`research/\`: event aggregation and output reports.
- \`cli.py\`: deterministic command interface.

## Universe and instrument classification

The default universe mode is \`current_survivors_backfill\`, not a historical point-in-time universe.

Simplified and traditional Chinese name patterns identify common warrants/CBBCs, ETFs, REITs and debt/preferred instruments. Common warrant suffixes such as a numeric/Chinese-numeral expiry plus 购/購/沽/牛/熊 are recognized.

Codes 10000–89999 with no clearer name type are marked \`review_required\`, not silently discarded from historical ingestion. They are retained by the default backfill. The strict \`--exclude-unknown\` option and the equity scanner/event study only use \`ordinary\` and \`ordinary_candidate\`. Numeric code ranges are a review hint, not proof of instrument type.

## Core normalized tables

### security_master

One row per observed stock code: name, board, instrument-type hint, first/last observed date, source, update time.

### historical_security_listing

Webb-site stockListings archive, imported by the original listing row ID and stable issueID. The same stock code may appear on multiple issues or listing intervals; stock_code is a descriptive attribute, never a primary key. This table is presently an offline identity/history layer and is not yet connected to daily_bars, daily_features or forward_labels.

### universe_snapshot

One row per security and snapshot date/provider. Re-syncing the same provider/date replaces the snapshot idempotently.

### daily_bars

One row per stock/date/source/price basis: OHLC, volume, amount nullable, turnover rate nullable, source, pulled time, adjustment type. Upserts are transactional and replace only exact stock/date/source/adjustment keys returned by a provider response. They do not delete other dates inside a response min/max range.

### ingestion_state

One row per stock/source/adjustment type: success/no_data/failed status, row count, first/last date, error, update time. A failed incremental update preserves last successful coverage metadata. Existing v0.1 databases with the earlier stock/source primary key are migrated by assigning the old state to raw adjustment.

### daily_features

One row per stock/date with historical amount/volume baselines, 1/3/5/10/20 session return, abnormal amount/volume ratios, activity counts, range, close location, prior high distances, volatility, rolling amount medians.

### forward_labels

One row per stock/signal date/horizon: next-observed-session entry date/open, MFE, MAE, days to +20/+30/+50%, label status, price basis.

## Feature definitions

All data are computed after signal-day close. Historical baselines exclude the signal day:

- amount_ratio_1d = amount[t] / mean(amount[t-20:t-1])
- amount_ratio_3d = sum(amount[t-2:t]) / (3 * mean(amount[t-22:t-3]))
- volume ratios use the same formula on share volume
- amount/volume z-scores compare current amount/volume to prior 20-session mean/std
- active_days_20 counts sessions with positive volume in last 20 observed sessions
- zero_volume_ratio_20 is zero-volume sessions / observed sessions in the 20-session window
- returns use close[t] / close[t-n] - 1
- prior 20/60 session highs exclude signal day
- rolling medians exclude the signal day

Missing amount is NULL. Never synthesize amount from close × volume. Do not fill missing prices or volume with zero.

## Labels

Signal timestamp is after t close. Earliest modeled entry is the next observed session's open. Entry must have positive reported volume and positive open.

A gap greater than seven calendar days between the signal and entry observation is labeled \`suspended_or_gap_entry\`. A gap greater than seven calendar days inside the forward window is labeled \`suspended_or_gap_window\`. This is a conservative heuristic, not an official HKEX trading calendar. It prevents long suspensions/re-openings from being treated as adjacent trading sessions, but can still misclassify exceptional long market closures.

For horizon N, the forward window contains the next N observed security sessions, starting with entry session:

- MFE_N = max(high in window) / entry_open - 1
- MAE_N = min(low in window) / entry_open - 1
- record first session where high touches +20%, +30%, +50%.

If fewer than N future observations are available, label status is \`insufficient_future_window\`; leave numerical labels NULL. Missing/non-positive future prices are invalid. Daily bars cannot establish whether high or low was reached first on the same day. Current labels are tagged with the selected price basis; corporate-action reconciliation remains necessary before production research.

## Event study

The event study supports a requested label horizon and reports event-conditioned MFE hit rates against an unconditional baseline after a same-security session cooldown. Missing dates in the cooldown session index raise an error rather than silently assigning index -1.

This is descriptive in-sample analysis, not model validation and not a strategy backtest.

## Validation requirements before ML

1. Replace current listing universe with point-in-time historical securities including subsequent delistings.
2. Reconcile splits, consolidations, rights issues, distributions, and security-code changes.
3. Establish timestamped point-in-time fundamentals and announcements.
4. Split by calendar time, never by random stock-date rows.
5. For 30-session labels, purge/embargo at least 30 sessions at fold boundaries.
6. Prevent one event cluster from crossing train/test partitions.
7. Report Precision@K, Lift@K, MFE/MAE distributions, sample size and turnover/liquidity groups.
8. Model realistic transaction costs and order-size participation limits.

## Acceptance checklist

- [x] Bar upserts are transactional and exact-key scoped.
- [x] Universe snapshots are idempotent per date/source.
- [x] Source aliases resolve consistently across CLI commands.
- [x] Ingestion state is segmented by source and adjustment basis.
- [x] Name classifier covers simplified/traditional variants and ambiguous codes remain reviewable.
- [x] Label generation rejects long calendar gaps and invalid prices.
- [x] Candidate scan uses the latest global feature date and excludes non-equity/review types.
- [x] CI runs lint and tests.

Remaining work: obtain and import the full Webb-site dump, join historical issue IDs to quote series, build issueID-keyed/delist-inclusive OHLCV, and construct the point-in-time research panel; company actions; official trading calendar; historical financial/announcement data; realistic execution; walk-forward modeling.
