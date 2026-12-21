# Development specification v0.1

## Objective

Build a reproducible daily research pipeline for Hong Kong listed shares to investigate whether low-attention securities with unusual turnover and price activity have elevated odds of large favorable excursions over the next 10/20/30 sessions.

This is not an order execution system. Human review remains responsible for entry/exit decisions.

## Scope

- Current universe snapshot and historical daily bars from the free AKShare/Eastmoney wrapper.
- Raw Parquet archive and DuckDB normalized store.
- Data-quality reporting and resumable backfill.
- Price/volume/liquidity feature generation.
- Forward MFE/MAE labels using next-session open.
- Simple volume/price event study and latest candidate export.
- Optional 369 provider adapter, explicitly requiring a user-supplied API key.

Out of scope: automated trading, intraday order-book impact model, complete delisted security history, complete corporate actions, announcement NLP, full PIT fundamentals, and neural networks.

## Free data source constraints

### AKShare / Eastmoney (default)

Use `stock_hk_spot_em()` to capture today's securities and `stock_hk_hist(symbol, period="daily", start_date, end_date, adjust="")` for a security's unadjusted daily bars. Store the provider-native response before transforming it.

Do not assume that today's listing list describes the point-in-time universe for any past date. The initial universe mode must be `current_survivors_backfill`.

### Optional 369

Use only when the user supplies `HK369_API_KEY`. The adapter must inspect response keys and leave missing amount values NULL. If the API advertises a total security count larger than the returned list count, stop and mark the returned universe incomplete.

## Repository design

- `providers/`: replaceable market-data source adapters.
- `normalization.py`: five-digit security code, field mapping, conservative instrument-type hints.
- `storage/`: DuckDB tables and raw Parquet archive.
- `ingestion/`: universe sync, rate-limited backfill, incremental update, audit.
- `features/`: point-in-time price/volume features.
- `labels/`: forward MFE/MAE and target time.
- `research/`: event aggregation and output reports.
- `cli.py`: deterministic command interface.

## Core normalized tables

### security_master

One row per current stock code in v0.1: `stock_code`, name, board, instrument type hint, first/last observed date, source, update time.

### universe_snapshot

One row per security and snapshot date, retaining name, instrument-type hint, provider, and universe mode.

### daily_bars

One row per stock/date/source/price basis: OHLC, volume, amount nullable, turnover rate nullable, source, pulled time, adjustment type.

### ingestion_state

Per code/provider: success/no_data/failed status, row count, first/last date, error, update time. Used to resume.

### daily_features

One row per stock/date with historical amount/volume baselines, 1/3/5/10/20 session return, abnormal amount/volume ratios, activity counts, range, close location, prior high distances, volatility, and rolling amount medians.

### forward_labels

One row per stock/signal date/horizon: next-session entry date/open, MFE, MAE, days to +20/+30/+50%, label status, price basis.

## Feature definitions

All data are computed after signal-day close. For historical baselines use prior sessions only (shift by one):

- amount_ratio_1d = amount[t] / mean(amount[t-20:t-1])
- amount_ratio_3d = sum(amount[t-2:t]) / (3 * mean(amount[t-20:t-1]))
- volume ratios use the same formula on share volume
- amount/volume z-scores compare current amount/volume to prior 20-session mean/std
- active_days_20 counts sessions with positive volume in last 20 observed sessions
- zero_volume_ratio_20 is zero-volume sessions / observed sessions in the 20-session window
- returns use close[t] / close[t-n] - 1
- prior 20/60 session highs exclude signal day

Missing amount is NULL. Never synthesize amount from close × volume. Do not fill missing prices or volume with zero.

## Labels

Signal timestamp is after t close. Earliest modeled entry is t+1 open. Entry must have positive reported volume and positive open.

For horizon N, the forward window contains the next N observed security sessions, starting with entry session:

- MFE_N = max(high in window) / entry_open - 1
- MAE_N = min(low in window) / entry_open - 1
- record first session where high touches +20%, +30%, +50%.

If fewer than N future observations are available, label status is `insufficient_future_window`; leave the numerical labels NULL. Daily bars cannot establish whether high or low was reached first on the same day. Current labels use raw unadjusted OHLC and must be tagged as provisional until corporate actions are resolved.

## Event study

Evaluate the grid amount ratio >= 2/3/5 and one-day return >= 3/5/10%. Report row count, event count after a 10-session same-security cooldown, MFE hit rates +20/+30/+50%, baseline hit rates, lift, MFE/MAE medians and percentiles.

This is descriptive in-sample analysis, not a strategy backtest. It does not establish causality or tradability.

## Validation requirements before ML

1. Replace current listing universe with point-in-time historical securities including subsequent delistings.
2. Reconcile split, consolidation, rights issue, distribution, and security-code changes.
3. Establish timestamped, point-in-time fundamentals and announcements.
4. Split by calendar time, never by random stock-date rows.
5. For 30-session labels, purge/embargo at least 30 sessions at fold boundaries.
6. Prevent one event cluster from crossing train/test partitions.
7. Report Precision@K, Lift@K, MFE/MAE distributions, sample size and turnover/liquidity groups.
8. Model realistic transaction costs and order-size participation limits.

## Acceptance checklist

- [ ] Current universe can be fetched and archived.
- [ ] Five sample securities can be backfilled.
- [ ] Full backfill can resume after interruption.
- [ ] OHLCV and amount null semantics are preserved.
- [ ] Quality report includes date coverage, duplicates, invalid OHLC and amount coverage.
- [ ] Features exclude signal day from historical baselines.
- [ ] Entry uses next-session open.
- [ ] Incomplete right-edge labels remain NULL.
- [ ] Event study reports baseline and event-conditioned outcomes.
- [ ] README clearly discloses current-survivor and raw-price limitations.

## Implementation sequence

A. Validate provider responses with five representative equities.  
B. Implement raw archive, normalization, DuckDB and quality audit.  
C. Run backfill with one request per second, finite retries, checkpoint status, and per-batch progress.  
D. Add optional provider cross-check after response schema has been verified.  
E. Generate features and labels with explicit no-lookahead tests.  
F. Run descriptive event study; only then start supervised ML work.
