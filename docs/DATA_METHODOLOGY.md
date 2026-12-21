# Data methodology and research caveats

## Providers

### AKShare / Eastmoney

`AkShareEastmoneyProvider` wraps `stock_hk_spot_em()` and `stock_hk_hist()`. Native responses are saved under `data/raw/` before normalization. Daily history is requested as raw/unadjusted quotes by default.

This is a community-maintained wrapper around public market-data pages, not a guaranteed exchange feed. It has no SLA and may be rate-limited or change schema. The pipeline uses a conservative request interval and finite retries.

### Optional 369 adapter

`Provider369` reads `HK369_API_KEY` from the environment. Response parsing is defensive because API response envelopes can vary. The adapter rejects a stock list when the API advertises a total larger than the returned row count. The normalizer leaves amount NULL if the provider does not return a recognized amount field; it never manufactures amount as close × volume.

## Universe modes

- `current_survivors_backfill`: current listing snapshot and its available historical bars. Survivor-biased.
- `point_in_time_universe`: historical universe as it existed on each past date, including subsequently delisted securities. Not implemented in v0.1.

Do not describe results from the first mode as survivorship-bias-free.

## Raw and normalized prices

Raw provider frames are archived as timestamped Parquet files. Normalized rows keep adjustment type, source and pull timestamp. Missing amount remains NULL. Turnover-rate units are retained as supplied but are not used in v0.1 core features until verified.

Corporate actions are not fully modeled in v0.1. MFE/MAE labels use raw unadjusted OHLC and are provisional. Splits, consolidations, rights issues, special distributions, code reuse, and other actions can materially distort labels. Resolve these before any production research.

## No-lookahead rules

- Signals are calculated after the signal day's close.
- Rolling amount/volume baselines exclude the current signal day.
- Entry is the next session's open, provided that session has positive volume.
- Forward windows that have not fully elapsed are labeled `insufficient_future_window`.
- Announcement and financial data are not part of v0.1. When added, join by actual publication/availability timestamp, not fiscal period end.

## Event study

The included event study is a descriptive in-sample diagnostic. It compares event-conditioned MFE hit rates with an unconditional baseline and deduplicates repeated same-security triggers by an exchange-session cooldown. It is not walk-forward model evaluation and excludes execution costs. ML development should follow only after point-in-time universe, corporate actions, and purged time-series validation are implemented.
