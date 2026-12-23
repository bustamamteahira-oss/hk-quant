# HK Market Data Product Specification (`v1.0.0`)

This document defines the standalone, read-only Hong Kong daily equity data product exported by `hkrocket export-data-product`. Any downstream research, backtesting, visualization, or ML project can consume this bundle directly without importing `hkrocket` internals or acquiring a DuckDB write lock.

## Bundle Layout

Default export root (git-ignored via `dist/`):

```text
dist/hk_market_data/<dataset_version>/
├── manifest.json                   # schema version, row counts, date spans, SHA-256 checksums, boundaries
├── README.md                       # consumer quickstart snippets
├── securities.parquet              # HKEX security master (ordinary_candidate scope by default)
├── trading_calendar.parquet        # XHKG trading calendar with stable global session_index
├── daily_bars_raw.parquet          # canonical/raw HKD OHLCV + exact HKD amount
├── daily_bars_tr_verified.parquet  # pure-multiplicative Sina qfq OHLC + raw volume/amount
├── corporate_actions.parquet       # Tencent + Sina corporate actions (including qfq_anchor/buyback)
└── tr_verified_coverage.parquet    # optional per-security tr_verified audit status table
```

All Parquet tables use `ZSTD` compression and are staged into a sibling temporary directory (`.staging.<pid>`) before swapping into place via sibling renames (with rollback from `.backup.<pid>` if swapping fails). `dataset_version` sanitizes characters outside `[A-Za-z0-9._-]` (such as path separators) to `_`, rejects empty/whitespace, `.`, `..`, and dot/underscore/hyphen-only tags, and enforces that the resolved bundle directory stays a direct child of `output_dir`. Existing version directories are protected against accidental overwrite unless `--overwrite` is explicitly passed; when overwriting, stale optional files not produced by the new export are not left behind. `README.md` is generated dynamically to match the exported files (omitting `daily_bars_tr_verified.parquet` join snippets when `--allow-missing-tr` exports a raw-only bundle).

## Table Contracts

| File | Primary Key | Key Columns & Semantics |
|---|---|---|
| `securities.parquet` | `(stock_code)` | `name`, `board`, `instrument_type`, `security_category`, `board_lot`, `isin`, `currency` (no delisting date or status columns; see `delisting_status_available: false` in `manifest.json`) |
| `trading_calendar.parquet` | `(exchange, trade_date)` | `session_index` (stable integer index), `prev_trade_date`, `next_trade_date`, `calendar_source`, `is_approximate` |
| `daily_bars_raw.parquet` | `(stock_code, trade_date)` | Unadjusted HKD `open`/`high`/`low`/`close`, `volume`, exact HKD `amount`, `turnover_rate`, `currency='HKD'`, `provider_used`, `policy_version` |
| `daily_bars_tr_verified.parquet` | `(stock_code, trade_date)` | Pure-multiplicative Sina `qfq` `open`/`high`/`low`/`close` (`P_adj = P_raw * f`); **`volume` and `amount` remain unadjusted `raw`** |
| `corporate_actions.parquet` | `(provider_name, stock_code, ex_date, action_type)` | `split_ratio`, `cash_dividend`, `raw_factor`, `description` (Tencent buybacks separated as `buyback`; Sina 1900-01-01 base anchors preserved as `qfq_anchor`/`hfq_anchor`) |
| `tr_verified_coverage.parquet` | `(stock_code)` | Per-security `tr_status` (`adjusted_qfq`, `no_recorded_events_raw_passthrough`, `missing_sina_factor_for_event`, `stale_raw_on_ex_date`, `missing_pre_event_anchor`, `factor_invalid`), event match counts, and `raw` vs `tr_verified` jump diagnostics |

## Data Guarantees & Usage Rules

1. **HKD & XHKG only:** Export fails closed if any canonical row has non-HKD/unknown currency; non-session dates are barred upstream by `reconcile_bars`.
2. **Pure-multiplicative adjustment only:** `daily_bars_tr_verified.parquet` never uses Sina additive `hfq.js`.
3. **Never mix price bases for absolute thresholds:**
   - Use `daily_bars_tr_verified.parquet` for returns, momentum, MFE/MAE, Triple-Barrier, and surge detection.
   - Use `daily_bars_raw.parquet` for nominal prices, board-lot notional cost, and liquidity filters (`amount`, `volume`). Do **not** apply absolute price cutoffs (e.g., `close < 0.05` or tick-size filters) to `qfq` prices.
4. **No baked-in trading costs:** All tables represent gross market observations without stamp duty, levies, commissions, or slippage.
5. **No synthetic values:** Missing `amount` is never filled from `close * volume`; confirmed suspended days are excluded from canonical research bars.

## Known Evidence Boundaries

- **Survivorship bias & missing delisting status:** Default universe mode is `current_survivors_backfill` (`manifest.json` records `delisting_status_available: false`; `securities.parquet` does not carry delisting dates or status, and delisted securities are not yet ingested — Webb-site importer exists in `src/hkrocket/ingestion/registry.py` for future Phase 2B backfill).
- **HKEX archive span:** Official Daily Quotations HTML reports cover only the locally archived rolling window.
- **Deep-discount rights issues:** Total-return `qfq` factors (e.g. `01536` 1-for-3 rights issue) assume participation in the rights issue; secondary-market-only buyers should inspect `corporate_actions.parquet` when evaluating extreme jumps around rights ex-dates.
- **Provider limits:** Yahoo Finance was HTTP 429 rate-limited in cloud environments; `policy_v2` prefers `tencent_finance` OHLC over `akshare_sina` on `price_mismatch` when complete HKEX official quotes are absent.

## Consumer Examples

```python
import duckdb

con = duckdb.connect()
df = con.execute("""
    SELECT a.stock_code, a.trade_date, a.close AS tr_close, r.close AS raw_close, r.amount
    FROM 'dist/hk_market_data/v20261223/daily_bars_tr_verified.parquet' a
    JOIN 'dist/hk_market_data/v20261223/daily_bars_raw.parquet' r
      USING (stock_code, trade_date)
    WHERE a.stock_code = '00005'
    ORDER BY a.trade_date DESC
    LIMIT 10
""").df()
```

```python
import json, pathlib, pandas as pd

root = pathlib.Path("dist/hk_market_data/v20261223")
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
bars = pd.read_parquet(root / "daily_bars_tr_verified.parquet")
```

## Path to a Standalone Repository (`hk-market-data`)

When this v1.0.0 Parquet contract proves stable across downstream projects, the clean extraction boundary is:
1. Keep ingestion, reconciliation, adjustment, and `export-data-product` in a dedicated `hk-market-data` package publishing versioned Parquet bundles (e.g., local object store / private GitHub Releases / S3-compatible bucket, mindful of upstream redistribution terms).
2. Keep strategy research (`daily_features`, `forward_labels`, `triple_barrier_labels`, `event_study`, `validation`, `scan`) in `hk-quant`, consuming `hk_market_data/<version>/` strictly read-only.
