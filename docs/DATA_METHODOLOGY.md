# Data methodology and research caveats

## Providers

### Current securities master

The default universe bootstrap downloads the official HKEX List of Securities workbook. It captures current code/name and, when present in the workbook, Category, Board, Board Lot, ISIN and Currency. If the official workbook is unavailable, the collector can fall back to Sina's current list. This remains a current universe snapshot, not a point-in-time listing history.

### Daily bars: automatic route and recommended multi-source reconciliation

The legacy `hk_auto` fallback adapter (`AutoFallbackProvider`) tries providers in the order:

1. AKShare / Sina.
2. AKShare / Eastmoney.
3. TickFlow.free() historical daily service (optional SDK).
4. Tencent Finance raw daily HK K-line.

For research-grade ingestion (Phase 1+), prefer running providers independently into the immutable `provider_daily_bars` layer (`tencent`, `sina`, and `yahoo` where unthrottled) alongside `sync-hkex-quotations` and `sync-factors`, then running `reconcile-bars --build-canonical` to construct `canonical_daily_bars` under versioned policy `policy_v1` (which also populates `daily_bars` under `source='canonical'`).

If a provider returns HTTP 403/429 or a clear throttle message, the adapter is disabled for the current batch (`RateLimitError`) and the next independent source is tried in `auto` mode. Ordinary transient network failures get bounded retry with jitter. The actual provider name is stored in `daily_bars.provider_used` and `provider_daily_bars.provider_name`; raw JSON/Parquet/HTML responses are kept under provider-specific paths.

Tencent responses are paged backwards in blocks of 2,000 daily bars. Raw row index 8 is turnover amount in `HKD 10,000` (multiplied by `10,000` to HKD; rounded to `0.01 × 10,000 = 100 HKD`, so odd-lot trades below `~50 HKD` round to `0.00`). Tencent also retains zero-volume sessions and corporate-action metadata in row index 6, though it may clamp `close` into `[low, high]`.

AKShare / Sina provides exact `1 HKD` turnover and preserves genuine HKEX nominal closes that lie outside `[low, high]`, but omits zero-volume and odd-lot-only sessions.

Yahoo Finance v8 chart JSON (`yahoo_finance`) uses 4-digit zero-padded tickers for codes `< 10000` (e.g., `8218.HK`) and 5 digits for `>= 10000` (e.g., `80700.HK`). It leaves `amount` as `NULL`, extracts `events=div,splits`, and may return HTTP 429 on shared cloud IPs.

HKEX Public Daily Quotations (`hkex_daily_quotations`, Main Board `d{YYMMDD}e.htm` & GEM `GEM/e_G{YYMMDD}.htm`) provide rolling ~2-month official exchange truth: confirmed `TRADING SUSPENDED`/`TRADING HALTED` status, resting bid/ask, exact turnover, board-lot `open`, and `D`-prefixed `odd_lot_volume` from `SALES RECORDS FOR ALL STOCKS`. HTML files and SHA-256 `.meta.json` sidecars are archived for offline replay (`--from-dir`).

Sina factor endpoints (`hfq.js` / `qfq.js`) populate `corporate_action_events` alongside Tencent `row[6]` and Yahoo split/dividend events, ignoring trailing `/* ... */` comments and the synthetic `1900-01-01` anchor.

TickFlow's anonymous SDK service is optional and intended only as a fallback. To install it, use `pip install -e '.[tickflow]'`.

### Local bulk history

StooqArchiveProvider reads a user-downloaded HKEX daily archive from data/stooq_hk/raw or HKROCKET_STOOQ_DIR. It reads full OHLCV and makes no network calls. It is deliberately not filtered by the current HKEX list. Its real date coverage and delisted coverage must be audited from the files supplied by the user.

### Renavon / Webb-site historical registry candidate

The Renavon public website exposes separate listed and delisted share/unit pages with board filters. The stock-code links contain stable issue identifiers; this is essential because the same HKEX stock code can be recycled for another issuer. The open-source repository contains a pricesCSV.asp route backed by historical quotes and an adjustment function.

The complete database dump is not distributed in the public GitHub repository; the website FAQ says to contact the operators for dump files and states that there is no formal API. Automated website access must be respectful. The CSV export route's source code was reviewed, but a real download response has not yet been validated locally. Its exported daily fields do not include an open price, so it cannot by itself support next-session-open executable MFE/MAE labels.

Until the stable issue registry and CSV export have passed a local smoke test, this is documented as a candidate historical base, not as an ingested production data source.

### Offline registry CSV import

A safe offline import path is now available for a user-supplied Webb-site dump/export. Export the source `enigma.stocklistings` table, preferably joined to `enigma.issue`, `enigma.organisations` and `enigma.sectypes`, with at least these columns: `id`, `issueID`, `stockExID`. Optional fields include `stockCode`, `firstTradeDate`, `finalTradeDate`, `delistDate`, `reasonID`, `2ndCtr`, `SEDOL`, `ISIN`, `stockID`, `issuer`, issuer name, `typeID` and security type.

Run `hkrocket import-webbsite-registry --file /path/to/stocklistings.csv --dry-run` first, then omit `--dry-run` to write the data. The importer stores each row in `historical_security_listing`, keyed by source and original stockListings.id, while preserving issueID and the original stock code. It intentionally permits the same stock code to appear on multiple issues. Re-importing a partial CSV replaces only the listing IDs present in that file.

This table is an identity/history layer. It is not yet joined into `daily_bars`, feature generation or labels, which remain keyed on the current normalized HKEX stock code. A full point-in-time historical research panel therefore remains unfinished.

### Webb-site daily quote CSV import

For one known issue ID, a downloaded daily `pricesCSV.asp` export can be imported with:

`hkrocket import-webbsite-quotes --file pricesd3601.csv --issue-id 3601 --dry-run`

Remove `--dry-run` to persist rows to `historical_security_quote`. The importer stores raw and adjusted close/bid/ask/low/high, volume, turnover value, VWAP, suspension marker, settlement date and the source's `totalRet` field. It deliberately has no open-price column because the source export does not provide one. It also computes `adj_close_return_1d` from adjusted close in ascending chronological order. The source's own `totalRet` is retained separately as `source_total_return`; the reviewed route code iterates rows returned in descending date order while calculating this field, so it should not be trusted as a chronological daily return without independent validation.

These issueID-keyed quotes are a separate historical layer, not part of current code-keyed `daily_bars`. They can support close/high/low/turnover research, but must not be fed to next-session-open MFE/MAE labels.

### Optional 369 API

Provider369 reads HK369_API_KEY from the environment. Response parsing is defensive. Provider errors log only a bounded message rather than the complete response payload. The HTTP session is reused for batch downloads and closed after each batch. The adapter rejects a stock list when the API advertises a total larger than the returned list count. Missing amount stays NULL.
## Universe modes

- \`current_survivors_backfill\`: current listing snapshot and its available historical bars. Survivor-biased.
- \`point_in_time_universe\`: historical universe as it existed on each past date, including subsequently delisted securities. Not implemented in v0.1.

Do not describe results from the first mode as survivorship-bias-free.

Instrument type classification recognizes common simplified and traditional Chinese names for warrants/CBBCs, ETFs, REITs and debt/preferred securities. Numeric code ranges are not used as an exclusion rule because HKEX code ranges overlap regular equity listings.

## Raw, normalized, and canonical prices

Raw provider frames are archived as timestamped Parquet files (with large/non-JSON `raw_payload`, `raw_payloads`, and `corporate_actions` attrs stripped from Parquet metadata because they are persisted separately in JSON and `corporate_action_events`). HKEX Daily Quotations are archived as raw HTTP response bytes (`write_bytes`) so disk SHA-256 strictly matches `.meta.json` sidecars; revised `--force` responses are saved as UTC-timestamped `<stem>__<YYYYMMDDTHHMMSSffffffZ>__<sha12>.htm` siblings recording `supersedes`, `force=False` reads the latest archived revision, and `--from-dir` replays revisions in chronological `retrieved_at` order.

Normalized observations are appended to the **append-only versioned** `provider_daily_bars` ledger (`observation_id`, `version_num`, `content_hash`, `raw_file_sha256`, `pulled_at`). Identical re-fetches are no-ops only when **both** `content_hash` and `raw_file_sha256` match the latest version; any change to normalized values or underlying raw-file bytes (including reverts) appends a new version. Currency is fail-closed (no implicit `DEFAULT 'HKD'`). Reconciliation reads from the `provider_daily_bars_latest` view and writes `cross_source_audit` keyed by **`(stock_code, trade_date, adjustment_type)`** (classifying `>= 100 HKD` zero-vs-positive turnover mismatches with `volume > 0` as `amount_conflict_zero_vs_positive` and non-XHKG dates as `non_session_date`) and `canonical_daily_bars` keyed by **`(stock_code, trade_date, adjustment_type, policy_version)`** with `primary_observation_id`, `primary_version_num`, `amount_observation_id`, and `amount_version_num`. Unknown (`NULL`/empty/`UNKNOWN`), non-HKD, mixed-currency, and **non-XHKG-session** rows are excluded from `canonical_daily_bars` and `daily_bars (source='canonical')`, while `currency` and `policy_version` are propagated into `daily_bars` (non-canonical sources store `policy_version=''`). When `volume > 0` and the selected primary provider reports `amount == 0` (or `NULL`), reconciliation searches secondary providers with matching volume for a positive turnover before retaining the original value — never synthesizing `close × volume`. Rebuilding canonical bars atomically purges stale rows inside the reconciled `(stock_code, date, adjustment_type, policy_version)` scope (including empty/missing explicit `stock_codes` and keys transitioned to suspended, incomplete, non-session, or non-HKD/unknown currency).

The `audit-bars` report syncs the `exchange_calendars` `XHKG` calendar into `trading_calendar` (authoritative horizon in the installed package: `2006-12-22` to `2027-12-22`; dates outside are flagged `calendar_source='approx_mon_fri'`, `is_approximate=True`) with a **global stable `session_index`** and true boundary `prev_trade_date`/`next_trade_date` so overlapping sub-range writes never corrupt neighbors or reset indices. It reports `calendar_is_approximate`, `missing_exchange_sessions`, `non_session_rows`, `calendar_stale_close_rows`, `nominal_close_outside_hl_rows`, `zero_vol_pos_amount_rows`, `pos_vol_null_amount_rows`, and unbroken `max_possible_fill_run_len` computed over **all** rows prior to any flag filtering. HKEX nominal closes outside `[low, high]` are valid exchange microstructure observations (verified empirically on `08419` `2026-12-16`).

`daily_features` and `forward_labels` are scoped by **`(source, adjustment_type, policy_version)`** (default `policy_v1` for `canonical`, `''` for direct provider sources). Corporate-action events are stored in `corporate_action_events`, while full total-return/adjusted label series remain a Phase 2 deliverable.

Bar upserts into `daily_bars` are transactional and replace only exact stock/date/source/adjustment/policy keys returned by the provider. Repeated same-day/same-source universe snapshots are idempotently replaced.

## No-lookahead and session-gap rules

- Signals are calculated after signal-day close.
- Rolling amount/volume baselines exclude the current signal day.
- Three-session turnover/volume ratios compare the current three-session block with the 20 sessions immediately preceding that block; numerator and baseline do not overlap.
- Entry uses next observed session open and requires positive volume and positive open.
- `hkrocket build-labels` passes `HKEXCalendar()`, `max_entry_session_gap` (`features.max_entry_session_gap`, default `5`), and `min_window_coverage` (`features.min_window_coverage`, default `1.0`) into `build_labels()`, slicing forward windows strictly over fixed XHKG session indices `[entry_session, entry_session + horizon - 1]` (`window_mode='xhkg_sessions'`). Duplicate or non-XHKG-session dates raise `ValueError` instead of folding onto an earlier session. Window elapsedness (`insufficient_future_window`) is separated from observation coverage (`window_coverage_ratio`, `window_coverage_status`: `full` / `partial` / `sparse` / `empty` / `not_evaluated` / `not_elapsed`); windows below `min_window_coverage` are labeled `incomplete_window_coverage` with `mfe`/`mae` left `NULL`. When calling `compute_labels_for_security()` directly without a calendar, next-observation slicing is used and labeled `window_mode='observations'` alongside a 7-calendar-day heuristic.
- Official suspension status is read from `hkex_official_quotes.suspended`; zero-volume vendor rows alone are never promoted to confirmed suspensions.
- Forward windows that have not fully elapsed are labeled `insufficient_future_window`.
- Announcement and financial data are not part of v0.1/Phase 1. When added, join by actual publication/availability timestamp, not fiscal period end.

## Event study

The event study supports the selected `(source, adjustment_type, policy_version)` slice and label horizon, enforces `min_window_coverage` (default `1.0`) on both baseline and candidate labels, and computes same-security cooldown directly from the `exchange_calendars:XHKG` session sequence (never derived solely from feature-covered dates). Missing dates in the session index raise an error rather than silently changing the cooldown.

This is descriptive in-sample analysis. It is not walk-forward model evaluation and excludes execution costs. ML development should follow only after point-in-time universe, corporate actions, and purged time-series validation are implemented.
