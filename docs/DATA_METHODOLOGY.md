# Data methodology and research caveats

## Providers

### Current securities master

The default universe bootstrap downloads the official HKEX List of Securities workbook. It captures current code/name and, when present in the workbook, Category, Board, Board Lot, ISIN and Currency. If the official workbook is unavailable, the collector can fall back to Sina's current list. This remains a current universe snapshot, not a point-in-time listing history.

### Daily bars: automatic route

The default logical source is hk_auto. Provider priority is:

1. Tencent Finance raw daily HK K-line.
2. AKShare / Sina.
3. AKShare / Eastmoney.
4. TickFlow.free() historical daily service (optional SDK).

If a provider returns HTTP 403/429 or a clear throttle message, the adapter is disabled for the current batch and the next independent source is tried. It is not repeatedly called during its cooldown. Ordinary transient network failures get bounded retry with jitter. The actual provider name is stored in daily_bars.provider_used; raw responses are kept under provider-specific paths.

Tencent responses are paged backwards because one request returns at most 2,000 daily bars. Tencent's OHLCV adapter does not synthesize amount. If a provider does not provide a verified turnover amount field, amount remains NULL.

TickFlow's anonymous SDK service is optional and intended only as a last fallback. It is distinct from the separately registered Free plan. To install it, use pip install -e '.[tickflow]'.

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

## Raw and normalized prices

Raw provider frames are archived as timestamped Parquet files. Normalized rows keep adjustment type, logical source, actual provider and pull timestamp. Missing amount remains NULL. Turnover-rate units are retained as supplied but are not used in v0.1 core features until verified. The bar audit emits diagnostic flags for zero-volume/zero-amount rows, unchanged closes versus the previous observed row, their intersection (possible price-fill candidates), and positive-volume/zero-amount rows. These flags do not alter or delete raw observations; previous observed row is not guaranteed to be the prior exchange session.

Corporate actions are not fully modeled in v0.1. MFE/MAE labels use the selected provider adjustment type and are provisional until corporate actions are resolved and a consistent total-return/executable price convention is chosen.

Bar upserts are transactional and replace only exact stock/date keys returned by the provider. A partial historical response cannot delete later rows or other missing dates. Repeated same-day/same-source universe snapshots are idempotently replaced.

## No-lookahead and session-gap rules

- Signals are calculated after signal-day close.
- Rolling amount/volume baselines exclude the current signal day.
- Three-session turnover/volume ratios compare the current three-session block with the 20 sessions immediately preceding that block; numerator and baseline do not overlap.
- Entry uses next observed session open and requires positive volume and positive open.
- An entry gap greater than seven calendar days after the signal row is marked \`suspended_or_gap_entry\`.
- A gap greater than seven calendar days inside the forward window is marked \`suspended_or_gap_window\`.
- This seven-day rule is a conservative heuristic, not a substitute for the HKEX trading calendar.
- Forward windows that have not fully elapsed are labeled \`insufficient_future_window\`.
- Announcement and financial data are not part of v0.1. When added, join by actual publication/availability timestamp, not fiscal period end.

## Event study

The event study supports the selected label horizon and reports event-conditioned MFE hit rates against an unconditional baseline, after a same-security exchange-session cooldown. Missing dates in the session index raise an error rather than silently changing the cooldown.

This is descriptive in-sample analysis. It is not walk-forward model evaluation and excludes execution costs. ML development should follow only after point-in-time universe, corporate actions, and purged time-series validation are implemented.
