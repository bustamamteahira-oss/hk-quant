# HK market-data source decision

Updated: 2026-12-22

## Executive decision

Use a layered design, not one provider:

1. Current securities and classification: HKEX official List of Securities workbook.
2. Default daily-bar route: Tencent raw HK K-line, then Sina, Eastmoney and TickFlow's no-key historical service. The route records the actual provider used and opens a circuit on throttling.
3. Local bulk option: a manually downloaded Stooq HKEX archive.
4. Historical issue registry and corporate-action research: Renavon / Webb-site is the preferred candidate, but its full database dump is not publicly downloadable from the GitHub repository. Its website exposes listed/delisted tables and a source-code CSV route; the route still needs an end-to-end local download validation before it can be promoted to a production history provider.

This is not yet a complete point-in-time all-HKEX database. Daily bars and the historical issue registry are separate collection workstreams.

## Source roles and findings

| Source | Selected role | Confirmed capability | Important boundary |
|---|---|---|---|
| HKEX List of Securities XLSX | Current security-master bootstrap | Official current securities workbook; parser accepts code/name and optional Category, Board, Board Lot, ISIN and Currency columns | Current list only. It does not reconstruct past listings or delisted securities. Optional workbook columns are retained only when present. |
| Tencent Finance | First daily-bar provider | Tencent HK daily K-line endpoint; raw daily OHLCV; end-anchored responses are paged in blocks of up to 2,000 bars | Unofficial endpoint, no documented SLA or verified long-term rate limit. Amount is left NULL unless the source provides a verified amount field. |
| AKShare / Sina | First fallback | Independent Sina upstream; daily historical OHLCV and adjustment-factor variants | Unofficial endpoint; response is fetched per symbol and date-filtered locally. History depth and delisted coverage are not guaranteed. |
| AKShare / Eastmoney | Second fallback | Existing daily HK provider, current AKShare name is stock_hk_hist_em | Eastmoney can block/throttle; a rate-limit response disables this provider for the current batch. No immediate retry storm. |
| TickFlow.free() | Last no-key fallback | SDK docs state no registration/API key, daily historical bars, instrument metadata and 60 requests/minute IP-based limit | The registered Free plan is different: 10 requests/minute and up to five symbols/request. The anonymous historical service is not a guarantee of delisted coverage or a data SLA. Install the optional SDK extra to enable this fallback. |
| Stooq HKEX archive | Optional local bulk input | Local *.hk.txt files can be imported without per-symbol network requests; importer retains OHLCV | Requires a manual archive download. Coverage of delisted stocks, date depth and adjustments must be measured from the files actually obtained. Do not filter archive files against today's security list. |
| Renavon / Webb-site | Historical security master and corporate-action candidate | Live listed and delisted pages expose historical code, type, first/last trading dates, delisting date/reason and issue links. The linked issue ID is stable across recycled stock codes. The repository contains a daily CSV export route using quotes and an adjustment function. | FAQ says there is no formal API and a full DB dump must be requested from the operators. The GitHub repository does not contain the complete dump. The CSV export route was confirmed in source code but a full downloaded response has not yet been validated. Its exported fields do not include open, so it cannot alone provide next-session-open executable labels. |
| Yahoo Finance | Not selected for core | Useful external spot-check for selected active symbols | Public technical reports note delisted securities may lose their historical charts after delisting. Not a survivorship-free source. |
| HKEX Data Marketplace / Renavon HKEX Daily Quotes Archive | Potential licensed supplement | Daily quotes data and official listings/price information exist as products | Not part of the zero-cost path. Renavon's HKEX Daily Quotes archive is advertised as a paid one-time product, not a free GitHub dataset. |

## Webb-site / Renavon: what is actually available

The public website is live at https://webbsite.renavon.com. Its listed and delisted tables can be filtered by Main Board, GEM and other boards. The stock-code link carries an issue identifier in the URL (str.asp?i=...), which is more reliable than using a recyclable four/five-digit code as a permanent database key.

The public GitHub source contains a pricesCSV.asp route. Its daily query uses ccass.quotes and enigma.getadjust() and exports date, suspension flag, close, bid, ask, low, high, volume, turnover, VWAP and adjusted close/high/low/volume/VWAP fields. It does not export an open price. Therefore:
- issueID should become the stable historical instrument identifier;
- code/board/listing dates should be versioned attributes of that issue;
- Webb-site price rows can support close/high/low/liquidity and corporate-action-adjusted analysis;
- Webb-site price rows alone must not be used to invent an open or to calculate executable next-open MFE/MAE.

The Renavon FAQ says it has no formal API, asks automated users to be respectful, and says full database dump files are available by contacting the operators. The data compilation is released under CC-BY 4.0 with Webb-site.com attribution. This repository does not contain the complete database dump, and the dump should not be treated as a freely downloadable GitHub artifact.

Relevant public pages and source:
- https://webbsite.renavon.com/dbpub/listed.asp
- https://webbsite.renavon.com/dbpub/delisted.asp
- https://webbsite.renavon.com/pages/FAQWWW.asp
- https://github.com/renavondata/webbsite/blob/master/webbsite/routes/dbpub/statistics.py

## Live price-page smoke check

A current spot check used the Tencent issue linked from its issuer page (issueID 3601). The main daily-price page `/dbpub/prices.asp?i=3601` returned the page error “Data item not found” in the browser check, while the parallel-trading page `/dbpub/hpu.asp?i=3601` returned a small historical parallel-counter table. This shows that the public daily-price page is not currently a dependable ingestion path for this sample. It does not prove that the underlying `ccass.quotes` table is absent, nor does it validate the separate `pricesCSV.asp` route.

The GitHub source route defines the daily CSV header and SQL fields, but a direct CSV response could not be retrieved from this environment. The new importer therefore accepts an already downloaded per-issue CSV; it does not scrape the site. Treat the import path as ready for user-supplied files, not as proof of a live unattended endpoint.

## Data-model rules

- Preserve both logical source and actual source. Auto mode writes logical source hk_auto and records the actual provider in provider_used.
- Keep each provider's raw response under data/raw/<provider>/ before normalization.
- Never synthesize turnover amount from close times volume.
- Keep raw and adjusted price bases in separate partitions.
- Treat rate limiting as a circuit-breaker event, not a normal transient error. A provider returning 403/429 or a clear throttle message receives no more requests during that batch.
- Preserve empty, failed, rate_limited and no_data as different outcomes.
- Do not deduplicate historical rows on stock_code alone. The historical model must use Webb-site issueID (or another stable listing/security identifier) because HKEX codes are recycled.
- Do not use the current HKEX list as a filter on historical/delisted archives.

## Offline historical registry import

The repository now accepts a user-supplied stockListings CSV without scraping the live site. At minimum, include the original listing row `id`, `issueID` and `stockExID`; including code, trading dates, delisting date/reason, ISIN/SEDOL, issuer and security type makes the registry more useful.

`hkrocket import-webbsite-registry --file stocklistings.csv --dry-run` validates the file and reports listing rows, unique issue IDs and recycled stock codes. Running without `--dry-run` writes rows into `historical_security_listing`, keyed by `(source, listing_id)`. It does not overwrite other listing IDs absent from a partial import. A code repeated for two different issue IDs is intentionally stored twice.

This is a separate historical identity table; current daily bars, features and labels remain code-keyed. Full point-in-time research requires the quote panel to be joined by issueID and interval, not merely importing the listing registry.

## Validation before large-scale backfill

First run small, same-symbol comparisons across Tencent, Sina, Eastmoney and TickFlow:
- long-listed blue chip;
- low-priced/illiquid Main Board names;
- GEM names;
- renamed/reorganized securities;
- securities with suspensions and resumptions;
- known delisted securities;
- symbols that demonstrate code reuse.

For every result record actual provider, first/last date, row count, duplicate dates, missing OHLCV ratio, zero-volume rows, amount availability, adjustment type and overlapping-price differences. A returned DataFrame is not proof of full history.

The Webb-site CSV route additionally needs a real local download smoke test with a known issueID (for example, use the issue link from a listed/delisted row), followed by a check of HTTP status, content type, header names, earliest/latest dates and adjustment fields. Do not promote it to unattended bulk ingestion until that test passes.

## GitHub Actions and distribution

The repository does not currently publish market data to GitHub Releases or run an automatic daily data job. Do not upload a market-data archive to Releases until the source's data redistribution terms, provenance/attribution and update integrity are clear. Once the local providers and historical listing map are validated, a scheduled workflow can run a small incremental update and publish a manifest/checksum; raw full-market files should not be committed to the source repository.

## Current implementation status (Phase 0 & Phase 1 + audit remediation on `feature/phase0-phase1-data-engine`)

Implemented and verified:
- HKEX current-list reader with structured metadata capture (`Category`, `Board`, `Board Lot`, `ISIN`, `Currency`); **17,101** live securities synced (`2,815` `ordinary_candidate`).
- `exchange_calendars` (`XHKG`) backed `trading_calendar` table with **global stable `session_index`**, true boundary `prev_trade_date` / `next_trade_date`, `calendar_source` / `is_approximate` horizon provenance (`2006-12-22` to `2027-12-22`, strict `allow_approx=False`), unbroken `max_possible_fill_run_len`, `build-labels` CLI wiring for **strict fixed XHKG session windows** (`window_mode='xhkg_sessions'`, non-session/duplicate rejection, `--min-window-coverage` default `1.0`, `incomplete_window_coverage` gating), and `event-study` cooldown using the full `XHKG` calendar.
- Official HKEX Public Daily Quotations raw-byte HTML archiver (`d{YYMMDD}e.htm` Main Board & `GEM/e_G{YYMMDD}.htm` GEM) with disk-matching SHA-256 `.meta.json` sidecars, UTC-timestamped immutable `--force` revisions, latest-revision cache lookup, and chronological `--from-dir` replay (sorted by `retrieved_at`, ISO-8859-1 raw bytes); **102,274** live rows archived across `2026-12-14`..`2026-12-21` (`2,380` suspended, 6 sessions only — not full history).
- Tencent Finance daily K-line (`row[8]` in `HKD 10,000` with `±50 HKD` rounding empirically verified, `row[6]` corporate-action parsing, fixed 2,000-bar paging).
- AKShare / Sina daily K-line (exact `1 HKD` turnover and genuine HKEX nominal closes verified bit-for-bit against HKEX official quotations on `08419` `2026-12-15`..`2026-12-17`).
- Sina `hfq.js`/`qfq.js` corporate-action factor ingestion (`corporate_action_events`, **1,937** live events on 10-stock pilot).
- Yahoo Finance v8 chart JSON adapter (`yahoo_finance`, `4-digit <10000 / 5-digit >=10000` `.HK` rule, `amount=NULL`, `events=div,splits`, `HTTP 429` circuit-breaking). Adapter & mocked tests pass; live 10-stock cross-check was blocked by HTTP 429 on this VM IP.
- Append-only versioned `provider_daily_bars` (`observation_id`, `version_num`, `content_hash`, `raw_file_sha256` included in version check, `NaN`-safe legacy migration) + `provider_daily_bars_latest` view; `cross_source_audit` isolated by `(stock_code, trade_date, adjustment_type)` with `amount_conflict_zero_vs_positive` and `non_session_date`; `canonical_daily_bars` isolated by `(stock_code, trade_date, adjustment_type, policy_version)` with `primary_observation_id` / `amount_observation_id`, positive-amount fallback upgrade, fail-closed HKD & XHKG-session guards, purge on empty/missing `stock_codes`, and end-to-end `policy_version` propagation into `daily_bars`, `daily_features`, `forward_labels`, `audit-bars`, `event-study`, and `scan`.
- Offline Webb-site `stockListings` and per-issue daily quote CSV importers.
- Eastmoney, optional TickFlow, and local Stooq archive adapters.
- `ruff` clean and `pytest` passing (**106 tests**).

Not yet implemented/validated (Phase 2+):
- Programmatic daily alignment of a machine-readable Xueqiu export for `08218` (`2025-12-05`..`2026-05-06`).
- Yahoo Finance live multi-stock cross-check from an unthrottled residential/local IP.
- Obtaining/importing the full Webb-site dump at scale and joining its `issueID` history to the OHLCV research panel (survivorship bias remains).
- Authoritative pre-2006 / post-2027 HKEX trading calendar source beyond `exchange_calendars`'s built-in horizon.
- Applying `corporate_action_events` to produce fully adjusted/total-return price & label series.
- CCASS shareholding concentration, HKEXnews filing catalysts, Triple-Barrier labels (`MFE-first`/`MAE-first`), and purged walk-forward validation.
- Unattended scheduled archival workflow (recommended for keeping HKEX Daily Quotations permanently inside the ~2-month rolling window).

See [FREE_DATA_ARCHITECTURE.md](FREE_DATA_ARCHITECTURE.md) and [CASE_STUDY_08218_RECONCILIATION.md](CASE_STUDY_08218_RECONCILIATION.md) for full details and empirical results.
