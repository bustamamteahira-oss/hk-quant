# HK Quant — Project Handoff / Engineering Status

**Repository:** `bustamamteahira-oss/hk-quant`  
**Prepared:** 2026-12-22  
**Purpose:** Preserve the project's current implementation state, empirical findings, known limitations, and recommended next steps for a new technical owner.

> This document distinguishes implemented and observed facts from hypotheses and proposed work. Do not treat planned integrations or unverified interpretations as completed functionality.
>
> **Phase 0 & Phase 1 Completion Addendum (`feature/phase0-phase1-data-engine`, 2026-12-22):**  
> Subsequent engineering work completed Phase 0 and Phase 1 on branch `feature/phase0-phase1-data-engine` (including three rounds of external audit remediation) — adding `exchange_calendars` `XHKG` calendar provenance (global stable `session_index`, true boundary neighbors, `is_approximate` flagged outside `2006-12-22`..`2027-12-22`), append-only versioned `provider_daily_bars` (`provider_daily_bars_latest` view; `raw_file_sha256` included in version checks; `NaN`-safe migration), HKEX Public Daily Quotations raw-byte HTML archiver (Main Board & GEM, SHA-256 verified, UTC-timestamped revisions, chronological `--from-dir` replay), Yahoo Finance v8 adapter (mock-tested; live VM hit HTTP 429), Sina `hfq.js`/`qfq.js` factor ingestion, `cross_source_audit` isolated by `adjustment_type` (with `amount_conflict_zero_vs_positive` and `non_session_date`), `canonical_daily_bars` isolated by `(adjustment_type, policy_version)` (with `primary_observation_id`/`amount_observation_id`, zero-amount fallback upgrade, fail-closed HKD & XHKG-session guards, atomic purge including empty/missing `stock_codes`), end-to-end `policy_version` propagation into `daily_bars` / `daily_features` / `forward_labels` / `event-study` / `scan`, `build-labels` CLI wiring for strict fixed XHKG session windows with `min_window_coverage=1.0` gating (`incomplete_window_coverage`), and `event-study` cooldown using the full `XHKG` calendar. The `08218` "86 *consecutive* possible price fills" statement was traced to post-hoc grouping on a filtered CSV; however, the 86 individual suspected no-trade days still exist and the reported Xueqiu activity conflict has **not** yet been independently exported or programmatically reconciled. See [FREE_DATA_ARCHITECTURE.md](FREE_DATA_ARCHITECTURE.md) and [CASE_STUDY_08218_RECONCILIATION.md](CASE_STUDY_08218_RECONCILIATION.md). Historical sections below are preserved as recorded at handoff time.

---

## 1. Executive summary

The repository is a Hong Kong equities quantitative-research data pipeline. Work completed so far has focused on multi-provider daily-bar ingestion, OHLC validation, storage correctness, a reproducible validation batch, and diagnostic data-quality flags.

The main finding from the latest local validation is that a subset of thinly traded securities has a high proportion of zero-volume/zero-amount observations with unchanged OHLC prices. One especially important case is stock code **08218**: Tencent's feed returned 86 consecutive observations marked as possible price fills from 2025-12-05 through 2026-05-06, all with zero volume and zero amount. The user independently inspected Xueqiu and reported that the same period has daily turnover/amount. This is a material cross-provider conflict, but it has **not yet been independently exported, aligned, or programmatically verified**.

The next engineering priority should be to introduce Yahoo Finance as an additional third-party reference provider and an HKEX official-data import path, while preserving raw provider observations and building explicit cross-source reconciliation. Neither integration has been implemented yet. HKEX data access, product scope, licensing, and file formats must be confirmed before implementation.

---

## 2. Repository and pull-request status

### PR #1 — merged

- PR: https://github.com/bustamamteahira-oss/hk-quant/pull/1
- Squash-merged into `main`.
- Merge commit: `9738ea45f632b79641c6ea8e78946f2f16406129`.
- Work included multi-source routing and OHLC quality validation, a DuckDB connection read/write fix, exception reporting, HKEX security master data, and Webb-site historical registration handling.
- CI was reported successful at merge time.

Known limitations remaining after PR #1:
- Historical security-universe reconstruction is incomplete and can contain survivorship bias.
- The current backfill universe is based on current survivors, not a point-in-time (PIT) historical universe.
- `adjustment_type` is currently `raw`; adjusted-price methodology is not complete.
- Delisted securities and full historical PIT membership are not yet comprehensively reconstructed.
- Formal feature and label generation is not yet complete.

### PR #2 — open; validation batch and quality diagnostics

- PR: https://github.com/bustamamteahira-oss/hk-quant/pull/2
- Branch: `feature/validation-batch-50`
- Last known head recorded in project notes: `b47ba5c7b6364b4c41d763219f8a3e3752a743be`.
- PR adds a validation-batch manifest, manifest-driven backfill and audit, and quality-flag diagnostics.
- At the last recorded check, CI run `50910886524` was queued. Its final result has **not** been confirmed in this handoff. Check GitHub Actions before merging.
- This handoff document is being added to the PR #2 branch.

Validation-batch design:
- Manifest sampling used seed `20261222`.
- Initial sample design: 40 Main Board + 10 GEM securities.
- This is a board-category sample, **not** a market-cap stratified sample and must not be described as a small-cap sample.
- Existing data was excluded by the sampling workflow; five securities with existing bars were previously excluded.
- The Tencent validation input used locally was `reports/validation_batch_tencent.csv`, containing 44 securities. Do not conflate the initial 50-name manifest design with the 44 securities actually included in this Tencent backfill run.

Tencent provider mapping already implemented:
- Tencent raw row index 8 is amount in units of HKD 10,000; normalize by multiplying by 10,000 to HKD.
- Tencent raw row index 7 is turnover rate; preserve as returned.
- A prior comparison across 9 securities and 6,451 common dates found 6,451/6,451 amount observations within 1% relative error against Sina. Median relative error was approximately `7.46e-08`.
- This is evidence for the mapping on that comparison sample, not a guarantee for all securities and dates.

---

## 3. Implemented data-quality diagnostics

PR #2 adds diagnostic flags and a CSV report. The flags preserve source rows; they do not delete records or synthesize values.

| Flag | Current rule | Interpretation / limitation |
|---|---|---|
| `no_trade_day` | `volume == 0 AND amount == 0` | Zero-activity observation in the provider response; not proof of an exchange suspension or a true no-trade session. |
| `stale_close` | Current close equals previous observed close | The previous row is the previous available observation, not necessarily the previous HKEX trading session. Unchanged close alone is not proof of provider fill. |
| `possible_price_fill` | `no_trade_day AND stale_close` | Diagnostic suspicion only; not a definitive classification. |
| `amount_suspect_zero` | `volume > 0 AND amount == 0` | Activity fields conflict; investigate precision, units, and provider behavior. Do not synthesize amount as close × volume. |

The audit output includes counters and writes:
- `reports/data_quality_validation_batch_tencent.md`
- `reports/bar_quality_flags_validation_batch_tencent.csv`
- `reports/invalid_ohlc_validation_batch_tencent.csv`

The CSV contains, among others: `stock_code`, `trade_date`, `provider_used`, OHLC, `volume`, `amount`, `turnover_rate`, `previous_close`, and the four flags.

### Latest local Tencent backfill and audit

User ran:

```bash
hkrocket backfill-bars \
  --source tencent \
  --start 2024-01-01 \
  --end 2026-12-21 \
  --codes-file reports/validation_batch_tencent.csv \
  --force
```

Reported result:

```text
success=44, no_data=0, skipped=0, failed=0, rate_limited=0, rows=30327
```

Then:

```bash
hkrocket audit-bars \
  --source tencent \
  --codes-file reports/validation_batch_tencent.csv
```

Latest reported audit:

| Metric | Result |
|---|---:|
| Rows | 30,327 |
| Securities | 44 |
| Duplicate rows | 0 |
| Amount rows | 30,327 |
| Amount coverage | 100% |
| Zero-volume rows | 6,643 |
| Invalid OHLC rows | 0 |
| Negative activity rows | 0 |
| `no_trade_day` | 6,643 |
| `stale_close` | 10,092 |
| `possible_price_fill` | 5,836 |
| `amount_suspect_zero` | 67 |
| First date | 2024-01-02 |
| Last date | 2026-12-21 |
| Universe mode | `current_survivors_backfill` |
| Adjustment type | `raw` |
| Scope | 44 manifest securities |

The 30,327 direct Tencent rows were previously checked in DuckDB:
- null amount: 0
- NaN amount: 0
- valid amount: 30,327
- negative amount: 0
- min amount: 0
- max amount: 2,458,259,800 HKD

Activity combinations:
- zero volume / zero amount: 6,643
- zero volume / positive amount: 0
- positive volume / zero amount: 67
- positive volume / positive amount: 23,617
- positive volume / missing amount: 0

The 67 positive-volume/zero-amount observations appear to involve very small activity in many cases, but this has not been conclusively established. Treat as suspect; do not impute.

### Continuous-run analysis supplied by the user

The user's run-length analysis grouped adjacent observations in the provider data by `stock_code` and `possible_price_fill`. The resulting run lengths count **adjacent observations in the downloaded data**, not verified consecutive HKEX trading sessions.

Run-length distribution:

| Observations per run | Number of runs |
|---:|---:|
| 1 | 648 |
| 2 | 344 |
| 3 | 217 |
| 4 | 121 |
| 5 | 89 |
| 6 | 60 |
| 7 | 42 |
| 8 | 27 |
| 9 | 23 |
| 10 | 25 |
| 11 | 12 |
| 12 | 19 |
| 13 | 9 |
| 14 | 8 |
| 15 | 7 |
| 16 | 3 |
| 17 | 4 |
| 18 | 1 |
| 19 | 3 |
| 20 | 6 |
| 21 | 4 |
| 22 | 2 |
| 23 | 2 |
| 24 | 1 |
| 27 | 2 |
| 31 | 1 |
| 32 | 1 |
| 33 | 1 |
| 37 | 1 |
| 38 | 1 |
| 39 | 1 |
| 40 | 1 |
| 86 | 1 |

Longest run:
- Security `08218` (normalized code; sometimes displayed as `8218` when pandas inferred an integer)
- 86 observations
- 2025-12-05 through 2026-05-06

Other long runs included:
- 08218: 40 observations, 2024-03-12 through 2024-05-13
- 08218: 39 observations, 2025-04-25 through 2025-06-23
- 08218: 38 observations, 2026-10-16 through 2026-12-21
- 08218: 37 observations, 2024-10-24 through 2024-12-13
- 03395: 33 observations, 2024-06-25 through 2024-08-12
- 08419: 32 observations, 2024-06-11 through 2024-08-08
- 03699: 31 observations, 2024-07-04 through 2024-08-27

Highest per-security possible-fill proportions reported:

| Code | Rows | No-trade rows | Possible fills | Possible-fill % |
|---|---:|---:|---:|---:|
| 08218 | 621 | 582 | 558 | 89.86% |
| 08419 | 588 | 545 | 507 | 86.22% |
| 02987 | 7 | 7 | 6 | 85.71% |
| 03395 | 375 | 317 | 277 | 73.87% |
| 00383 | 557 | 425 | 401 | 71.99% |
| 01536 | 346 | 281 | 249 | 71.97% |
| 03699 | 477 | 368 | 341 | 71.49% |
| 08462 | 417 | 343 | 296 | 70.98% |
| 00660 | 418 | 313 | 292 | 69.86% |
| 08422 | 446 | 350 | 309 | 69.28% |

Caution: codes in console output may lose leading zeroes due to pandas type inference. Always read `stock_code` as a string and normalize to five digits, for example:

```python
df = pd.read_csv(path, dtype={"stock_code": "string"})
df["stock_code"] = df["stock_code"].str.zfill(5)
```

---

## 4. Important case study: 08218 and Xueqiu conflict

The user inspected Xueqiu and reported that security 08218 has **daily turnover/amount on each day** in the period 2025-12-05 through 2026-05-06.

Tencent's corresponding 86 observations in the quality report were all:
- `volume = 0`
- `amount = 0`
- OHLC values all equal within each row
- `close = previous_close`
- `no_trade_day = True`
- `stale_close = True`
- `possible_price_fill = True`

No positive-volume rows were found inside that interval in the Tencent CSV. The displayed price changed between the beginning and end of the interval, despite the absence of reported activity within the interval.

**Interpretation:** This is now a reported cross-provider activity conflict, not merely a generic thin-trading observation. It is not yet independently verified because the Xueqiu observation has not been supplied as a machine-readable export and date-aligned against Tencent. Do not claim that Tencent is definitively wrong until that comparison is performed. Possible explanations include provider coverage/normalization defects, different instrument mapping, field semantics, or a discrepancy in the inspected Xueqiu view.

A previous suggested DuckDB query can be used to inspect whether other sources are already present:

```sql
SELECT stock_code, trade_date, source, provider_used,
       open, high, low, close, volume, amount
FROM daily_bars
WHERE stock_code = '08218'
  AND trade_date BETWEEN '2025-12-01' AND '2026-05-12'
ORDER BY trade_date, source;
```

The local database currently distinguishes:
- `source`: ingestion/source label (e.g. `tencent_finance`, `hk_auto`)
- `provider_used`: provider identity recorded by the ingestion path

Do not conflate these fields.

---

## 5. Existing local development workflow

Known local project path:
`/Users/youzuyu/Documents/Project/hk-quant`

The user runs commands locally on macOS with an active `.venv`; `hkrocket` is installed editable.

Known settings and storage usage:
- `load_settings()`
- settings include `data_dir`, `db_path`, `raw_dir`, `reports_dir`
- DuckDB store construction: `DuckDBStore(settings.db_path, settings.raw_dir)`
- query helper: `query_df(sql)`
- database: `data/research.duckdb`

Useful commands:

```bash
# Backfill the 44-security Tencent validation set
hkrocket backfill-bars --source tencent \
  --start 2024-01-01 --end 2026-12-21 \
  --codes-file reports/validation_batch_tencent.csv --force

# Audit the same source and securities
hkrocket audit-bars --source tencent \
  --codes-file reports/validation_batch_tencent.csv

# Open the generated CSV in macOS
open reports/bar_quality_flags_validation_batch_tencent.csv
```

---

## 6. Provider integration direction: Yahoo Finance and HKEX official data

The user has explicitly chosen to proceed with Yahoo Finance and official HKEX data as additional reference inputs.

### Yahoo Finance — proposed, not implemented

Proposed role:
- Third-party cross-check for historical daily bars where coverage exists.
- Compare adjusted/unadjusted price series, volume, dates, and instrument mapping.
- Do not assume full coverage of all Hong Kong small/illiquid securities.
- The commonly used `yfinance` package is a third-party wrapper around Yahoo Finance endpoints; it is not a guaranteed stable official data API. Expect rate limits, endpoint changes, and coverage gaps.
- Preserve raw response and retrieval metadata; record price adjustment mode and currency/unit assumptions.

Suggested implementation shape:
- A separate `YahooFinanceProvider` adapter.
- Explicit HK ticker mapping (often a Yahoo suffix such as `.HK`, but validate symbol conventions per instrument).
- Date-range and retry/rate-limit handling.
- Unit tests with mocked responses; no network calls in ordinary unit tests.
- Store provider-specific raw data separately from canonical bars.

### HKEX official data — proposed, not implemented

Proposed role:
- Official reference for security master, exchange calendar, and whatever end-of-day/statistical fields are actually licensed and delivered.
- Do not assume an official free, unrestricted, complete historical OHLCV API exists.
- HKEX data products have different scope, delivery mechanisms, historical coverage, and licensing terms. Confirm the exact product, fields, rights, price, and delivery format before coding against it.
- Potential delivery mechanisms/products may include downloadable files, SFTP, or cloud delivery, depending on the licensed product.
- Keep official-file ingestion separate from web scraping. Do not scrape restricted products or bypass access controls.
- Record product name, file name, delivery date, effective date, schema version, license/usage constraints, and checksum.

Suggested implementation shape:
- An `HKEXOfficialImporter` for documented, licensed files.
- File/schema validation and immutable raw-file retention.
- Mapping layer into normalized reference tables.
- Import reports that identify missing fields rather than fabricate OHLC or volume.

### Architecture recommendation

Avoid overwriting one provider's row with another provider's row. A suitable target architecture is:

```text
Tencent / Sina / Yahoo / licensed HKEX files
                    |
                    v
         Immutable provider raw layer
                    |
                    v
          Normalization by provider
                    |
                    v
       Cross-source date/security audit
                    |
                    v
      Quality and source-selection policy
                    |
                    v
       Canonical research daily bars
                    |
                    v
          Features / labels / backtests
```

Potential tables (names are proposals, not existing schema):
- `provider_daily_bars`: normalized provider-specific observations, retaining provider identity.
- `cross_source_audit`: per-security/per-date field comparisons and conflict reasons.
- `provider_quality_stats`: rolling coverage, missingness, mismatch, and error metrics.
- `canonical_daily_bars`: selected research observation with explicit source provenance and selection reason.

A provider should not be declared universally best based on one security or one date range. Selection should be field-aware and potentially security/date-specific. Preserve source provenance and make selection reproducible.

---

## 7. Known limitations and unresolved risks

1. **Survivorship bias:** current validation universe is not a point-in-time historical universe. Backtests based on it can be biased.
2. **Security master history:** delisted names, code changes, corporate actions, and historical board membership need more complete PIT treatment.
3. **Adjustment policy:** current observations are labeled `raw`; corporate-action adjustment and total-return conventions need a documented design.
4. **Trading calendar:** the current stale-close diagnostic compares adjacent available observations, not necessarily adjacent exchange sessions. Add an authoritative HKEX calendar before interpreting run lengths as trading-session runs.
5. **Suspension vs no trade:** zero volume/amount is not enough to infer suspension. Require exchange status or corroborating evidence.
6. **Provider conflict:** Xueqiu's reported 08218 activity has not yet been exported and reconciled programmatically.
7. **Amount semantics:** confirm currency, scale, and gross/net definitions for every provider. Tencent's amount scaling was empirically cross-checked on a limited sample only.
8. **Positive volume / zero amount:** 67 observations remain unexplained. Do not fill using close × volume.
9. **Yahoo coverage and terms:** validate symbol coverage, history depth, adjustment behavior, and applicable usage terms.
10. **HKEX licensing:** confirm authorized product and rights before importing or redistributing official files.
11. **CI:** latest known PR #2 CI status was queued, not confirmed passed.
12. **No formal alpha pipeline yet:** features, labels, PIT-safe universe, survivorship-aware evaluation, and realistic trading-cost/backtest assumptions remain future work.

---

## 8. Recommended handover plan for the next technical owner

### Phase 0 — establish a reproducible baseline
1. Pull latest `main` and PR #2 branch; inspect current diff and CI.
2. Run unit tests and CLI help; confirm the local database and validation artifacts.
3. Re-run the 44-security Tencent audit and archive the exact command, commit SHA, and report outputs.
4. Confirm whether PR #2 should be merged as-is or revised before merge.

### Phase 1 — verify the 08218 conflict
1. Obtain a machine-readable Xueqiu export for 08218, ideally the same date interval.
2. Confirm code/instrument identity and daily field definitions.
3. Align dates and compare OHLC, volume, and amount.
4. Add at least one more independent reference where coverage is available.
5. Record the result as a reproducible cross-source case study.

### Phase 2 — provider data model and reconciliation
1. Design immutable provider-specific storage and provenance before adding more providers.
2. Specify normalized units, currency, adjustment type, timestamp/date conventions, and missing-value semantics.
3. Add cross-source audit metrics and deterministic reports.
4. Add tests for zero-vs-positive activity conflicts, missing sessions, symbol mapping, and amount scaling.

### Phase 3 — Yahoo adapter
1. Implement a separate provider adapter with explicit symbol mapping and rate-limit handling.
2. Mock network responses in tests.
3. Run a small pilot on the 44-security set.
4. Publish coverage and mismatch reports; do not silently change the canonical source.

### Phase 4 — HKEX official import
1. Confirm licensed product and data access.
2. Obtain sample official files and data dictionary.
3. Implement a versioned importer with immutable raw-file storage and schema validation.
4. Compare official fields against vendor observations.
5. Document licensing restrictions and retention/distribution rules.

### Phase 5 — research readiness
1. Build a PIT security universe and historical listing/delisting coverage.
2. Define corporate-action adjustment and total-return methodology.
3. Add calendar-aware inactivity/suspension diagnostics.
4. Build point-in-time-safe features and labels.
5. Add realistic liquidity, transaction-cost, and execution constraints before backtesting.

---

## 9. Research and operational guardrails

- Never overwrite raw provider observations.
- Never convert a zero-activity vendor row into a confirmed suspension without evidence.
- Never use unchanged close alone as proof of forward-fill.
- Never synthesize amount from `close × volume` to hide missing or zero source data.
- Never compare amount fields until units/currency/definition are normalized.
- Never merge provider records solely on a numeric stock code without validating instrument identity and zero-padding.
- Preserve `source`, `provider_used`, `adjustment_type`, retrieval time, and provider raw payload/file reference.
- Keep diagnostic flags separate from hard exclusion rules.
- Any canonical source-selection policy must be explicit, versioned, testable, and auditable.
- Do not describe the current 44-name validation set as a complete HKEX universe or as a market-cap-stratified sample.

---

## 10. Current status at a glance

| Workstream | Status |
|---|---|
| Multi-source routing and OHLC checks | Implemented in merged PR #1 |
| DuckDB connection fix | Implemented in merged PR #1 |
| HKEX security master / Webb-site history handling | Partial implementation in merged PR #1 |
| Validation batch and manifest-driven audit | Implemented in open PR #2 |
| Tencent amount unit mapping | Implemented; cross-checked on limited sample |
| Quality flags and CSV report | Implemented in open PR #2 |
| 44-security Tencent backfill | Completed locally by user |
| 08218 Xueqiu cross-source conflict | Reported by user; programmatic verification pending |
| Yahoo Finance provider | Not implemented |
| HKEX licensed historical-data importer | Not implemented; access/product confirmation pending |
| Provider-wide cross-source audit layer | Proposed, not implemented |
| PIT universe / delisted history | Incomplete |
| Corporate-action adjusted series | Incomplete |
| Features / labels / backtesting | Not yet a completed pipeline |

**Handoff conclusion:** The project has a working ingestion and audit foundation, but should not yet be treated as a research-grade, survivorship-safe, cross-provider canonical market-data system. The highest-value next work is to make provider observations independently traceable, verify the 08218 conflict, add Yahoo as a reference adapter, and design an HKEX licensed-file importer based on actual authorized data samples.
