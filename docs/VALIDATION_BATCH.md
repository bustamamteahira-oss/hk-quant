# 50-Security Validation Batch

This workflow creates a reproducible, isolated daily-bar validation batch. It does
not download data automatically and does not build features or labels.

## Eligibility and sampling

- Only securities classified as `ordinary` or `ordinary_candidate` are eligible.
  ETFs, REITs, warrants/CBBCs and other instrument classes are excluded.
- The target allocation is 80% Main Board and 20% GEM.
- If a board does not have enough eligible securities, the remaining quota is
  filled from the other eligible board group, then any other/unknown board
  ordinary-equity candidates.
- Selection is deterministic for a given seed and current security-master
  snapshot.
- By default, securities that already have `hk_auto/raw` bars are excluded.
  This keeps the 50-security batch separate from the earlier five-security
  smoke test.
- The HKEX securities list does not provide market capitalization or free float.
  Therefore this is a board-stratified pipeline validation sample, **not** a
  market-cap-stratified small-cap sample. Review liquidity after the data has
  been ingested.

## Create the manifest

Run universe sync first if the local security master is empty or stale:

```bash
hkrocket sync-universe
hkrocket prepare-validation-batch --size 50 --seed 20261222
```

The default output is:

```text
reports/validation_batch_50.csv
```

Inspect it before requesting any data:

```bash
cat reports/validation_batch_50.csv
```

The CSV contains `stock_code`, issuer/security metadata, `selection_group`,
`sample_seed`, and the selection method. Stock codes are kept as five-character
strings so leading zeroes are preserved.

To preview without writing the manifest:

```bash
hkrocket prepare-validation-batch --size 50 --seed 20261222 --dry-run
```

## Backfill only the manifest

The manifest is validated against the local classified ordinary-equity universe.
Duplicate codes, unknown codes, and non-equity instruments are rejected.
`--codes-file` cannot be combined with `--limit`.

```bash
hkrocket backfill-bars \
  --source auto \
  --start 2024-01-01 \
  --codes-file reports/validation_batch_50.csv \
  --force \
  --retry-failed
```

This command is restricted to the 50 listed securities; it does not backfill the
remaining universe.

## Audit only the manifest

```bash
hkrocket audit-bars \
  --source auto \
  --codes-file reports/validation_batch_50.csv
```

The batch-scoped audit writes:

- `reports/data_quality_validation_batch_50.md`
- `reports/invalid_ohlc_validation_batch_50.csv`
- a timestamped `reports/bar_coverage_validation_batch_50_*.csv`

Do not run `build-features`, `build-labels`, or `event-study` until the batch
audit has been reviewed. In particular, confirm provider mix, amount coverage,
missing-date coverage, rate limits, duplicate rows, and OHLC exceptions.
