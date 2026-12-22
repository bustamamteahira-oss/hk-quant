from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..normalization import normalize_stock_code
from ..storage.duckdb_store import DuckDBStore


def read_codes_file(path: str | Path) -> list[str]:
    """Read a stock-code manifest CSV while preserving HKEX leading zeroes."""
    manifest_path = Path(path)
    try:
        frame = pd.read_csv(manifest_path, dtype={"stock_code": "string"}, keep_default_na=False)
    except (OSError, pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(f"cannot read stock-code manifest {manifest_path}: {exc}") from exc

    if "stock_code" not in frame.columns:
        raise ValueError(f"stock-code manifest {manifest_path} must contain a stock_code column")
    if frame.empty:
        raise ValueError(f"stock-code manifest {manifest_path} contains no securities")

    try:
        codes = [normalize_stock_code(value) for value in frame["stock_code"]]
    except ValueError as exc:
        raise ValueError(f"invalid stock_code in manifest {manifest_path}: {exc}") from exc

    if len(codes) != len(set(codes)):
        duplicates = sorted({code for code in codes if codes.count(code) > 1})
        raise ValueError(f"stock-code manifest contains duplicate codes: {duplicates}")
    return codes


def validate_candidate_codes(
    store: DuckDBStore, codes: list[str], *, allow_unlisted: bool = False
) -> list[str]:
    """Require every manifest code to be in the current ordinary-equity universe unless allow_unlisted."""
    if allow_unlisted:
        return codes
    eligible = set(store.get_universe(include_unknown=False))
    unknown = sorted(set(codes) - eligible)
    if unknown:
        raise ValueError(
            "manifest contains securities absent from the classified ordinary-equity "
            f"universe (or classified as non-equity): {unknown}"
        )
    return codes


def _board_group(value: object) -> str:
    if value is None or pd.isna(value):
        return "Other / Unknown"
    normalized = re.sub(r"[^A-Z]", "", str(value).upper())
    if "MAINBOARD" in normalized or normalized == "MAIN":
        return "Main Board"
    if normalized == "GEM" or "GROWTHENTERPRISEMARKET" in normalized:
        return "GEM"
    return "Other / Unknown"


def create_validation_batch(
    settings: Settings,
    size: int = 50,
    seed: int = 20261222,
    output_path: str | Path | None = None,
    include_existing_bars: bool = False,
    dry_run: bool = False,
    existing_source: str = "hk_auto",
) -> dict:
    """Create a reproducible board-stratified manifest of ordinary HKD HKEX equities.

    The default allocation targets 80% Main Board and 20% GEM, filling any
    unavailable quota from the remaining eligible ordinary-equity candidates.
    Non-HKD dual counters (e.g. RMB/USD) are excluded. Existing ingested
    securities for ``existing_source`` (or any source when ``'any'``) are
    excluded by default so the batch stays independent from earlier smoke tests.
    """
    if size <= 0:
        raise ValueError("validation batch size must be positive")

    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        candidates = store.query_df(
            """
            SELECT stock_code, name, board, instrument_type, security_category,
                   board_lot, isin, currency
            FROM security_master
            WHERE instrument_type IN ('ordinary', 'ordinary_candidate')
              AND (currency IS NULL OR TRIM(currency) = '' OR UPPER(TRIM(currency)) = 'HKD')
            ORDER BY stock_code
            """
        )
        if candidates.empty:
            raise ValueError(
                "no classified ordinary-equity securities found; run hkrocket sync-universe first"
            )

        excluded_existing = 0
        if not include_existing_bars:
            if existing_source == "any":
                existing_df = store.query_df(
                    "SELECT DISTINCT stock_code FROM daily_bars WHERE adjustment_type = 'raw'"
                )
            else:
                existing_df = store.query_df(
                    """
                    SELECT DISTINCT stock_code FROM daily_bars
                    WHERE source = ? AND adjustment_type = 'raw'
                    """,
                    [existing_source],
                )
            existing = set(existing_df["stock_code"].astype(str))
            excluded_existing = int(candidates["stock_code"].isin(existing).sum())
            candidates = candidates[~candidates["stock_code"].isin(existing)].copy()

    candidates["selection_group"] = candidates["board"].map(_board_group)
    if len(candidates) < size:
        raise ValueError(
            f"requested {size} securities but only {len(candidates)} eligible "
            "ordinary-equity securities remain after exclusions"
        )

    grouped = {
        group: candidates[candidates["selection_group"] == group]
        .sort_values("stock_code")
        .to_dict("records")
        for group in ("Main Board", "GEM", "Other / Unknown")
    }
    main_quota = (size * 8 + 5) // 10
    quotas = {"Main Board": main_quota, "GEM": size - main_quota}
    rng = random.Random(seed)
    selected: list[dict] = []
    selected_codes: set[str] = set()

    for group in ("Main Board", "GEM"):
        pool = grouped[group]
        take = min(quotas[group], len(pool))
        if take:
            chosen = rng.sample(pool, take)
            selected.extend(chosen)
            selected_codes.update(row["stock_code"] for row in chosen)

    remaining = size - len(selected)
    if remaining:
        fallback_pool = [
            row
            for group in ("Main Board", "GEM", "Other / Unknown")
            for row in grouped[group]
            if row["stock_code"] not in selected_codes
        ]
        selected.extend(rng.sample(fallback_pool, remaining))

    group_order = {"Main Board": 0, "GEM": 1, "Other / Unknown": 2}
    manifest = pd.DataFrame(selected)
    manifest["sample_seed"] = seed
    manifest["batch_size"] = size
    manifest["selection_method"] = "board_stratified_80_20"
    manifest["_group_order"] = manifest["selection_group"].map(group_order)
    manifest = manifest.sort_values(["_group_order", "stock_code"]).drop(
        columns="_group_order"
    ).reset_index(drop=True)

    destination = (
        Path(output_path)
        if output_path is not None
        else Path(settings.reports_dir) / f"validation_batch_{size}.csv"
    )
    if not dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(destination, index=False)

    board_counts = manifest["selection_group"].value_counts().to_dict()
    return {
        "size": len(manifest),
        "requested_size": size,
        "seed": seed,
        "output_path": str(destination),
        "board_counts": board_counts,
        "excluded_existing_bars": excluded_existing,
        "written": not dry_run,
        "selection_basis": "listing_board_only_not_market_cap",
    }
