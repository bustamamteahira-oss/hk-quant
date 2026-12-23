#!/usr/bin/env python3
"""只读离线深度审计脚本（绝不修改 DuckDB 与原始归档文件）。

对本地 ``research.duckdb`` 与 HKEX 官方报价单归档执行 11 项硬不变量校验、
宇宙排除画像、普通股未匹配极端跳空、真正非名义异常 OHLC、严重跨源冲突、
缺失 XHKG 交易日与真实连续疑似填充统计、失败/缺失普通股清单、Sina 因子与
公司行动健康检查，并生成供外部审计回传复核的 Markdown、JSON 与 6 份 CSV。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hkrocket.calendar import HKEXCalendar  # noqa: E402
from hkrocket.config import load_settings  # noqa: E402
from hkrocket.normalization import OHLC_PRICE_TOLERANCE  # noqa: E402

ORDINARY_TYPES = ("ordinary", "ordinary_candidate")
CSV_SCHEMAS: dict[str, list[str]] = {
    "deep_audit_unmatched_price_jumps.csv": [
        "stock_code",
        "stock_name",
        "board",
        "instrument_type",
        "trade_date",
        "prev_trade_date",
        "prev_close",
        "close",
        "return_1d",
        "direction",
        "volume",
        "amount",
        "provider_used",
        "nearby_buyback_count",
        "nearby_notice_count",
    ],
    "deep_audit_genuine_invalid_ohlc.csv": [
        "stock_code",
        "stock_name",
        "instrument_type",
        "trade_date",
        "provider_used",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "issue_reason",
    ],
    "deep_audit_top_price_mismatches.csv": [
        "stock_code",
        "stock_name",
        "instrument_type",
        "trade_date",
        "conflict_type",
        "providers_present",
        "provider_count",
        "official_suspended",
        "close_min",
        "close_max",
        "close_rel_spread",
        "volume_min",
        "volume_max",
        "amount_min",
        "amount_max",
        "amount_rel_spread",
        "conflict_detail",
    ],
    "deep_audit_missing_sessions_top.csv": [
        "stock_code",
        "stock_name",
        "board",
        "instrument_type",
        "first_date",
        "last_date",
        "expected_sessions",
        "observed_sessions",
        "official_suspended_days",
        "missing_exchange_sessions",
        "max_possible_fill_run_len",
    ],
    "deep_audit_failed_or_missing_securities.csv": [
        "stock_code",
        "stock_name",
        "board",
        "currency",
        "instrument_type",
        "issue_category",
        "source",
        "adjustment_type",
        "status",
        "rows",
        "first_date",
        "last_date",
        "canonical_rows",
        "last_error",
    ],
    "deep_audit_external_spotcheck_sample.csv": [
        "sample_bucket",
        "stock_code",
        "stock_name",
        "instrument_type",
        "trade_date",
        "provider_info",
        "metric_name",
        "metric_value",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "detail",
    ],
}


def _fetchall_one_scalar(conn: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None) -> Any:
    """Execute SQL using ``fetchall()`` to avoid DuckDB 2.0.1 ``fetchone()`` ResourceInUseException."""
    rows = conn.execute(sql, params or []).fetchall()
    return rows[0][0] if rows else None


def _table_exists(conn: duckdb.DuckDBPyConnection, name: str) -> bool:
    rows = conn.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = ? LIMIT 1",
        [name],
    ).fetchall()
    return bool(rows)


def _table_columns(conn: duckdb.DuckDBPyConnection, name: str) -> set[str]:
    if not _table_exists(conn, name):
        return set()
    rows = conn.execute(f'DESCRIBE "{name}"').fetchall()
    return {str(r[0]) for r in rows}


def _sha256_file_chunked(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, df: pd.DataFrame, columns: list[str]) -> int:
    if df is None or df.empty:
        out = pd.DataFrame(columns=columns)
    else:
        out = df.copy()
        for col in columns:
            if col not in out.columns:
                out[col] = None
        out = out[columns]
    out.to_csv(path, index=False, encoding="utf-8")
    return int(len(out))


def _format_df_md(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or df.empty:
        return "_（无记录）_"
    view = df.head(max_rows).copy()
    headers = [str(c) for c in view.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in view.itertuples(index=False, name=None):
        vals = []
        for v in row:
            if pd.isna(v):
                vals.append("")
            elif isinstance(v, float):
                vals.append(f"{v:.6g}")
            else:
                vals.append(str(v).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(vals) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_（仅展示前 {max_rows} 行，共 {len(df):,} 行）_")
    return "\n".join(lines)


def _check_hkex_archive_integrity(raw_dir: Path, *, skip_sha256: bool) -> dict[str, Any]:
    hkex_dir = raw_dir / "hkex_daily_quotations"
    result: dict[str, Any] = {
        "hkex_dir": str(hkex_dir),
        "dir_exists": hkex_dir.exists(),
        "skip_sha256": bool(skip_sha256),
        "htm_files": 0,
        "meta_files": 0,
        "verified_ok": 0,
        "sha_mismatches": [],
        "byte_mismatches": [],
        "missing_sidecars": [],
        "orphan_sidecars": [],
        "invalid_sidecars": [],
    }
    if not hkex_dir.exists():
        return result

    htm_files = sorted(p for p in hkex_dir.rglob("*.htm") if p.is_file())
    meta_files = sorted(p for p in hkex_dir.rglob("*.htm.meta.json") if p.is_file())
    htm_set = {p.resolve() for p in htm_files}
    result["htm_files"] = len(htm_files)
    result["meta_files"] = len(meta_files)

    for meta_path in meta_files:
        target_htm = Path(str(meta_path)[: -len(".meta.json")])
        if target_htm.resolve() not in htm_set:
            result["orphan_sidecars"].append(str(meta_path.relative_to(hkex_dir)))

    for htm_path in htm_files:
        rel = str(htm_path.relative_to(hkex_dir))
        meta_path = Path(f"{htm_path}.meta.json")
        if not meta_path.exists():
            result["missing_sidecars"].append(rel)
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            result["invalid_sidecars"].append({"file": rel, "error": str(exc)})
            continue

        file_ok = True
        actual_bytes = htm_path.stat().st_size
        expected_bytes = meta.get("bytes")
        if expected_bytes is None or int(expected_bytes) != actual_bytes:
            result["byte_mismatches"].append(
                {"file": rel, "expected_bytes": expected_bytes, "actual_bytes": actual_bytes}
            )
            file_ok = False

        if not skip_sha256:
            expected_sha = str(meta.get("sha256") or "").lower()
            actual_sha = _sha256_file_chunked(htm_path).lower()
            if not expected_sha or expected_sha != actual_sha:
                result["sha_mismatches"].append(
                    {"file": rel, "expected_sha256": expected_sha, "actual_sha256": actual_sha}
                )
                file_ok = False

        if file_ok:
            result["verified_ok"] += 1

    return result


def _compute_invariants(
    conn: duckdb.DuckDBPyConnection,
    *,
    policy_version: str,
    adjustment: str,
    min_window_coverage: float,
    calendar: HKEXCalendar,
    raw_dir: Path,
    skip_sha256: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tol = OHLC_PRICE_TOLERANCE
    invariants: list[dict[str, Any]] = []
    meta_info: dict[str, Any] = {}

    def record(idx: int, name: str, bad_count: int, detail: str = "", status: str | None = None) -> None:
        st = status if status is not None else ("PASS" if bad_count == 0 else "FAIL")
        invariants.append(
            {
                "id": idx,
                "name": name,
                "status": st,
                "bad_count": int(bad_count),
                "detail": detail,
            }
        )

    has_canon = _table_exists(conn, "canonical_daily_bars")
    has_db = _table_exists(conn, "daily_bars")
    has_feat = _table_exists(conn, "daily_features")
    has_lbl = _table_exists(conn, "forward_labels")
    has_pdb = _table_exists(conn, "provider_daily_bars")
    has_cal = _table_exists(conn, "trading_calendar")

    # 1. 3+1 张 canonical 相关表 policy_version 非空
    null_policy_parts: list[str] = []
    null_policy_total = 0
    for tbl, extra_where in [
        ("canonical_daily_bars", "adjustment_type = ?"),
        ("daily_bars", "source = 'canonical' AND adjustment_type = ?"),
        ("daily_features", "COALESCE(source, '') = 'canonical' AND adjustment_type = ?"),
        ("forward_labels", "COALESCE(source, '') = 'canonical' AND adjustment_type = ?"),
    ]:
        if not _table_exists(conn, tbl):
            null_policy_parts.append(f"{tbl}:missing")
            continue
        cols = _table_columns(conn, tbl)
        if "policy_version" not in cols:
            null_policy_total += 1
            null_policy_parts.append(f"{tbl}:no_col")
            continue
        n = int(
            _fetchall_one_scalar(
                conn,
                f"SELECT COUNT(*) FROM {tbl} WHERE {extra_where} "
                "AND (policy_version IS NULL OR TRIM(policy_version) = '')",
                [adjustment],
            )
            or 0
        )
        null_policy_total += n
        null_policy_parts.append(f"{tbl}={n:,}")
    record(1, "canonical 相关表 policy_version 均非空", null_policy_total, "; ".join(null_policy_parts))

    # 2. canonical_daily_bars 仅含 HKD
    if has_canon and "currency" in _table_columns(conn, "canonical_daily_bars"):
        bad_ccy = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM canonical_daily_bars "
                "WHERE adjustment_type = ? AND policy_version = ? "
                "AND COALESCE(UPPER(TRIM(currency)), '') <> 'HKD'",
                [adjustment, policy_version],
            )
            or 0
        )
        record(2, "canonical_daily_bars 仅含 HKD 币种", bad_ccy)
    else:
        record(2, "canonical_daily_bars 仅含 HKD 币种", 1 if not has_canon else 0, "缺表或缺 currency 列", status="FAIL" if not has_canon else "WARN")

    # 3. 停牌审计行无伪造 OHLC 且零泄漏进 daily_bars(canonical)
    if has_canon and has_db:
        susp_markers = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM canonical_daily_bars "
                "WHERE adjustment_type = ? AND policy_version = ? AND COALESCE(suspended, FALSE)",
                [adjustment, policy_version],
            )
            or 0
        )
        bad_susp_ohlc = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM canonical_daily_bars "
                "WHERE adjustment_type = ? AND policy_version = ? AND COALESCE(suspended, FALSE) "
                "AND (open IS NOT NULL OR high IS NOT NULL OR low IS NOT NULL OR close IS NOT NULL)",
                [adjustment, policy_version],
            )
            or 0
        )
        bad_susp_leak = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM daily_bars d "
                "JOIN canonical_daily_bars c "
                "  ON d.stock_code = c.stock_code AND d.trade_date = c.trade_date "
                "  AND d.adjustment_type = c.adjustment_type "
                "  AND COALESCE(d.policy_version, '') = c.policy_version "
                "WHERE d.source = 'canonical' AND c.adjustment_type = ? AND c.policy_version = ? "
                "  AND COALESCE(c.suspended, FALSE)",
                [adjustment, policy_version],
            )
            or 0
        )
        record(
            3,
            "停牌审计行无伪造 OHLC 且零泄漏进 daily_bars(canonical)",
            bad_susp_ohlc + bad_susp_leak,
            f"suspended_markers={susp_markers:,}, non_null_ohlc={bad_susp_ohlc:,}, leaked={bad_susp_leak:,}",
        )
    else:
        record(3, "停牌审计行无伪造 OHLC 且零泄漏进 daily_bars(canonical)", 1, "缺少 canonical_daily_bars 或 daily_bars")

    # 4. 仅含 XHKG 交易日
    non_sess_dates: list[str] = []
    approx_dates = 0
    if has_canon:
        date_rows = conn.execute(
            "SELECT DISTINCT trade_date FROM canonical_daily_bars "
            "WHERE adjustment_type = ? AND policy_version = ?",
            [adjustment, policy_version],
        ).fetchall()
        for (raw_d,) in date_rows:
            d = pd.Timestamp(raw_d).date()
            if not calendar.is_session(d):
                non_sess_dates.append(str(d))
            if not calendar.is_authoritative_date(d):
                approx_dates += 1
        meta_info["outside_xhkg_horizon_dates"] = approx_dates
        detail = (
            f"sample={sorted(non_sess_dates)[:5]}"
            if non_sess_dates
            else f"distinct_dates={len(date_rows):,}, outside_xhkg_horizon_dates={approx_dates:,}"
        )
        record(4, "canonical_daily_bars 仅含 XHKG 交易日", len(non_sess_dates), detail)
    else:
        record(4, "canonical_daily_bars 仅含 XHKG 交易日", 1, "缺少 canonical_daily_bars")

    # 5. daily_bars(canonical) == eligible canonical_daily_bars（双向键集合反连接）且无重复键
    if has_canon and has_db:
        canon_elig = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM canonical_daily_bars "
                "WHERE adjustment_type = ? AND policy_version = ? "
                "AND NOT COALESCE(suspended, FALSE) "
                "AND open IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL "
                "AND close IS NOT NULL AND volume IS NOT NULL",
                [adjustment, policy_version],
            )
            or 0
        )
        db_canon = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM daily_bars "
                "WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ?",
                [adjustment, policy_version],
            )
            or 0
        )
        missing_in_db = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM canonical_daily_bars c "
                "LEFT JOIN daily_bars d "
                "  ON d.stock_code = c.stock_code AND d.trade_date = c.trade_date "
                "  AND d.adjustment_type = c.adjustment_type "
                "  AND COALESCE(d.policy_version, '') = c.policy_version "
                "  AND d.source = 'canonical' "
                "WHERE c.adjustment_type = ? AND c.policy_version = ? "
                "  AND NOT COALESCE(c.suspended, FALSE) "
                "  AND c.open IS NOT NULL AND c.high IS NOT NULL AND c.low IS NOT NULL "
                "  AND c.close IS NOT NULL AND c.volume IS NOT NULL "
                "  AND d.stock_code IS NULL",
                [adjustment, policy_version],
            )
            or 0
        )
        extra_in_db = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM daily_bars d "
                "LEFT JOIN canonical_daily_bars c "
                "  ON d.stock_code = c.stock_code AND d.trade_date = c.trade_date "
                "  AND d.adjustment_type = c.adjustment_type "
                "  AND COALESCE(d.policy_version, '') = c.policy_version "
                "  AND NOT COALESCE(c.suspended, FALSE) "
                "  AND c.open IS NOT NULL AND c.high IS NOT NULL AND c.low IS NOT NULL "
                "  AND c.close IS NOT NULL AND c.volume IS NOT NULL "
                "WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ? "
                "  AND c.stock_code IS NULL",
                [adjustment, policy_version],
            )
            or 0
        )
        dup_db = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) - COUNT(DISTINCT stock_code || '|' || CAST(trade_date AS VARCHAR)) "
                "FROM daily_bars WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ?",
                [adjustment, policy_version],
            )
            or 0
        )
        record(
            5,
            "daily_bars(canonical) 等于 eligible canonical 且无重复键",
            missing_in_db + extra_in_db + dup_db,
            f"daily_bars={db_canon:,}, eligible_canonical={canon_elig:,}, "
            f"missing_in_daily_bars={missing_in_db:,}, extra_in_daily_bars={extra_in_db:,}, duplicate_keys={dup_db:,}",
        )
    else:
        record(5, "daily_bars(canonical) 等于 eligible canonical 且无重复键", 1, "缺少 canonical_daily_bars 或 daily_bars")

    # 6. 无负量额 / 零量正额 / 正量 NULL 额
    if has_db:
        neg_act = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM daily_bars "
                "WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ? "
                "AND (volume < 0 OR (amount IS NOT NULL AND amount < 0))",
                [adjustment, policy_version],
            )
            or 0
        )
        zero_vol_pos_amt = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM daily_bars "
                "WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ? "
                "AND volume = 0 AND amount > 0",
                [adjustment, policy_version],
            )
            or 0
        )
        pos_vol_null_amt = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM daily_bars "
                "WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ? "
                "AND volume > 0 AND amount IS NULL",
                [adjustment, policy_version],
            )
            or 0
        )
        record(
            6,
            "无负量额、无零量正额、无正量 NULL 额",
            neg_act + zero_vol_pos_amt + pos_vol_null_amt,
            f"neg={neg_act:,}, zero_vol_pos_amt={zero_vol_pos_amt:,}, pos_vol_null_amt={pos_vol_null_amt:,}",
        )
    else:
        record(6, "无负量额、无零量正额、无正量 NULL 额", 1, "缺少 daily_bars")

    # 7. observation_id 引用完整性
    if has_canon and has_pdb:
        canon_cols = _table_columns(conn, "canonical_daily_bars")
        if "primary_observation_id" in canon_cols and "amount_observation_id" in canon_cols:
            dangling_primary = int(
                _fetchall_one_scalar(
                    conn,
                    "SELECT COUNT(*) FROM canonical_daily_bars c "
                    "LEFT JOIN provider_daily_bars p ON c.primary_observation_id = p.observation_id "
                    "WHERE c.adjustment_type = ? AND c.policy_version = ? "
                    "AND c.primary_observation_id IS NOT NULL AND p.observation_id IS NULL",
                    [adjustment, policy_version],
                )
                or 0
            )
            dangling_amount = int(
                _fetchall_one_scalar(
                    conn,
                    "SELECT COUNT(*) FROM canonical_daily_bars c "
                    "LEFT JOIN provider_daily_bars p ON c.amount_observation_id = p.observation_id "
                    "WHERE c.adjustment_type = ? AND c.policy_version = ? "
                    "AND c.amount_observation_id IS NOT NULL AND p.observation_id IS NULL",
                    [adjustment, policy_version],
                )
                or 0
            )
            null_primary = int(
                _fetchall_one_scalar(
                    conn,
                    "SELECT COUNT(*) FROM canonical_daily_bars "
                    "WHERE adjustment_type = ? AND policy_version = ? "
                    "AND primary_observation_id IS NULL",
                    [adjustment, policy_version],
                )
                or 0
            )
            null_amount = int(
                _fetchall_one_scalar(
                    conn,
                    "SELECT COUNT(*) FROM canonical_daily_bars "
                    "WHERE adjustment_type = ? AND policy_version = ? "
                    "AND amount_observation_id IS NULL",
                    [adjustment, policy_version],
                )
                or 0
            )
            meta_info["null_primary_observation_id"] = null_primary
            meta_info["null_amount_observation_id"] = null_amount
            record(
                7,
                "canonical observation_id 引用完整性（无悬空引用）",
                dangling_primary + dangling_amount,
                f"dangling_primary={dangling_primary:,}, dangling_amount={dangling_amount:,}, "
                f"null_primary={null_primary:,}, null_amount={null_amount:,}",
            )
        else:
            record(7, "canonical observation_id 引用完整性（无悬空引用）", 0, "旧表无 observation_id 列", status="WARN")
    else:
        record(7, "canonical observation_id 引用完整性（无悬空引用）", 1, "缺少 canonical_daily_bars 或 provider_daily_bars")

    # 8. forward_labels window_span_sessions == horizon
    if has_lbl:
        bad_span = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM forward_labels "
                "WHERE COALESCE(source, '') = 'canonical' AND adjustment_type = ? AND policy_version = ? "
                "AND window_span_sessions IS NOT NULL AND window_span_sessions <> horizon",
                [adjustment, policy_version],
            )
            or 0
        )
        record(8, "forward_labels window_span_sessions == horizon", bad_span)
    else:
        record(8, "forward_labels window_span_sessions == horizon", 1, "缺少 forward_labels")

    # 9. forward_labels complete_* 覆盖率达标且 mfe/mae 非空；非 complete_* 必为空
    if has_lbl:
        bad_complete_cov = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM forward_labels "
                "WHERE COALESCE(source, '') = 'canonical' AND adjustment_type = ? AND policy_version = ? "
                "AND label_status LIKE 'complete_%' "
                "AND (COALESCE(window_coverage_ratio, 0.0) < ? OR mfe IS NULL OR mae IS NULL)",
                [adjustment, policy_version, float(min_window_coverage)],
            )
            or 0
        )
        bad_incomplete_vals = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM forward_labels "
                "WHERE COALESCE(source, '') = 'canonical' AND adjustment_type = ? AND policy_version = ? "
                "AND label_status NOT LIKE 'complete_%' "
                "AND (mfe IS NOT NULL OR mae IS NOT NULL)",
                [adjustment, policy_version],
            )
            or 0
        )
        record(
            9,
            f"forward_labels complete 覆盖率 >= {min_window_coverage:.2f} 且 mfe/mae 空值一致",
            bad_complete_cov + bad_incomplete_vals,
            f"bad_complete={bad_complete_cov:,}, bad_incomplete_non_null={bad_incomplete_vals:,}",
        )
    else:
        record(9, f"forward_labels complete 覆盖率 >= {min_window_coverage:.2f} 且 mfe/mae 空值一致", 1, "缺少 forward_labels")

    # 10. daily_features 行数 == daily_bars(canonical) 且 trading_calendar 无重复 session_index
    if has_feat and has_db and has_cal:
        db_cnt = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM daily_bars "
                "WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ?",
                [adjustment, policy_version],
            )
            or 0
        )
        feat_cnt = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM daily_features "
                "WHERE COALESCE(source, '') = 'canonical' AND adjustment_type = ? AND policy_version = ?",
                [adjustment, policy_version],
            )
            or 0
        )
        dup_sess_idx = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) - COUNT(DISTINCT session_index) FROM trading_calendar",
            )
            or 0
        )
        cal_approx = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COALESCE(SUM(CASE WHEN is_approximate THEN 1 ELSE 0 END), 0) FROM trading_calendar",
            )
            or 0
        )
        meta_info["trading_calendar_is_approximate_rows"] = cal_approx
        record(
            10,
            "daily_features 行数等于 daily_bars(canonical) 且 trading_calendar session_index 唯一",
            abs(feat_cnt - db_cnt) + dup_sess_idx,
            f"features={feat_cnt:,}, daily_bars={db_cnt:,}, dup_session_index={dup_sess_idx:,}, cal_approx_rows={cal_approx:,}",
        )
    else:
        record(10, "daily_features 行数等于 daily_bars(canonical) 且 trading_calendar session_index 唯一", 1, "缺少 daily_features/daily_bars/trading_calendar")

    # 11. HKEX 官方归档 .htm SHA-256 / 字节数 / sidecar 完整性
    hkex_check = _check_hkex_archive_integrity(raw_dir, skip_sha256=skip_sha256)
    meta_info["hkex_archive"] = hkex_check
    bad_hkex = (
        len(hkex_check["sha_mismatches"])
        + len(hkex_check["byte_mismatches"])
        + len(hkex_check["missing_sidecars"])
        + len(hkex_check["orphan_sidecars"])
        + len(hkex_check["invalid_sidecars"])
    )
    if bad_hkex > 0:
        hkex_status = "FAIL"
    elif hkex_check["htm_files"] == 0 and hkex_check["meta_files"] == 0:
        hkex_status = "WARN"
    elif skip_sha256:
        hkex_status = "SKIPPED"
    else:
        hkex_status = "PASS"
    hkex_detail = (
        f"htm={hkex_check['htm_files']}, meta={hkex_check['meta_files']}, "
        f"ok={hkex_check['verified_ok']}, sha_mismatch={len(hkex_check['sha_mismatches'])}, "
        f"byte_mismatch={len(hkex_check['byte_mismatches'])}, missing_sidecar={len(hkex_check['missing_sidecars'])}, "
        f"orphan_sidecar={len(hkex_check['orphan_sidecars'])}, invalid_sidecar={len(hkex_check['invalid_sidecars'])}"
    )
    if hkex_check["htm_files"] == 0 and hkex_check["meta_files"] == 0:
        hkex_detail += " (未发现 HKEX 归档文件)"
    elif skip_sha256:
        hkex_detail += " (已传 --skip-sha256，跳过哈希重算)"
    record(11, "HKEX 原始归档 .htm SHA-256/字节数/sidecar 完整一致", bad_hkex, hkex_detail, status=hkex_status)

    meta_info["ohlc_tolerance"] = tol
    return invariants, meta_info


def _audit_universe_and_exclusions(
    conn: duckdb.DuckDBPyConnection,
    *,
    adjustment: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "universe_by_type": pd.DataFrame(),
        "conflict_distribution": pd.DataFrame(),
        "non_hkd_distribution": pd.DataFrame(),
        "non_session_top20": pd.DataFrame(),
    }
    if _table_exists(conn, "security_master"):
        out["universe_by_type"] = conn.execute(
            "SELECT COALESCE(instrument_type, '(NULL)') AS instrument_type, COUNT(*) AS securities "
            "FROM security_master GROUP BY 1 ORDER BY 2 DESC"
        ).df()

    if _table_exists(conn, "cross_source_audit"):
        out["conflict_distribution"] = conn.execute(
            "SELECT COALESCE(conflict_type, '(NULL)') AS conflict_type, COUNT(*) AS rows "
            "FROM cross_source_audit WHERE adjustment_type = ? GROUP BY 1 ORDER BY 2 DESC",
            [adjustment],
        ).df()
        out["non_session_top20"] = conn.execute(
            "SELECT stock_code, trade_date, providers_present, conflict_type, conflict_detail "
            "FROM cross_source_audit "
            "WHERE adjustment_type = ? AND (conflict_type = 'non_session_date' OR NOT COALESCE(is_hkex_session, TRUE)) "
            "ORDER BY trade_date DESC, stock_code LIMIT 20",
            [adjustment],
        ).df()

    if _table_exists(conn, "provider_daily_bars_latest"):
        out["non_hkd_distribution"] = conn.execute(
            "SELECT provider_name, COALESCE(UPPER(TRIM(currency)), '(NULL)') AS currency, "
            "COUNT(*) AS rows, COUNT(DISTINCT stock_code) AS securities "
            "FROM provider_daily_bars_latest "
            "WHERE adjustment_type = ? AND COALESCE(UPPER(TRIM(currency)), '') <> 'HKD' "
            "GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 20",
            [adjustment],
        ).df()
    return out


def _audit_unmatched_price_jumps(
    conn: duckdb.DuckDBPyConnection,
    *,
    policy_version: str,
    adjustment: str,
    jump_up: float,
    jump_down: float,
    action_window_days: int,
    sample_limit: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    summary: dict[str, Any] = {
        "jump_up": jump_up,
        "jump_down": jump_down,
        "action_window_days": action_window_days,
        "total_extreme_jumps": 0,
        "matched_action_jumps": 0,
        "unmatched_jumps": 0,
    }
    cols = CSV_SCHEMAS["deep_audit_unmatched_price_jumps.csv"]
    if not (_table_exists(conn, "daily_bars") and _table_exists(conn, "security_master")):
        return summary, pd.DataFrame(columns=cols)

    has_ca = _table_exists(conn, "corporate_action_events")
    if has_ca:
        matched_expr = (
            "EXISTS ("
            "  SELECT 1 FROM corporate_action_events e "
            "  WHERE e.stock_code = j.stock_code "
            "    AND e.ex_date BETWEEN j.trade_date - INTERVAL ? DAY AND j.trade_date + INTERVAL ? DAY "
            "    AND ("
            "      (e.provider_name = 'sina_finance' AND e.split_ratio IS NOT NULL AND ABS(e.split_ratio - 1.0) > 0.01) "
            "      OR (e.provider_name = 'tencent_finance' AND ("
            "            e.action_type IN ('consolidation', 'split', 'dividend') "
            "            OR (e.action_type = 'bonus_or_rights' AND COALESCE(e.description, '') NOT LIKE '%回购%')"
            "          ))"
            "    )"
            ")"
        )
        buyback_expr = (
            "(SELECT COUNT(*) FROM corporate_action_events e "
            " WHERE e.stock_code = j.stock_code "
            "   AND e.ex_date BETWEEN j.trade_date - INTERVAL ? DAY AND j.trade_date + INTERVAL ? DAY "
            "   AND COALESCE(e.description, '') LIKE '%回购%')"
        )
        notice_expr = (
            "(SELECT COUNT(*) FROM corporate_action_events e "
            " WHERE e.stock_code = j.stock_code "
            "   AND e.ex_date BETWEEN j.trade_date - INTERVAL ? DAY AND j.trade_date + INTERVAL ? DAY "
            "   AND e.action_type = 'notice')"
        )
        w = int(action_window_days)
        # Note: DuckDB does not accept bind parameters directly inside INTERVAL ? DAY in all versions,
        # so cast strictly validated int literal.
        matched_sql = matched_expr.replace("INTERVAL ? DAY", f"INTERVAL {w} DAY")
        buyback_sql = buyback_expr.replace("INTERVAL ? DAY", f"INTERVAL {w} DAY")
        notice_sql = notice_expr.replace("INTERVAL ? DAY", f"INTERVAL {w} DAY")
    else:
        matched_sql = "FALSE"
        buyback_sql = "0"
        notice_sql = "0"

    base_cte = f"""
        WITH ordered AS (
            SELECT d.stock_code, sm.name AS stock_name, sm.board, sm.instrument_type,
                   d.trade_date,
                   LAG(d.trade_date) OVER (PARTITION BY d.stock_code ORDER BY d.trade_date) AS prev_trade_date,
                   LAG(d.close) OVER (PARTITION BY d.stock_code ORDER BY d.trade_date) AS prev_close,
                   d.close, d.volume, d.amount, d.provider_used
            FROM daily_bars d
            JOIN security_master sm ON d.stock_code = sm.stock_code
            WHERE d.source = 'canonical'
              AND d.adjustment_type = ?
              AND d.policy_version = ?
              AND sm.instrument_type IN ('ordinary', 'ordinary_candidate')
        ),
        jumps AS (
            SELECT *,
                   (close / prev_close - 1.0) AS return_1d,
                   CASE WHEN (close / prev_close - 1.0) >= ? THEN 'UP' ELSE 'DOWN' END AS direction
            FROM ordered
            WHERE prev_close IS NOT NULL AND prev_close > 0 AND close IS NOT NULL
              AND ((close / prev_close - 1.0) >= ? OR (close / prev_close - 1.0) <= ?)
        ),
        flagged AS (
            SELECT j.*,
                   {matched_sql} AS has_real_action,
                   {buyback_sql} AS nearby_buyback_count,
                   {notice_sql} AS nearby_notice_count
            FROM jumps j
        )
    """
    params = [adjustment, policy_version, float(jump_up), float(jump_up), float(jump_down)]
    stats = conn.execute(
        base_cte
        + """
        SELECT COUNT(*) AS total_extreme,
               COALESCE(SUM(CASE WHEN has_real_action THEN 1 ELSE 0 END), 0) AS matched,
               COALESCE(SUM(CASE WHEN NOT has_real_action THEN 1 ELSE 0 END), 0) AS unmatched
        FROM flagged
        """,
        params,
    ).fetchall()
    if stats:
        summary["total_extreme_jumps"] = int(stats[0][0] or 0)
        summary["matched_action_jumps"] = int(stats[0][1] or 0)
        summary["unmatched_jumps"] = int(stats[0][2] or 0)

    df = conn.execute(
        base_cte
        + """
        SELECT stock_code, stock_name, board, instrument_type, trade_date, prev_trade_date,
               prev_close, close, return_1d, direction, volume, amount, provider_used,
               nearby_buyback_count, nearby_notice_count
        FROM flagged
        WHERE NOT has_real_action
        ORDER BY ABS(return_1d) DESC, trade_date DESC
        LIMIT ?
        """,
        [*params, int(sample_limit)],
    ).df()
    return summary, df


def _audit_genuine_invalid_ohlc(
    conn: duckdb.DuckDBPyConnection,
    *,
    policy_version: str,
    adjustment: str,
    sample_limit: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    tol = OHLC_PRICE_TOLERANCE
    summary = {"total_invalid_ohlc": 0, "nominal_close_outside_hl": 0, "genuine_invalid_ohlc": 0}
    cols = CSV_SCHEMAS["deep_audit_genuine_invalid_ohlc.csv"]
    if not _table_exists(conn, "daily_bars"):
        return summary, pd.DataFrame(columns=cols)

    has_sm = _table_exists(conn, "security_master")
    sm_join = "LEFT JOIN security_master sm ON d.stock_code = sm.stock_code" if has_sm else ""
    sm_cols = "sm.name AS stock_name, sm.instrument_type" if has_sm else "NULL AS stock_name, NULL AS instrument_type"

    invalid_cond = (
        "(d.open IS NULL OR d.high IS NULL OR d.low IS NULL OR d.close IS NULL "
        "OR d.open <= 0 OR d.high <= 0 OR d.low <= 0 OR d.close <= 0 "
        f"OR d.low > d.high + {tol} OR d.open < d.low - {tol} OR d.open > d.high + {tol} "
        f"OR d.close < d.low - {tol} OR d.close > d.high + {tol})"
    )
    nominal_cond = (
        "(d.open > 0 AND d.high > 0 AND d.low > 0 AND d.close > 0 "
        f"AND d.low <= d.high + {tol} "
        f"AND d.open >= d.low - {tol} AND d.open <= d.high + {tol} "
        f"AND (d.close < d.low - {tol} OR d.close > d.high + {tol}))"
    )
    genuine_cond = (
        "(d.open IS NULL OR d.high IS NULL OR d.low IS NULL OR d.close IS NULL "
        "OR d.open <= 0 OR d.high <= 0 OR d.low <= 0 OR d.close <= 0 "
        f"OR d.low > d.high + {tol} OR d.open < d.low - {tol} OR d.open > d.high + {tol})"
    )
    rows = conn.execute(
        f"""
        SELECT COALESCE(SUM(CASE WHEN {invalid_cond} THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN {nominal_cond} THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN {genuine_cond} THEN 1 ELSE 0 END), 0)
        FROM daily_bars d
        WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ?
        """,
        [adjustment, policy_version],
    ).fetchall()
    if rows:
        summary["total_invalid_ohlc"] = int(rows[0][0] or 0)
        summary["nominal_close_outside_hl"] = int(rows[0][1] or 0)
        summary["genuine_invalid_ohlc"] = int(rows[0][2] or 0)

    df = conn.execute(
        f"""
        SELECT d.stock_code, {sm_cols}, d.trade_date, d.provider_used,
               d.open, d.high, d.low, d.close, d.volume, d.amount,
               CASE
                 WHEN d.open IS NULL OR d.high IS NULL OR d.low IS NULL OR d.close IS NULL THEN 'null_ohlc'
                 WHEN d.open <= 0 OR d.high <= 0 OR d.low <= 0 OR d.close <= 0 THEN 'non_positive_price'
                 WHEN d.low > d.high + {tol} THEN 'low_gt_high'
                 WHEN d.open < d.low - {tol} OR d.open > d.high + {tol} THEN 'open_outside_hl'
                 ELSE 'other_ohlc_anomaly'
               END AS issue_reason
        FROM daily_bars d
        {sm_join}
        WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ?
          AND {genuine_cond}
        ORDER BY d.trade_date DESC, d.stock_code
        LIMIT ?
        """,
        [adjustment, policy_version, int(sample_limit)],
    ).df()
    return summary, df


def _audit_cross_source_conflicts(
    conn: duckdb.DuckDBPyConnection,
    *,
    policy_version: str,
    adjustment: str,
    sample_limit: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    summary: dict[str, Any] = {
        "severe_counts": {},
        "zero_amount_pos_volume_by_lot": [],
    }
    cols = CSV_SCHEMAS["deep_audit_top_price_mismatches.csv"]
    if _table_exists(conn, "cross_source_audit"):
        has_sm = _table_exists(conn, "security_master")
        sm_join = "LEFT JOIN security_master sm ON a.stock_code = sm.stock_code" if has_sm else ""
        sm_cols = "sm.name AS stock_name, sm.instrument_type" if has_sm else "NULL AS stock_name, NULL AS instrument_type"
        cnt_rows = conn.execute(
            "SELECT conflict_type, COUNT(*) FROM cross_source_audit "
            "WHERE adjustment_type = ? AND conflict_type IN "
            "('price_mismatch', 'activity_conflict_zero_vs_positive', 'amount_conflict_zero_vs_positive') "
            "GROUP BY 1",
            [adjustment],
        ).fetchall()
        summary["severe_counts"] = {str(r[0]): int(r[1]) for r in cnt_rows}
        df = conn.execute(
            f"""
            SELECT a.stock_code, {sm_cols}, a.trade_date, a.conflict_type,
                   a.providers_present, a.provider_count, a.official_suspended,
                   a.close_min, a.close_max, a.close_rel_spread,
                   a.volume_min, a.volume_max, a.amount_min, a.amount_max,
                   a.amount_rel_spread, a.conflict_detail
            FROM cross_source_audit a
            {sm_join}
            WHERE a.adjustment_type = ?
              AND a.conflict_type IN (
                  'price_mismatch',
                  'activity_conflict_zero_vs_positive',
                  'amount_conflict_zero_vs_positive'
              )
            ORDER BY
              CASE WHEN a.conflict_type = 'price_mismatch' THEN 0 ELSE 1 END,
              COALESCE(a.close_rel_spread, -1.0) DESC,
              COALESCE(a.amount_max, -1.0) DESC,
              a.trade_date DESC
            LIMIT ?
            """,
            [adjustment, int(sample_limit)],
        ).df()
    else:
        df = pd.DataFrame(columns=cols)

    if _table_exists(conn, "daily_bars"):
        has_sm = _table_exists(conn, "security_master") and "board_lot" in _table_columns(conn, "security_master")
        if has_sm:
            lot_df = conn.execute(
                """
                SELECT CASE
                         WHEN sm.board_lot IS NULL OR sm.board_lot <= 0 THEN 'unknown_board_lot'
                         WHEN d.volume < sm.board_lot THEN 'lt_one_lot_odd_lot'
                         ELSE 'gte_one_lot'
                       END AS lot_bucket,
                       COUNT(*) AS rows,
                       COUNT(DISTINCT d.stock_code) AS securities
                FROM daily_bars d
                LEFT JOIN security_master sm ON d.stock_code = sm.stock_code
                WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ?
                  AND d.volume > 0 AND d.amount = 0
                GROUP BY 1 ORDER BY 2 DESC
                """,
                [adjustment, policy_version],
            ).df()
        else:
            lot_df = conn.execute(
                """
                SELECT 'all_no_board_lot_col' AS lot_bucket,
                       COUNT(*) AS rows,
                       COUNT(DISTINCT stock_code) AS securities
                FROM daily_bars
                WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ?
                  AND volume > 0 AND amount = 0
                """,
                [adjustment, policy_version],
            ).df()
        summary["zero_amount_pos_volume_by_lot"] = lot_df.to_dict(orient="records")

    return summary, df


def _audit_missing_sessions_and_fill_runs(
    conn: duckdb.DuckDBPyConnection,
    *,
    policy_version: str,
    adjustment: str,
    calendar: HKEXCalendar,
    sample_limit: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    tol = OHLC_PRICE_TOLERANCE
    summary: dict[str, Any] = {
        "ordinary_securities_in_canonical": 0,
        "total_missing_exchange_sessions": 0,
        "total_official_suspended_days": 0,
        "max_possible_fill_run_len": 0,
    }
    cols = CSV_SCHEMAS["deep_audit_missing_sessions_top.csv"]
    if not (_table_exists(conn, "daily_bars") and _table_exists(conn, "security_master")):
        return summary, pd.DataFrame(columns=cols)

    bounds = conn.execute(
        """
        SELECT MIN(d.trade_date), MAX(d.trade_date), COUNT(DISTINCT d.stock_code)
        FROM daily_bars d
        JOIN security_master sm ON d.stock_code = sm.stock_code
        WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ?
          AND sm.instrument_type IN ('ordinary', 'ordinary_candidate')
        """,
        [adjustment, policy_version],
    ).fetchall()
    if not bounds or bounds[0][0] is None or bounds[0][1] is None:
        return summary, pd.DataFrame(columns=cols)

    min_d = pd.Timestamp(bounds[0][0]).date()
    max_d = pd.Timestamp(bounds[0][1]).date()
    summary["ordinary_securities_in_canonical"] = int(bounds[0][2] or 0)
    sessions = calendar.sessions_in_range(min_d, max_d)
    if not sessions:
        return summary, pd.DataFrame(columns=cols)

    sess_df = pd.DataFrame(
        {"trade_date": sessions, "session_idx": list(range(len(sessions)))}
    )
    has_canon = _table_exists(conn, "canonical_daily_bars")
    susp_cte = (
        """
        susp AS (
            SELECT c.stock_code, c.trade_date
            FROM canonical_daily_bars c
            JOIN _audit_xhkg_sessions s ON c.trade_date = s.trade_date
            WHERE c.adjustment_type = ? AND c.policy_version = ?
              AND COALESCE(c.suspended, FALSE)
        )
        """
        if has_canon
        else "susp AS (SELECT CAST(NULL AS VARCHAR) AS stock_code, CAST(NULL AS DATE) AS trade_date WHERE FALSE)"
    )

    conn.register("_audit_xhkg_sessions", sess_df)
    try:
        base_cte = f"""
            WITH obs AS (
                SELECT d.stock_code, sm.name AS stock_name, sm.board, sm.instrument_type,
                       d.trade_date, d.close, d.volume, d.amount
                FROM daily_bars d
                JOIN security_master sm ON d.stock_code = sm.stock_code
                WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ?
                  AND sm.instrument_type IN ('ordinary', 'ordinary_candidate')
            ),
            sec_span AS (
                SELECT o.stock_code, ANY_VALUE(o.stock_name) AS stock_name,
                       ANY_VALUE(o.board) AS board, ANY_VALUE(o.instrument_type) AS instrument_type,
                       MIN(o.trade_date) AS first_date, MAX(o.trade_date) AS last_date,
                       MIN(s.session_idx) AS min_sess_idx, MAX(s.session_idx) AS max_sess_idx,
                       COUNT(DISTINCT o.trade_date) AS observed_sessions
                FROM obs o
                LEFT JOIN _audit_xhkg_sessions s ON o.trade_date = s.trade_date
                GROUP BY o.stock_code
            ),
            {susp_cte},
            susp_counts AS (
                SELECT su.stock_code, COUNT(DISTINCT su.trade_date) AS official_suspended_days
                FROM susp su
                JOIN sec_span sp ON su.stock_code = sp.stock_code
                  AND su.trade_date BETWEEN sp.first_date AND sp.last_date
                GROUP BY su.stock_code
            ),
            covered_union AS (
                SELECT o.stock_code, o.trade_date
                FROM obs o
                JOIN _audit_xhkg_sessions s ON o.trade_date = s.trade_date
                UNION
                SELECT su.stock_code, su.trade_date
                FROM susp su
                JOIN sec_span sp ON su.stock_code = sp.stock_code
                  AND su.trade_date BETWEEN sp.first_date AND sp.last_date
            ),
            covered_counts AS (
                SELECT stock_code, COUNT(*) AS covered_sessions
                FROM covered_union
                GROUP BY stock_code
            ),
            sec_gaps AS (
                SELECT sp.stock_code, sp.stock_name, sp.board, sp.instrument_type,
                       sp.first_date, sp.last_date, sp.observed_sessions,
                       CASE WHEN sp.min_sess_idx IS NOT NULL AND sp.max_sess_idx IS NOT NULL
                            THEN (sp.max_sess_idx - sp.min_sess_idx + 1)
                            ELSE 0
                       END AS expected_sessions,
                       COALESCE(sc.official_suspended_days, 0) AS official_suspended_days,
                       COALESCE(cc.covered_sessions, 0) AS covered_sessions
                FROM sec_span sp
                LEFT JOIN susp_counts sc ON sp.stock_code = sc.stock_code
                LEFT JOIN covered_counts cc ON sp.stock_code = cc.stock_code
            ),
            flagged AS (
                SELECT stock_code, trade_date,
                       CASE WHEN volume = 0 AND COALESCE(amount, 0) = 0
                                 AND LAG(close) OVER (PARTITION BY stock_code ORDER BY trade_date) IS NOT NULL
                                 AND ABS(close - LAG(close) OVER (PARTITION BY stock_code ORDER BY trade_date)) <= {tol}
                            THEN 1 ELSE 0 END AS is_fill
                FROM obs
            ),
            grouped AS (
                SELECT stock_code, trade_date, is_fill,
                       SUM(CASE WHEN is_fill = 0 THEN 1 ELSE 0 END)
                         OVER (PARTITION BY stock_code ORDER BY trade_date
                               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS grp
                FROM flagged
            ),
            fill_runs AS (
                SELECT stock_code, MAX(run_len) AS max_possible_fill_run_len
                FROM (
                    SELECT stock_code, grp, COUNT(*) AS run_len
                    FROM grouped
                    WHERE is_fill = 1
                    GROUP BY stock_code, grp
                ) t
                GROUP BY stock_code
            ),
            combined AS (
                SELECT g.stock_code, g.stock_name, g.board, g.instrument_type,
                       g.first_date, g.last_date, g.expected_sessions, g.observed_sessions,
                       g.official_suspended_days,
                       GREATEST(g.expected_sessions - g.covered_sessions, 0) AS missing_exchange_sessions,
                       COALESCE(fr.max_possible_fill_run_len, 0) AS max_possible_fill_run_len
                FROM sec_gaps g
                LEFT JOIN fill_runs fr ON g.stock_code = fr.stock_code
            )
        """
        params: list[Any] = [adjustment, policy_version]
        if has_canon:
            params.extend([adjustment, policy_version])

        agg = conn.execute(
            base_cte
            + """
            SELECT COALESCE(SUM(missing_exchange_sessions), 0),
                   COALESCE(SUM(official_suspended_days), 0),
                   COALESCE(MAX(max_possible_fill_run_len), 0)
            FROM combined
            """,
            params,
        ).fetchall()
        if agg:
            summary["total_missing_exchange_sessions"] = int(agg[0][0] or 0)
            summary["total_official_suspended_days"] = int(agg[0][1] or 0)
            summary["max_possible_fill_run_len"] = int(agg[0][2] or 0)

        df = conn.execute(
            base_cte
            + """
            SELECT stock_code, stock_name, board, instrument_type,
                   first_date, last_date, expected_sessions, observed_sessions,
                   official_suspended_days, missing_exchange_sessions, max_possible_fill_run_len
            FROM combined
            WHERE missing_exchange_sessions > 0 OR official_suspended_days > 0 OR max_possible_fill_run_len > 0
            ORDER BY missing_exchange_sessions DESC, max_possible_fill_run_len DESC, stock_code
            LIMIT ?
            """,
            [*params, int(sample_limit)],
        ).df()
        return summary, df
    finally:
        conn.unregister("_audit_xhkg_sessions")


def _audit_failed_or_missing_securities(
    conn: duckdb.DuckDBPyConnection,
    *,
    policy_version: str,
    adjustment: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    summary: dict[str, Any] = {
        "ordinary_total": 0,
        "ordinary_with_canonical_bars": 0,
        "ordinary_missing_canonical_bars": 0,
        "ingestion_failed_rows": 0,
        "ingestion_no_data_rows": 0,
    }
    cols = CSV_SCHEMAS["deep_audit_failed_or_missing_securities.csv"]
    if not _table_exists(conn, "security_master"):
        return summary, pd.DataFrame(columns=cols)

    summary["ordinary_total"] = int(
        _fetchall_one_scalar(
            conn,
            "SELECT COUNT(*) FROM security_master WHERE instrument_type IN ('ordinary', 'ordinary_candidate')",
        )
        or 0
    )

    has_db = _table_exists(conn, "daily_bars")
    canon_cte = (
        "canon_cnt AS ("
        "  SELECT stock_code, COUNT(*) AS canonical_rows "
        "  FROM daily_bars WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ? "
        "  GROUP BY stock_code"
        ")"
        if has_db
        else "canon_cnt AS (SELECT CAST(NULL AS VARCHAR) AS stock_code, 0 AS canonical_rows WHERE FALSE)"
    )
    canon_params = [adjustment, policy_version] if has_db else []

    if has_db:
        summary["ordinary_with_canonical_bars"] = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(DISTINCT d.stock_code) FROM daily_bars d "
                "JOIN security_master sm ON d.stock_code = sm.stock_code "
                "WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ? "
                "AND sm.instrument_type IN ('ordinary', 'ordinary_candidate')",
                [adjustment, policy_version],
            )
            or 0
        )
    summary["ordinary_missing_canonical_bars"] = max(
        0, summary["ordinary_total"] - summary["ordinary_with_canonical_bars"]
    )

    frames: list[pd.DataFrame] = []
    if _table_exists(conn, "ingestion_state"):
        failed_df = conn.execute(
            f"""
            WITH {canon_cte}
            SELECT sm.stock_code, sm.name AS stock_name, sm.board, sm.currency, sm.instrument_type,
                   CASE
                     WHEN i.status = 'no_data' THEN 'ingestion_no_data'
                     ELSE 'ingestion_failed_or_throttled'
                   END AS issue_category,
                   i.source, i.adjustment_type, i.status, i.rows, i.first_date, i.last_date,
                   COALESCE(c.canonical_rows, 0) AS canonical_rows,
                   i.last_error
            FROM ingestion_state i
            JOIN security_master sm ON i.stock_code = sm.stock_code
            LEFT JOIN canon_cnt c ON sm.stock_code = c.stock_code
            WHERE sm.instrument_type IN ('ordinary', 'ordinary_candidate')
              AND i.status IN ('failed', 'rate_limited', 'error', 'no_data')
            ORDER BY i.status, i.source, sm.stock_code
            """,
            canon_params,
        ).df()
        if not failed_df.empty:
            summary["ingestion_failed_rows"] = int((failed_df["issue_category"] == "ingestion_failed_or_throttled").sum())
            summary["ingestion_no_data_rows"] = int((failed_df["issue_category"] == "ingestion_no_data").sum())
            frames.append(failed_df)

    missing_canon_df = conn.execute(
        f"""
        WITH {canon_cte}
        SELECT sm.stock_code, sm.name AS stock_name, sm.board, sm.currency, sm.instrument_type,
               'missing_canonical_bars' AS issue_category,
               CAST(NULL AS VARCHAR) AS source,
               CAST(? AS VARCHAR) AS adjustment_type,
               'missing' AS status,
               CAST(0 AS BIGINT) AS rows,
               CAST(NULL AS DATE) AS first_date,
               CAST(NULL AS DATE) AS last_date,
               COALESCE(c.canonical_rows, 0) AS canonical_rows,
               CAST(NULL AS VARCHAR) AS last_error
        FROM security_master sm
        LEFT JOIN canon_cnt c ON sm.stock_code = c.stock_code
        WHERE sm.instrument_type IN ('ordinary', 'ordinary_candidate')
          AND COALESCE(c.canonical_rows, 0) = 0
        ORDER BY sm.stock_code
        """,
        [*canon_params, adjustment],
    ).df()
    if not missing_canon_df.empty:
        frames.append(missing_canon_df)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    return summary, combined


def _audit_corporate_actions_and_factors(
    conn: duckdb.DuckDBPyConnection,
    *,
    action_window_days: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "has_table": False,
        "tencent_breakdown": [],
        "sina_ordinary_coverage": 0,
        "ordinary_total": 0,
        "sina_anomalies": {},
        "sina_latest_qfq_not_one_sample": [],
        "tencent_vs_sina_split_check": {"tencent_splits": 0, "matched_in_sina": 0, "unmatched_sample": []},
    }
    if not _table_exists(conn, "corporate_action_events"):
        return out
    out["has_table"] = True

    if _table_exists(conn, "security_master"):
        out["ordinary_total"] = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(*) FROM security_master WHERE instrument_type IN ('ordinary', 'ordinary_candidate')",
            )
            or 0
        )

    tc_df = conn.execute(
        """
        SELECT action_type,
               CASE
                 WHEN action_type = 'bonus_or_rights' AND COALESCE(description, '') LIKE '%回购%'
                   THEN 'bonus_or_rights_buyback'
                 WHEN action_type = 'bonus_or_rights'
                   THEN 'bonus_or_rights_non_buyback'
                 ELSE action_type
               END AS sub_category,
               COUNT(*) AS events,
               COUNT(DISTINCT stock_code) AS securities
        FROM corporate_action_events
        WHERE provider_name = 'tencent_finance'
        GROUP BY 1, 2 ORDER BY 3 DESC
        """
    ).df()
    out["tencent_breakdown"] = tc_df.to_dict(orient="records")

    if _table_exists(conn, "security_master"):
        out["sina_ordinary_coverage"] = int(
            _fetchall_one_scalar(
                conn,
                "SELECT COUNT(DISTINCT e.stock_code) FROM corporate_action_events e "
                "JOIN security_master sm ON e.stock_code = sm.stock_code "
                "WHERE e.provider_name = 'sina_finance' "
                "AND sm.instrument_type IN ('ordinary', 'ordinary_candidate')",
            )
            or 0
        )

    anom_rows = conn.execute(
        """
        SELECT
          COALESCE(SUM(CASE WHEN raw_factor IS NOT NULL AND raw_factor <= 0 THEN 1 ELSE 0 END), 0) AS non_pos_raw_factor,
          COALESCE(SUM(CASE WHEN split_ratio IS NOT NULL AND split_ratio <= 0 THEN 1 ELSE 0 END), 0) AS non_pos_split_ratio,
          COALESCE(SUM(CASE WHEN split_ratio IS NOT NULL AND (split_ratio > 20 OR split_ratio < 0.05) THEN 1 ELSE 0 END), 0) AS extreme_split_ratio
        FROM corporate_action_events
        WHERE provider_name = 'sina_finance'
        """
    ).fetchall()
    qfq_not_one = conn.execute(
        """
        WITH ranked AS (
            SELECT stock_code, ex_date, raw_factor,
                   ROW_NUMBER() OVER (PARTITION BY stock_code ORDER BY ex_date DESC) AS rn
            FROM corporate_action_events
            WHERE provider_name = 'sina_finance' AND action_type = 'qfq_factor'
        )
        SELECT stock_code, ex_date, raw_factor
        FROM ranked
        WHERE rn = 1 AND raw_factor IS NOT NULL AND ABS(raw_factor - 1.0) > 1e-4
        ORDER BY ABS(raw_factor - 1.0) DESC
        """
    ).df()
    out["sina_anomalies"] = {
        "non_pos_raw_factor": int(anom_rows[0][0] or 0) if anom_rows else 0,
        "non_pos_split_ratio": int(anom_rows[0][1] or 0) if anom_rows else 0,
        "extreme_split_ratio": int(anom_rows[0][2] or 0) if anom_rows else 0,
        "latest_qfq_not_one_securities": int(len(qfq_not_one)),
    }
    out["sina_latest_qfq_not_one_sample"] = qfq_not_one.head(10).to_dict(orient="records")

    w = int(action_window_days)
    tc_splits = conn.execute(
        f"""
        SELECT t.stock_code, t.ex_date, t.action_type, t.split_ratio, t.description,
               EXISTS (
                 SELECT 1 FROM corporate_action_events s
                 WHERE s.provider_name = 'sina_finance'
                   AND s.stock_code = t.stock_code
                   AND s.ex_date BETWEEN t.ex_date - INTERVAL {w} DAY AND t.ex_date + INTERVAL {w} DAY
                   AND s.split_ratio IS NOT NULL AND ABS(s.split_ratio - 1.0) > 0.01
               ) AS matched_in_sina
        FROM corporate_action_events t
        WHERE t.provider_name = 'tencent_finance'
          AND t.action_type IN ('consolidation', 'split')
        ORDER BY t.ex_date DESC, t.stock_code
        """
    ).df()
    if not tc_splits.empty:
        matched_n = int(tc_splits["matched_in_sina"].sum())
        unmatched = tc_splits[~tc_splits["matched_in_sina"]].head(10)
        out["tencent_vs_sina_split_check"] = {
            "tencent_splits": int(len(tc_splits)),
            "matched_in_sina": matched_n,
            "unmatched_count": int(len(tc_splits) - matched_n),
            "unmatched_sample": unmatched[
                ["stock_code", "ex_date", "action_type", "split_ratio", "description"]
            ].to_dict(orient="records"),
        }
    return out


def _build_spotcheck_sample(
    conn: duckdb.DuckDBPyConnection,
    *,
    policy_version: str,
    adjustment: str,
    top_conflicts: pd.DataFrame,
    unmatched_jumps: pd.DataFrame,
    genuine_invalid: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if not top_conflicts.empty:
        pm = top_conflicts[top_conflicts["conflict_type"] == "price_mismatch"].head(20)
        for r in pm.to_dict(orient="records"):
            rows.append(
                {
                    "sample_bucket": "top_price_mismatch",
                    "stock_code": r.get("stock_code"),
                    "stock_name": r.get("stock_name"),
                    "instrument_type": r.get("instrument_type"),
                    "trade_date": r.get("trade_date"),
                    "provider_info": r.get("providers_present"),
                    "metric_name": "close_rel_spread",
                    "metric_value": r.get("close_rel_spread"),
                    "open": None,
                    "high": r.get("close_max"),
                    "low": r.get("close_min"),
                    "close": r.get("close_max"),
                    "volume": r.get("volume_max"),
                    "amount": r.get("amount_max"),
                    "detail": r.get("conflict_detail"),
                }
            )

    if not unmatched_jumps.empty:
        for r in unmatched_jumps.head(20).to_dict(orient="records"):
            rows.append(
                {
                    "sample_bucket": "top_unmatched_jump",
                    "stock_code": r.get("stock_code"),
                    "stock_name": r.get("stock_name"),
                    "instrument_type": r.get("instrument_type"),
                    "trade_date": r.get("trade_date"),
                    "provider_info": r.get("provider_used"),
                    "metric_name": "return_1d",
                    "metric_value": r.get("return_1d"),
                    "open": None,
                    "high": None,
                    "low": None,
                    "close": r.get("close"),
                    "volume": r.get("volume"),
                    "amount": r.get("amount"),
                    "detail": f"prev_date={r.get('prev_trade_date')}, prev_close={r.get('prev_close')}, buybacks={r.get('nearby_buyback_count')}",
                }
            )

    if not genuine_invalid.empty:
        for r in genuine_invalid.head(10).to_dict(orient="records"):
            rows.append(
                {
                    "sample_bucket": "top_invalid_ohlc",
                    "stock_code": r.get("stock_code"),
                    "stock_name": r.get("stock_name"),
                    "instrument_type": r.get("instrument_type"),
                    "trade_date": r.get("trade_date"),
                    "provider_info": r.get("provider_used"),
                    "metric_name": "issue_reason",
                    "metric_value": r.get("issue_reason"),
                    "open": r.get("open"),
                    "high": r.get("high"),
                    "low": r.get("low"),
                    "close": r.get("close"),
                    "volume": r.get("volume"),
                    "amount": r.get("amount"),
                    "detail": r.get("issue_reason"),
                }
            )

    if _table_exists(conn, "daily_bars") and _table_exists(conn, "security_master"):
        sec_rows = conn.execute(
            """
            SELECT DISTINCT d.stock_code
            FROM daily_bars d
            JOIN security_master sm ON d.stock_code = sm.stock_code
            WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ?
              AND sm.instrument_type IN ('ordinary', 'ordinary_candidate')
            ORDER BY d.stock_code
            """,
            [adjustment, policy_version],
        ).fetchall()
        codes = [str(r[0]) for r in sec_rows]
        if codes:
            rng = random.Random(20261222)
            chosen = sorted(rng.sample(codes, k=min(20, len(codes))))
            placeholders = ", ".join("?" for _ in chosen)
            latest_df = conn.execute(
                f"""
                WITH ranked AS (
                    SELECT d.stock_code, sm.name AS stock_name, sm.instrument_type,
                           d.trade_date, d.provider_used, d.open, d.high, d.low, d.close,
                           d.volume, d.amount,
                           ROW_NUMBER() OVER (PARTITION BY d.stock_code ORDER BY d.trade_date DESC) AS rn
                    FROM daily_bars d
                    JOIN security_master sm ON d.stock_code = sm.stock_code
                    WHERE d.source = 'canonical' AND d.adjustment_type = ? AND d.policy_version = ?
                      AND d.stock_code IN ({placeholders})
                )
                SELECT * FROM ranked WHERE rn = 1 ORDER BY stock_code
                """,
                [adjustment, policy_version, *chosen],
            ).df()
            for r in latest_df.to_dict(orient="records"):
                rows.append(
                    {
                        "sample_bucket": "random_ordinary_latest",
                        "stock_code": r.get("stock_code"),
                        "stock_name": r.get("stock_name"),
                        "instrument_type": r.get("instrument_type"),
                        "trade_date": r.get("trade_date"),
                        "provider_info": r.get("provider_used"),
                        "metric_name": "latest_close",
                        "metric_value": r.get("close"),
                        "open": r.get("open"),
                        "high": r.get("high"),
                        "low": r.get("low"),
                        "close": r.get("close"),
                        "volume": r.get("volume"),
                        "amount": r.get("amount"),
                        "detail": "seed=20261222",
                    }
                )

    cols = CSV_SCHEMAS["deep_audit_external_spotcheck_sample.csv"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if pd.isna(obj):
        return None
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def run_deep_audit(
    *,
    db_path: Path,
    raw_dir: Path,
    out_dir: Path,
    policy_version: str = "policy_v1",
    adjustment: str = "raw",
    min_window_coverage: float = 1.0,
    jump_up: float = 0.50,
    jump_down: float = -0.35,
    action_window_days: int = 5,
    sample_limit: int = 200,
    skip_sha256: bool = False,
) -> dict[str, Any]:
    """执行只读离线深度审计，产出 Markdown、JSON 及 6 份 CSV。"""
    if action_window_days < 0:
        raise ValueError("action_window_days must be >= 0")
    db_path = Path(db_path)
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB 文件不存在: {db_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    calendar = HKEXCalendar()
    generated_at = datetime.now(timezone.utc).isoformat()

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        table_counts: dict[str, int] = {}
        for (tbl,) in conn.execute("SHOW TABLES").fetchall():
            table_counts[str(tbl)] = int(_fetchall_one_scalar(conn, f'SELECT COUNT(*) FROM "{tbl}"') or 0)

        invariants, inv_meta = _compute_invariants(
            conn,
            policy_version=policy_version,
            adjustment=adjustment,
            min_window_coverage=min_window_coverage,
            calendar=calendar,
            raw_dir=raw_dir,
            skip_sha256=skip_sha256,
        )
        universe = _audit_universe_and_exclusions(conn, adjustment=adjustment)
        jump_summary, jump_df = _audit_unmatched_price_jumps(
            conn,
            policy_version=policy_version,
            adjustment=adjustment,
            jump_up=jump_up,
            jump_down=jump_down,
            action_window_days=action_window_days,
            sample_limit=sample_limit,
        )
        ohlc_summary, ohlc_df = _audit_genuine_invalid_ohlc(
            conn,
            policy_version=policy_version,
            adjustment=adjustment,
            sample_limit=sample_limit,
        )
        conflict_summary, conflict_df = _audit_cross_source_conflicts(
            conn,
            policy_version=policy_version,
            adjustment=adjustment,
            sample_limit=sample_limit,
        )
        gap_summary, gap_df = _audit_missing_sessions_and_fill_runs(
            conn,
            policy_version=policy_version,
            adjustment=adjustment,
            calendar=calendar,
            sample_limit=sample_limit,
        )
        completeness_summary, completeness_df = _audit_failed_or_missing_securities(
            conn,
            policy_version=policy_version,
            adjustment=adjustment,
        )
        ca_summary = _audit_corporate_actions_and_factors(
            conn,
            action_window_days=action_window_days,
        )
        spotcheck_df = _build_spotcheck_sample(
            conn,
            policy_version=policy_version,
            adjustment=adjustment,
            top_conflicts=conflict_df,
            unmatched_jumps=jump_df,
            genuine_invalid=ohlc_df,
        )
    finally:
        conn.close()

    csv_counts: dict[str, int] = {}
    csv_map = {
        "deep_audit_unmatched_price_jumps.csv": jump_df,
        "deep_audit_genuine_invalid_ohlc.csv": ohlc_df,
        "deep_audit_top_price_mismatches.csv": conflict_df,
        "deep_audit_missing_sessions_top.csv": gap_df,
        "deep_audit_failed_or_missing_securities.csv": completeness_df,
        "deep_audit_external_spotcheck_sample.csv": spotcheck_df,
    }
    for fname, frame in csv_map.items():
        csv_counts[fname] = _write_csv(out_dir / fname, frame, CSV_SCHEMAS[fname])

    hard_failures = sum(1 for item in invariants if item["status"] == "FAIL")
    summary: dict[str, Any] = {
        "generated_at_utc": generated_at,
        "db_path": str(db_path),
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "policy_version": policy_version,
        "adjustment": adjustment,
        "min_window_coverage": float(min_window_coverage),
        "hard_failures": hard_failures,
        "exit_code": 0 if hard_failures == 0 else 1,
        "table_counts": table_counts,
        "invariants": invariants,
        "invariant_meta": inv_meta,
        "jump_summary": jump_summary,
        "ohlc_summary": ohlc_summary,
        "conflict_summary": conflict_summary,
        "gap_summary": gap_summary,
        "completeness_summary": completeness_summary,
        "corporate_actions_summary": ca_summary,
        "csv_row_counts": csv_counts,
        "evidence_boundaries": [
            "全库研究数据仍为未复权 raw 口径，且存在幸存者偏差（不含已退市历史标的）。",
            "Yahoo Finance 在云端/常规环境下受 429 限制，实盘交叉覆盖可能不完整。",
            "HKEX 官方报价单归档仅覆盖实际抓取窗口（非 2020–2026 全历史）。",
            "雪球 08218 冲突证据尚未完成程序化三源闭环对齐。",
        ],
    }

    json_path = out_dir / "deep_audit_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")

    # 生成中文 Markdown 摘要
    inv_df = pd.DataFrame(
        [
            {"#": i["id"], "检查项": i["name"], "状态": i["status"], "异常数": i["bad_count"], "说明": i["detail"]}
            for i in invariants
        ]
    )
    tc_df = pd.DataFrame(ca_summary["tencent_breakdown"]) if ca_summary["tencent_breakdown"] else pd.DataFrame()
    lot_df = (
        pd.DataFrame(conflict_summary["zero_amount_pos_volume_by_lot"])
        if conflict_summary["zero_amount_pos_volume_by_lot"]
        else pd.DataFrame()
    )
    md_lines = [
        "# hk-quant 离线数据只读深度审计报告",
        "",
        f"- **生成时间 (UTC)**：`{generated_at}`",
        f"- **数据库**：`{db_path}`（严格只读打开，未执行任何写入）",
        f"- **归档目录**：`{raw_dir}`",
        f"- **口径**：`adjustment={adjustment}` | `policy_version={policy_version}` | `min_window_coverage={min_window_coverage:.2f}`",
        f"- **结论**：**{'全部硬不变量通过' if hard_failures == 0 else f'发现 {hard_failures} 项硬不变量失败'}**（`exit_code={summary['exit_code']}`）",
        "",
        "## 1. 11 项硬不变量校验",
        "",
        _format_df_md(inv_df, max_rows=20),
        "",
        "## 2. 宇宙构成与排除画像",
        "",
        "### 2.1 `security_master` 按 `instrument_type` 分布",
        "",
        _format_df_md(universe["universe_by_type"], max_rows=20),
        "",
        "### 2.2 `cross_source_audit` 冲突分类分布",
        "",
        _format_df_md(universe["conflict_distribution"], max_rows=30),
        "",
        "### 2.3 非 HKD 币种与来源分布（Top 20）",
        "",
        _format_df_md(universe["non_hkd_distribution"], max_rows=20),
        "",
        "### 2.4 非交易日 `non_session_date` 样例（Top 20）",
        "",
        _format_df_md(universe["non_session_top20"], max_rows=20),
        "",
        "## 3. 普通股未匹配极端跳空",
        "",
        f"- 阈值：涨 `>= {jump_up:.0%}` 或 跌 `<= {jump_down:.0%}`，公司行动匹配窗口 `±{action_window_days}` 自然日（排除 Tencent `回购`）。",
        f"- 极端跳空总数：`{jump_summary['total_extreme_jumps']:,}` | 已匹配真实公司行动：`{jump_summary['matched_action_jumps']:,}` | **未匹配**：`{jump_summary['unmatched_jumps']:,}`",
        "",
        "## 4. 真正非名义异常 OHLC",
        "",
        f"- 容差：`OHLC_PRICE_TOLERANCE = {inv_meta['ohlc_tolerance']}`",
        f"- 传统 OHLC 告警总数：`{ohlc_summary['total_invalid_ohlc']:,}` | 合法名义收盘价越界：`{ohlc_summary['nominal_close_outside_hl']:,}` | **真正非名义异常**：`{ohlc_summary['genuine_invalid_ohlc']:,}`",
        "",
        "## 5. 严重跨源冲突与零成交额拆解",
        "",
        f"- 严重冲突计数：`{json.dumps(conflict_summary['severe_counts'], ensure_ascii=False)}`",
        "",
        "### `volume > 0 AND amount = 0` 按每手股数拆解",
        "",
        _format_df_md(lot_df, max_rows=10),
        "",
        "## 6. 缺失 XHKG 交易日、停牌与最长连续疑似填充",
        "",
        f"- 涉及普通股数：`{gap_summary['ordinary_securities_in_canonical']:,}`",
        f"- `missing_exchange_sessions` 合计：`{gap_summary['total_missing_exchange_sessions']:,}`",
        f"- 官方停牌天数合计：`{gap_summary['total_official_suspended_days']:,}`",
        f"- 真实最长连续 `possible_price_fill` 天数：`{gap_summary['max_possible_fill_run_len']:,}`",
        "",
        "## 7. 普通股采集完整度与失败/缺失标的",
        "",
        f"- 普通股总数：`{completeness_summary['ordinary_total']:,}` | 已有 canonical 行情：`{completeness_summary['ordinary_with_canonical_bars']:,}` | 缺失 canonical 行情：`{completeness_summary['ordinary_missing_canonical_bars']:,}`",
        f"- `ingestion_state` 失败/限流记录：`{completeness_summary['ingestion_failed_rows']:,}` | `no_data` 记录：`{completeness_summary['ingestion_no_data_rows']:,}`",
        "",
        "## 8. 公司行动与 Sina 因子健康检查",
        "",
        f"- Sina 覆盖普通股数：`{ca_summary['sina_ordinary_coverage']:,} / {ca_summary['ordinary_total']:,}`",
        f"- Sina 异常计数：`{json.dumps(ca_summary['sina_anomalies'], ensure_ascii=False)}`",
        f"- Tencent 拆合股 vs Sina `±{action_window_days}` 天核对：总数 `{ca_summary['tencent_vs_sina_split_check']['tencent_splits']}` / 匹配 `{ca_summary['tencent_vs_sina_split_check']['matched_in_sina']}`",
        "",
        _format_df_md(tc_df, max_rows=20),
        "",
        "## 9. 产出文件与外审回传说明",
        "",
        "建议把本目录内的 Markdown 摘要、JSON 与 CSV 一并回传给外部审计或协作者复核（无需上传数 GB 的 DuckDB）：",
        "",
        "| 文件名 | 行数 | 用途 |",
        "| --- | --- | --- |",
        "| `offline_deep_audit.md` | - | 中文可读审计摘要 |",
        "| `deep_audit_summary.json` | - | 结构化指标与 11 项硬不变量结果 |",
    ]
    for fname, cnt in csv_counts.items():
        md_lines.append(f"| `{fname}` | {cnt:,} | 审计明细表 |")

    md_lines.extend(["", "## 10. 证据边界说明", ""])
    for note in summary["evidence_boundaries"]:
        md_lines.append(f"- {note}")
    md_lines.append("")

    md_path = out_dir / "offline_deep_audit.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    summary["report_md"] = str(md_path)
    summary["summary_json"] = str(json_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="hk-quant 只读离线深度审计脚本")
    parser.add_argument("--config", default=None, help="YAML 配置文件路径")
    parser.add_argument("--db", default=None, help="DuckDB 路径（默认读取配置）")
    parser.add_argument("--raw-dir", default=None, help="原始归档目录（默认读取配置）")
    parser.add_argument("--out-dir", default=None, help="输出目录（默认 <reports_dir>/offline_deep_audit_latest）")
    parser.add_argument("--policy-version", default="policy_v1", help="canonical policy_version")
    parser.add_argument("--adjustment", default=None, help="复权口径（默认 settings.adjustment 或 raw）")
    parser.add_argument("--jump-up", type=float, default=0.50, help="极端上涨跳空阈值（默认 0.50）")
    parser.add_argument("--jump-down", type=float, default=-0.35, help="极端下跌跳空阈值（默认 -0.35）")
    parser.add_argument("--action-window-days", type=int, default=5, help="公司行动匹配窗口自然日数（默认 5）")
    parser.add_argument("--sample-limit", type=int, default=200, help="各异常明细 CSV 最大行数（默认 200）")
    parser.add_argument("--skip-sha256", action="store_true", help="跳过 HKEX .htm 分块 SHA-256 重算")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    db_path = Path(args.db) if args.db else settings.db_path
    raw_dir = Path(args.raw_dir) if args.raw_dir else settings.raw_dir
    out_dir = Path(args.out_dir) if args.out_dir else (settings.reports_dir / "offline_deep_audit_latest")
    adjustment = args.adjustment or settings.adjustment or "raw"

    summary = run_deep_audit(
        db_path=db_path,
        raw_dir=raw_dir,
        out_dir=out_dir,
        policy_version=args.policy_version,
        adjustment=adjustment,
        min_window_coverage=settings.min_window_coverage,
        jump_up=args.jump_up,
        jump_down=args.jump_down,
        action_window_days=args.action_window_days,
        sample_limit=args.sample_limit,
        skip_sha256=args.skip_sha256,
    )
    print(f"深度审计报告已生成: {summary['report_md']}")
    print(f"结构化汇总已生成: {summary['summary_json']}")
    for item in summary["invariants"]:
        print(f"  [{item['status']}] #{item['id']:02d} {item['name']} (bad={item['bad_count']}) {item['detail']}")
    print(f"结论: hard_failures={summary['hard_failures']}, exit_code={summary['exit_code']}")
    return int(summary["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
