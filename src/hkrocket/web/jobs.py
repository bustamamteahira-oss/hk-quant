from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from ..config import hong_kong_today

LOG = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HORIZONS_RE = re.compile(r"^\d{1,3}(,\d{1,3}){0,5}$")
_TARGETS_RE = re.compile(r"^\d+(\.\d+)?(,\d+(\.\d+)?){0,11}$")
_NUM_SPLIT_RE = re.compile(r"(\d+)")

ALLOWED_POLICIES = frozenset({"policy_v2", "policy_v1"})
ALLOWED_SOURCES = frozenset({"tencent", "sina", "auto", "yahoo", "eastmoney", "tickflow"})
ALLOWED_ML_BACKENDS = frozenset({"all", "ensemble", "auto", "lightgbm", "sklearn", "numpy_linear"})
DB_WRITE_ACTIONS = frozenset({
    "daily_sync_and_scan",
    "export_bundle",
    "backfill_bars",
    "sync_universe",
    "sync_factors",
    "sync_hkex_quotations",
})
ALLOWED_RULES = frozenset({
    "TOUCH_10D_P15_VR5_P3",
    "TOUCH_15D_P15_VR4_P4",
    "TOUCH_15D_P30_VR5_P4",
    "A_VAS_VR20_AMT",
    "B_VAS_VR20_AR20_AMT",
    "C_PVB_20D",
    "D_A2I_RNG30_P2",
    "E_SURGE_SCORE_TOP20",
    "F_PVB_40D_CLEAN",
    "F_CALM_POOL",
    "G_HYBRID_FRESH_IGNITION",
    "G_DUAL_RV6_H30_P50_S20",
    "H_SURGE_SCORE_V2_TOP20",
    "I_IGNITION_RANK_TOP5",
    "J_IGNITION_RANK_TOP10",
    "MC_2M_BRK10_P4_H30_P50_S20",
})

ACTION_LABELS = {
    "daily_sync_and_scan": "一键每日同步 + 对账复权 + 导出 + 扫描与台账",
    "daily_scan_only": "秒级收盘扫描 + 更新纸面跟踪台账",
    "paper_track_backfill": "回放预热纸面跟踪台账",
    "run_surge_study": "运行 Phase 2A-5 全量研究 / 训练评估",
    "run_monte_carlo": "蒙特卡洛 10 万组参数挖掘（反过拟合 3 段净化）",
    "run_touch_study": "短中线暴涨触达概率挖掘（x天内曾涨+y%）",
    "run_pullback_study": "回踩确认 vs T+1 追高对比研究 (v2.4)",
    "run_ml_alpha": "AI 多头暴涨预测 + 无封顶移动止盈研究",
    "export_bundle": "重建 tr_verified 并导出 Parquet 数据包",
    "backfill_bars": "历史日 K 回补",
    "sync_universe": "刷新 HKEX 当前证券清单",
    "sync_factors": "同步 Sina 复权因子 (qfq/hfq)",
    "sync_hkex_quotations": "同步 HKEX 每日报价单 HTML",
}


def natural_sort_key(name: str) -> tuple[Any, ...]:
    parts = _NUM_SPLIT_RE.split(str(name))
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts if p)


def validate_safe_name(value: object, *, label: str) -> str:
    s = str(value or "").strip()
    if not s or s in (".", "..") or not _SAFE_NAME_RE.match(s):
        raise ValueError(f"Invalid {label}: {value!r} (only letters, digits, '_', '-' allowed)")
    return s


def validate_iso_date(value: object, *, label: str) -> str:
    s = str(value or "").strip()
    if not _DATE_RE.match(s):
        raise ValueError(f"Invalid {label}: expected YYYY-MM-DD, got {value!r}")
    date.fromisoformat(s)
    return s


def _validate_int(value: object, *, label: str, lo: int, hi: int, default: int) -> int:
    if value is None or str(value).strip() == "":
        return default
    try:
        iv = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for {label}: {value!r}") from exc
    if not (lo <= iv <= hi):
        raise ValueError(f"{label} must be in [{lo}, {hi}], got {iv}")
    return iv


def _validate_float(value: object, *, label: str, lo: float, hi: float, default: float) -> float:
    if value is None or str(value).strip() == "":
        return default
    try:
        fv = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float for {label}: {value!r}") from exc
    if not (lo <= fv <= hi):
        raise ValueError(f"{label} must be in [{lo}, {hi}], got {fv}")
    return fv


def _resolve_child_dir(root: Path, name: str, *, label: str) -> Path:
    safe = validate_safe_name(name, label=label)
    root_resolved = root.resolve()
    target = (root_resolved / safe).resolve()
    if target.parent != root_resolved:
        raise ValueError(f"Unsafe {label}: escapes {root_resolved}")
    return target


def _new_unique_dated_name(parent: Path, base: str) -> str:
    if not (parent / base).exists():
        return base
    idx = 2
    while (parent / f"{base}_{idx}").exists():
        idx += 1
    return f"{base}_{idx}"


def _new_dated_dataset_version(repo_root: Path) -> str:
    bundle_root = repo_root / "dist" / "hk_market_data"
    return _new_unique_dated_name(bundle_root, f"v{hong_kong_today().strftime('%Y%m%d')}_p2")


def _new_dated_study_dir(repo_root: Path) -> str:
    return _new_unique_dated_name(repo_root / "reports", f"phase2a5_surge_study_{hong_kong_today().strftime('%Y%m%d')}")


def _new_dated_mc_dir(repo_root: Path) -> str:
    return _new_unique_dated_name(repo_root / "reports", f"monte_carlo_{hong_kong_today().strftime('%Y%m%d')}")


def _new_dated_touch_dir(repo_root: Path) -> str:
    return _new_unique_dated_name(repo_root / "reports", f"touch_study_{hong_kong_today().strftime('%Y%m%d')}")


def _new_dated_pullback_dir(repo_root: Path) -> str:
    return _new_unique_dated_name(repo_root / "reports", f"pullback_study_{hong_kong_today().strftime('%Y%m%d')}")


def _new_dated_ml_dir(repo_root: Path) -> str:
    return _new_unique_dated_name(repo_root / "reports", f"ml_alpha_{hong_kong_today().strftime('%Y%m%d')}")


def _default_dataset_version(repo_root: Path) -> str:
    bundle_root = repo_root / "dist" / "hk_market_data"
    if bundle_root.exists():
        candidates = sorted(
            [p.name for p in bundle_root.iterdir() if p.is_dir() and (p / "manifest.json").exists()],
            key=natural_sort_key,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return _new_dated_dataset_version(repo_root)


def build_action_steps(
    action: str,
    params: dict[str, Any] | None,
    *,
    repo_root: Path,
    python_exe: str | None = None,
    config_path: Path | None = None,
) -> list[tuple[str, list[str]]]:
    """Build strictly allowlisted argv steps for a web-triggered pipeline action.

    Never invokes a shell and rejects any path traversal or out-of-range parameters.
    """
    if action not in ACTION_LABELS:
        raise ValueError(f"Unsupported action: {action!r}. Allowed: {sorted(ACTION_LABELS)}")

    p = params or {}
    py = python_exe or sys.executable
    base = [py, "-m", "hkrocket.cli"]
    if config_path is not None:
        base.extend(["--config", str(config_path)])

    policy = str(p.get("policy_version") or "policy_v2").strip()
    if policy not in ALLOWED_POLICIES:
        raise ValueError(f"Invalid policy_version: {policy!r}")

    bundle_root = repo_root / "dist" / "hk_market_data"
    reports_root = repo_root / "reports"
    is_write_bundle_action = action in ("export_bundle", "daily_sync_and_scan")
    raw_ds_ver = str(p.get("dataset_version") or "").strip()
    if raw_ds_ver:
        ds_ver = validate_safe_name(raw_ds_ver, label="dataset_version")
    elif is_write_bundle_action:
        ds_ver = _new_dated_dataset_version(repo_root)
    else:
        ds_ver = _default_dataset_version(repo_root)
    bundle_dir = _resolve_child_dir(bundle_root, ds_ver, label="dataset_version")
    allow_overwrite = bool(p.get("overwrite", False))
    if is_write_bundle_action and bundle_dir.exists() and not allow_overwrite:
        raise ValueError(
            f"Bundle version already exists: {ds_ver}. Leave blank to auto-create a new dated version or set overwrite=true."
        )
    monitor_dir = _resolve_child_dir(reports_root, str(p.get("monitor_dir") or "daily_monitor"), label="monitor_dir")
    ledger_path = monitor_dir / "paper_track_ledger.csv"

    def _cmd(*args: str) -> list[str]:
        return [*base, *args]

    if action == "sync_universe":
        return [("刷新 HKEX 当前证券清单", _cmd("sync-universe"))]

    if action == "sync_factors":
        lim_raw = p.get("limit")
        args = ["sync-factors"]
        if lim_raw not in (None, ""):
            args.extend(["--limit", str(_validate_int(lim_raw, label="limit", lo=1, hi=5000, default=10))])
        return [("同步 Sina 复权因子 (qfq/hfq)", _cmd(*args))]

    if action == "sync_hkex_quotations":
        today = hong_kong_today()
        start_s = str(p.get("start") or (today - timedelta(days=7)).isoformat())
        start_v = validate_iso_date(start_s, label="start")
        end_s = str(p.get("end") or today.isoformat())
        end_v = validate_iso_date(end_s, label="end")
        args = ["sync-hkex-quotations", "--start", start_v, "--end", end_v]
        return [(f"同步 HKEX 每日报价单 ({start_v} ~ {end_v})", _cmd(*args))]

    if action == "backfill_bars":
        source = str(p.get("source") or "tencent").strip().lower()
        if source not in ALLOWED_SOURCES:
            raise ValueError(f"Invalid source: {source!r}")
        start_v = validate_iso_date(p.get("start") or "2020-01-01", label="start")
        args = ["backfill-bars", "--source", source, "--start", start_v]
        if p.get("end"):
            args.extend(["--end", validate_iso_date(p.get("end"), label="end")])
        if p.get("limit") not in (None, ""):
            args.extend(["--limit", str(_validate_int(p.get("limit"), label="limit", lo=1, hi=5000, default=10))])
        return [(f"回补 {source} 历史日 K ({start_v})", _cmd(*args))]

    if action == "export_bundle":
        steps: list[tuple[str, list[str]]] = []
        refresh_tr = bool(p.get("refresh_tr", True))
        if refresh_tr:
            steps.append((
                f"重建 tr_verified ({policy})",
                _cmd("build-adjusted-bars", "--policy-version", policy, "--ordinary-only"),
            ))
        exp_args = [
            "export-data-product",
            "--output-dir", str(bundle_root),
            "--version", ds_ver,
            "--policy-version", policy,
        ]
        if allow_overwrite:
            exp_args.append("--overwrite")
        steps.append((f"导出数据包 {ds_ver}", _cmd(*exp_args)))
        return steps

    if action == "daily_scan_only":
        if not (bundle_dir / "manifest.json").exists():
            raise ValueError(f"Bundle not found: {ds_ver} (missing manifest.json)")
        args = [
            "daily-scan",
            "--bundle", str(bundle_dir),
            "--output-dir", str(monitor_dir),
            "--ledger", str(ledger_path),
            "--update-ledger",
            "--profit-take", str(_validate_float(p.get("profit_take"), label="profit_take", lo=0.01, hi=5.0, default=0.30)),
            "--stop-loss", str(_validate_float(p.get("stop_loss"), label="stop_loss", lo=-0.95, hi=-0.01, default=-0.15)),
            "--horizon", str(_validate_int(p.get("horizon"), label="horizon", lo=1, hi=120, default=20)),
        ]
        if p.get("as_of"):
            args.extend(["--as-of", validate_iso_date(p.get("as_of"), label="as_of")])
        if p.get("rules"):
            raw_rules = [x.strip() for x in str(p.get("rules")).split(",") if x.strip()]
            bad = [x for x in raw_rules if x not in ALLOWED_RULES]
            if bad or not raw_rules:
                raise ValueError(f"Invalid rules: {bad}")
            args.extend(["--rules", ",".join(raw_rules)])
        return [(f"秒级收盘扫描 ({ds_ver}) 并更新台账", _cmd(*args))]

    if action == "paper_track_backfill":
        if not (bundle_dir / "manifest.json").exists():
            raise ValueError(f"Bundle not found: {ds_ver} (missing manifest.json)")
        n_sess = _validate_int(p.get("backfill_sessions"), label="backfill_sessions", lo=1, hi=1000, default=120)
        args = [
            "paper-track",
            "--bundle", str(bundle_dir),
            "--ledger", str(ledger_path),
            "--backfill-sessions", str(n_sess),
            "--profit-take", str(_validate_float(p.get("profit_take"), label="profit_take", lo=0.01, hi=5.0, default=0.30)),
            "--stop-loss", str(_validate_float(p.get("stop_loss"), label="stop_loss", lo=-0.95, hi=-0.01, default=-0.15)),
            "--horizon", str(_validate_int(p.get("horizon"), label="horizon", lo=1, hi=120, default=20)),
        ]
        if p.get("as_of"):
            args.extend(["--as-of", validate_iso_date(p.get("as_of"), label="as_of")])
        return [(f"回放预热最近 {n_sess} 个交易日到台账", _cmd(*args))]

    if action == "run_surge_study":
        if not (bundle_dir / "manifest.json").exists():
            raise ValueError(f"Bundle not found: {ds_ver} (missing manifest.json)")
        raw_out = str(p.get("output_dir") or "").strip()
        out_name = validate_safe_name(raw_out, label="output_dir") if raw_out else _new_dated_study_dir(repo_root)
        out_dir = _resolve_child_dir(reports_root, out_name, label="output_dir")
        horizons = str(p.get("horizons") or "10,20,30").strip()
        if not _HORIZONS_RE.match(horizons):
            raise ValueError(f"Invalid horizons: {horizons!r}")
        p_h = _validate_int(p.get("primary_horizon"), label="primary_horizon", lo=1, hi=120, default=20)
        pt = _validate_float(p.get("profit_take"), label="profit_take", lo=0.01, hi=5.0, default=0.30)
        sl = _validate_float(p.get("stop_loss"), label="stop_loss", lo=-0.95, hi=-0.01, default=-0.15)
        cd = _validate_int(p.get("cooldown"), label="cooldown", lo=1, hi=60, default=10)
        n_splits = _validate_int(p.get("n_splits"), label="n_splits", lo=1, hi=10, default=4)
        args = [
            "surge-study",
            "--bundle", str(bundle_dir),
            "--output-dir", str(out_dir),
            "--horizons", horizons,
            "--primary-horizon", str(p_h),
            "--profit-take", str(pt),
            "--stop-loss", str(sl),
            "--cooldown", str(cd),
            "--n-splits", str(n_splits),
        ]
        if bool(p.get("save_features", False)):
            args.append("--save-features")
        return [(f"运行 Phase 2A-5 研究套件 → reports/{out_name}", _cmd(*args))]

    if action == "run_monte_carlo":
        if not (bundle_dir / "manifest.json").exists():
            raise ValueError(f"Bundle not found: {ds_ver} (missing manifest.json)")
        raw_out = str(p.get("output_dir") or "").strip()
        out_name = validate_safe_name(raw_out, label="output_dir") if raw_out else _new_dated_mc_dir(repo_root)
        out_dir = _resolve_child_dir(reports_root, out_name, label="output_dir")
        n_sig = _validate_int(p.get("n_signals"), label="n_signals", lo=10, hi=10000, default=2000)
        n_ex = _validate_int(p.get("n_exits"), label="n_exits", lo=1, hi=72, default=50)
        seed = _validate_int(p.get("seed"), label="seed", lo=0, hi=2_000_000, default=42)
        min_n = _validate_int(p.get("min_train_signals"), label="min_train_signals", lo=10, hi=10000, default=150)
        tk = _validate_int(p.get("top_k"), label="top_k", lo=10, hi=500, default=200)
        cd = _validate_int(p.get("cooldown"), label="cooldown", lo=1, hi=60, default=10)
        args = [
            "monte-carlo",
            "--bundle", str(bundle_dir),
            "--output-dir", str(out_dir),
            "--n-signals", str(n_sig),
            "--n-exits", str(n_ex),
            "--seed", str(seed),
            "--min-train-signals", str(min_n),
            "--top-k", str(tk),
            "--cooldown", str(cd),
        ]
        return [(f"运行蒙特卡洛 {n_sig * n_ex:,} 组参数挖掘 → reports/{out_name}", _cmd(*args))]

    if action == "run_touch_study":
        if not (bundle_dir / "manifest.json").exists():
            raise ValueError(f"Bundle not found: {ds_ver} (missing manifest.json)")
        raw_out = str(p.get("output_dir") or "").strip()
        out_name = validate_safe_name(raw_out, label="output_dir") if raw_out else _new_dated_touch_dir(repo_root)
        out_dir = _resolve_child_dir(reports_root, out_name, label="output_dir")
        n_sig = _validate_int(p.get("n_signals"), label="n_signals", lo=10, hi=20000, default=5000)
        horizons = str(p.get("horizons") or "3,5,10,15,20,25").strip()
        if not _HORIZONS_RE.match(horizons):
            raise ValueError(f"Invalid horizons: {horizons!r}")
        targets = str(p.get("targets") or "0.12,0.15,0.20,0.25,0.30,0.35,0.40,0.50").strip()
        if not _TARGETS_RE.match(targets):
            raise ValueError(f"Invalid targets: {targets!r}")
        min_n = _validate_int(p.get("min_train_signals"), label="min_train_signals", lo=10, hi=5000, default=500)
        per_xy = _validate_int(p.get("per_xy_top"), label="per_xy_top", lo=1, hi=20, default=5)
        seed = _validate_int(p.get("seed"), label="seed", lo=0, hi=2_000_000, default=42)
        cd = _validate_int(p.get("cooldown"), label="cooldown", lo=1, hi=60, default=10)
        cstop = _validate_float(p.get("clean_stop"), label="clean_stop", lo=-0.90, hi=-0.01, default=-0.15)
        args = [
            "touch-study",
            "--bundle", str(bundle_dir),
            "--output-dir", str(out_dir),
            "--n-signals", str(n_sig),
            "--horizons", horizons,
            "--targets", targets,
            "--min-train-signals", str(min_n),
            "--per-xy-top", str(per_xy),
            "--seed", str(seed),
            "--cooldown", str(cd),
            "--clean-stop", str(cstop),
        ]
        n_h = len(horizons.split(","))
        n_y = len(targets.split(","))
        return [(f"运行触达概率挖掘 {n_sig * n_h * n_y:,} 组 → reports/{out_name}", _cmd(*args))]

    if action == "run_pullback_study":
        if not (bundle_dir / "manifest.json").exists():
            raise ValueError(f"Bundle not found: {ds_ver} (missing manifest.json)")
        raw_out = str(p.get("output_dir") or "").strip()
        out_name = validate_safe_name(raw_out, label="output_dir") if raw_out else _new_dated_pullback_dir(repo_root)
        out_dir = _resolve_child_dir(reports_root, out_name, label="output_dir")
        cd = _validate_int(p.get("cooldown"), label="cooldown", lo=1, hi=60, default=10)
        args = [
            "pullback-study",
            "--bundle", str(bundle_dir),
            "--output-dir", str(out_dir),
            "--cooldown", str(cd),
        ]
        return [(f"运行回踩确认对比研究 (v2.4) → reports/{out_name}", _cmd(*args))]

    if action == "run_ml_alpha":
        if not (bundle_dir / "manifest.json").exists():
            raise ValueError(f"Bundle not found: {ds_ver} (missing manifest.json)")
        raw_out = str(p.get("output_dir") or "").strip()
        out_name = validate_safe_name(raw_out, label="output_dir") if raw_out else _new_dated_ml_dir(repo_root)
        out_dir = _resolve_child_dir(reports_root, out_name, label="output_dir")
        backend = str(p.get("backend") or "all").strip().lower()
        if backend not in ALLOWED_ML_BACKENDS:
            raise ValueError(f"Invalid backend: {backend!r}")
        h = _validate_int(p.get("horizon"), label="horizon", lo=5, hi=90, default=30)
        init_sl = _validate_float(p.get("initial_sl"), label="initial_sl", lo=-0.50, hi=-0.02, default=-0.15)
        r_arm = _validate_float(p.get("ratchet_arm"), label="ratchet_arm", lo=0.05, hi=1.0, default=0.20)
        r_lock = _validate_float(p.get("ratchet_lock"), label="ratchet_lock", lo=0.0, hi=0.50, default=0.05)
        t_arm = _validate_float(p.get("trail_arm"), label="trail_arm", lo=0.10, hi=2.0, default=0.30)
        t_pct = _validate_float(p.get("trail_pct"), label="trail_pct", lo=0.03, hi=0.40, default=0.12)
        tk = _validate_int(p.get("top_k"), label="top_k", lo=1, hi=30, default=5)
        ms = _validate_int(p.get("max_slots"), label="max_slots", lo=1, hi=30, default=10)
        nf = _validate_int(p.get("n_folds"), label="n_folds", lo=1, hi=8, default=4)
        seed = _validate_int(p.get("seed"), label="seed", lo=0, hi=2_000_000, default=42)
        args = [
            "ml-alpha",
            "--bundle", str(bundle_dir),
            "--output-dir", str(out_dir),
            "--backend", backend,
            "--horizon", str(h),
            "--initial-sl", str(init_sl),
            "--ratchet-arm", str(r_arm),
            "--ratchet-lock", str(r_lock),
            "--trail-arm", str(t_arm),
            "--trail-pct", str(t_pct),
            "--top-k", str(tk),
            "--max-slots", str(ms),
            "--n-folds", str(nf),
            "--seed", str(seed),
        ]
        lbl_mode = "全部模型+融合" if backend in ("all", "ensemble") else backend
        return [(f"运行 AI 多头暴涨预测 v2 ({lbl_mode}) → reports/{out_name}", _cmd(*args))]

    if action == "daily_sync_and_scan":
        lookback = _validate_int(p.get("lookback_days"), label="lookback_days", lo=1, hi=60, default=10)
        q_today = hong_kong_today()
        q_start = (q_today - timedelta(days=max(7, lookback))).isoformat()
        q_end = q_today.isoformat()
        exp_args = [
            "export-data-product",
            "--output-dir", str(bundle_root),
            "--version", ds_ver,
            "--policy-version", policy,
        ]
        if allow_overwrite:
            exp_args.append("--overwrite")
        return [
            ("更新 Tencent 日线", _cmd("update-daily", "--source", "tencent", "--lookback-days", str(lookback))),
            ("更新 Sina 日线", _cmd("update-daily", "--source", "sina", "--lookback-days", str(lookback))),
            (f"同步 HKEX 报价单 ({q_start} ~ {q_end})", _cmd("sync-hkex-quotations", "--start", q_start, "--end", q_end)),
            ("同步 Sina 复权因子", _cmd("sync-factors")),
            (f"跨源对账生成主线 ({policy})", _cmd("reconcile-bars", "--build-canonical", "--policy-version", policy, "--ordinary-only")),
            (f"重建 tr_verified ({policy})", _cmd("build-adjusted-bars", "--policy-version", policy, "--ordinary-only")),
            (f"导出数据包 {ds_ver}", _cmd(*exp_args)),
            (
                "秒级扫描并更新纸面跟踪台账",
                _cmd(
                    "daily-scan",
                    "--bundle", str(bundle_dir),
                    "--output-dir", str(monitor_dir),
                    "--ledger", str(ledger_path),
                    "--update-ledger",
                ),
            ),
        ]

    raise ValueError(f"Unhandled action: {action!r}")


@dataclass
class JobRecord:
    job_id: str
    action: str
    label: str
    params: dict[str, Any]
    status: str  # queued | running | succeeded | failed | canceled
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    step_index: int = 0
    step_count: int = 0
    current_step: str = ""
    return_code: int | None = None
    error: str | None = None
    log_path: str = ""
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=500))

    def to_dict(self, *, include_logs: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "job_id": self.job_id,
            "action": self.action,
            "label": self.label,
            "params": self.params,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "step_index": self.step_index,
            "step_count": self.step_count,
            "current_step": self.current_step,
            "return_code": self.return_code,
            "error": self.error,
        }
        if include_logs:
            out["logs"] = list(self.logs)
        return out


class JobManager:
    """Single-active-job subprocess orchestrator preventing DuckDB write-lock conflicts."""

    def __init__(
        self,
        repo_root: Path,
        *,
        python_exe: str | None = None,
        config_path: Path | None = None,
        max_history: int = 30,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.python_exe = python_exe or sys.executable
        self.config_path = Path(config_path).resolve() if config_path is not None else None
        self.logs_dir = self.repo_root / "reports" / "web_jobs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._max_history = max_history
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._order: deque[str] = deque(maxlen=max_history)
        self._active_job_id: str | None = None
        self._active_proc: subprocess.Popen[str] | None = None
        self._cancel_requested: set[str] = set()

    def active_job(self) -> dict[str, Any] | None:
        with self._lock:
            if not self._active_job_id:
                return None
            job = self._jobs.get(self._active_job_id)
            return job.to_dict(include_logs=False) if job else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict(include_logs=False) for jid in reversed(self._order) if jid in self._jobs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict(include_logs=True) if job else None

    def submit(self, action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        steps = build_action_steps(
            action,
            params,
            repo_root=self.repo_root,
            python_exe=self.python_exe,
            config_path=self.config_path,
        )
        with self._lock:
            if self._active_job_id is not None:
                cur = self._jobs.get(self._active_job_id)
                cur_lbl = cur.label if cur else self._active_job_id
                raise RuntimeError(f"Another job is already running: {cur_lbl}")
            jid = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
            log_path = self.logs_dir / f"{jid}_{action}.log"
            rec = JobRecord(
                job_id=jid,
                action=action,
                label=ACTION_LABELS[action],
                params=dict(params or {}),
                status="queued",
                created_at=datetime.now(timezone.utc).isoformat(),
                step_count=len(steps),
                current_step=steps[0][0] if steps else "",
                log_path=str(log_path),
            )
            self._jobs[jid] = rec
            self._order.append(jid)
            self._active_job_id = jid
            while len(self._jobs) > self._max_history:
                oldest = next(iter(self._jobs))
                if oldest != self._active_job_id:
                    self._jobs.pop(oldest, None)
                else:
                    break

        t = threading.Thread(target=self._run_worker, args=(jid, steps), daemon=True)
        t.start()
        return rec.to_dict(include_logs=True)

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[str], *, force_after: float = 0.0) -> None:
        if proc.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except OSError:
            try:
                proc.terminate()
            except OSError:
                return
        if force_after > 0:
            try:
                proc.wait(timeout=force_after)
            except subprocess.TimeoutExpired:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except OSError:
                    pass

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status not in ("queued", "running"):
                return job.to_dict(include_logs=True)
            self._cancel_requested.add(job_id)
            proc = self._active_proc if self._active_job_id == job_id else None
        if proc is not None and proc.poll() is None:
            self._terminate_proc(proc, force_after=0.0)
        return self.get_job(job_id) or {}

    def shutdown(self) -> None:
        with self._lock:
            jid = self._active_job_id
            proc = self._active_proc
            if jid is not None:
                self._cancel_requested.add(jid)
        if proc is not None and proc.poll() is None:
            self._terminate_proc(proc, force_after=3.0)

    def _append_log(self, job: JobRecord, fh: Any, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        msg = f"[{ts}] {line.rstrip()}"
        with self._lock:
            job.logs.append(msg)
        fh.write(msg + "\n")
        fh.flush()

    def _run_worker(self, job_id: str, steps: list[tuple[str, list[str]]]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
            job.started_at = datetime.now(timezone.utc).isoformat()
            needs_db_lock = job.action in DB_WRITE_ACTIONS

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        lock_fh: Any = None
        lock_path = self.repo_root / "data" / ".hkrocket_write.lock"
        try:
            with Path(job.log_path).open("w", encoding="utf-8") as fh:
                if needs_db_lock and fcntl is not None:
                    lock_path.parent.mkdir(parents=True, exist_ok=True)
                    lock_fh = lock_path.open("a+", encoding="utf-8")
                    try:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        err_msg = "另一个工作台进程正在写入 DuckDB，请等待其完成后重试。"
                        with self._lock:
                            job.status = "failed"
                            job.error = err_msg
                            job.finished_at = datetime.now(timezone.utc).isoformat()
                        self._append_log(job, fh, f"[ERROR] {err_msg}")
                        return
                self._append_log(job, fh, f"启动任务: {job.label} ({len(steps)} 步)")
                for idx, (step_label, argv) in enumerate(steps, start=1):
                    canceled_before = False
                    with self._lock:
                        if job_id in self._cancel_requested:
                            job.status = "canceled"
                            job.finished_at = datetime.now(timezone.utc).isoformat()
                            canceled_before = True
                        else:
                            job.step_index = idx
                            job.current_step = step_label
                    if canceled_before:
                        self._append_log(job, fh, "任务已取消。")
                        return
                    self._append_log(job, fh, f"--- 步骤 {idx}/{len(steps)}: {step_label} ---")
                    popen_kwargs: dict[str, Any] = {
                        "cwd": str(self.repo_root),
                        "stdout": subprocess.PIPE,
                        "stderr": subprocess.STDOUT,
                        "text": True,
                        "bufsize": 1,
                        "env": env,
                    }
                    if os.name == "posix":
                        popen_kwargs["start_new_session"] = True
                    proc = subprocess.Popen(argv, **popen_kwargs)
                    canceled_immediately = False
                    with self._lock:
                        self._active_proc = proc
                        canceled_immediately = job_id in self._cancel_requested
                    if canceled_immediately:
                        self._terminate_proc(proc, force_after=3.0)
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        self._append_log(job, fh, raw_line)
                    rc = proc.wait()
                    with self._lock:
                        self._active_proc = None
                        job.return_code = rc
                        canceled = job_id in self._cancel_requested
                    if canceled:
                        with self._lock:
                            job.status = "canceled"
                            job.finished_at = datetime.now(timezone.utc).isoformat()
                        self._append_log(job, fh, "任务已被用户取消。")
                        return
                    if rc != 0:
                        err_msg = f"步骤 '{step_label}' 退出码 {rc}"
                        with self._lock:
                            job.status = "failed"
                            job.error = err_msg
                            job.finished_at = datetime.now(timezone.utc).isoformat()
                        self._append_log(job, fh, f"[ERROR] {err_msg}")
                        return
                with self._lock:
                    job.status = "succeeded"
                    job.current_step = "全部完成"
                    job.finished_at = datetime.now(timezone.utc).isoformat()
                self._append_log(job, fh, "全部步骤执行成功。")
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            LOG.exception("Web job %s crashed", job_id)
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.finished_at = datetime.now(timezone.utc).isoformat()
        finally:
            if lock_fh is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_fh.close()
            with self._lock:
                self._active_proc = None
                if self._active_job_id == job_id:
                    self._active_job_id = None
                self._cancel_requested.discard(job_id)
