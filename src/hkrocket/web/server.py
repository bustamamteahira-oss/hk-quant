from __future__ import annotations

import json
import logging
import mimetypes
import os
import tempfile
import threading
import webbrowser
from datetime import datetime, timezone
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import duckdb
import pandas as pd

from ..providers.tencent_fundamentals import fetch_tencent_hk_fundamentals, normalize_hk_codes
from ..research.daily_monitor import evaluate_ledger_custom_params
from ..research.surge_study import STUDY_SCHEMA_VERSION
from .jobs import (
    ACTION_LABELS,
    JobManager,
    _default_dataset_version,
    _resolve_child_dir,
    natural_sort_key,
    validate_safe_name,
)

LOG = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
FUNDAMENTALS_CACHE_TTL_SECONDS = 6 * 3600
INTRADAY_QUOTE_TTL_SECONDS = 30
MAX_FUNDAMENTALS_BATCH = 1000
_JSON_LOCKS_GUARD = threading.Lock()
_JSON_WRITE_LOCKS: dict[Path, threading.Lock] = {}

ALLOWED_STUDY_FILES = frozenset({
    "ablation_abcd.csv",
    "walk_forward_comparison.csv",
    "yearly_stability.csv",
    "rv_20_tier_diagnostics.csv",
    "liquidity_tier_diagnostics.csv",
    "parameter_grid_vas.csv",
    "parameter_grid_pvb.csv",
    "parameter_grid_a2i.csv",
    "surge_score_topk.csv",
    "raw_vs_tr_attribution.csv",
    "raw_vs_tr_flip_securities.csv",
    "window_coverage_diagnostics.csv",
    "tr_verified_status_counts.csv",
    "latest_candidates_full_market.csv",
    "latest_signals_preview.csv",
    "ignition_ranker_comparison.csv",
    "market_regime_daily.csv",
    "regime_diagnostics.csv",
    "barrier_sensitivity.csv",
    "nested_walk_forward_g.csv",
    "mc_top_strategies.csv",
    "mc_exit_frontier.csv",
    "mc_feature_importance.csv",
    "mc_summary.json",
    "mc_report.md",
    "touch_xy_frontier.csv",
    "touch_best_by_xy.csv",
    "touch_top_strategies.csv",
    "touch_feature_importance.csv",
    "touch_summary.json",
    "touch_report.md",
    "pullback_comparison.csv",
    "pullback_summary.json",
    "pullback_report.md",
    "ml_model_comparison.csv",
    "ml_fold_metrics.csv",
    "ml_feature_importance.csv",
    "ml_latest_signals.csv",
    "ml_equity_curve.csv",
    "ml_oos_trades.csv",
    "ml_daily_attribution.csv",
    "ml_daily_position_pnl.csv",
    "ml_data_exclusion_audit.csv",
    "ml_liquidity_tiers.csv",
    "ml_alpha_summary.json",
    "ml_alpha_report.md",
    "surge_study_latest.md",
})

ALLOWED_DAILY_FILES = frozenset({
    "daily_scan_latest.csv",
    "daily_scan_latest.md",
    "paper_track_ledger.csv",
    "paper_track_summary.csv",
    "paper_track_summary.md",
})

MAX_JSON_BODY = 256 * 1024  # 256 KB safety limit


def _path_lock(path: Path) -> threading.Lock:
    rp = path.resolve()
    with _JSON_LOCKS_GUARD:
        lock = _JSON_WRITE_LOCKS.get(rp)
        if lock is None:
            lock = threading.Lock()
            _JSON_WRITE_LOCKS[rp] = lock
        return lock


def _read_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _path_lock(path):
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


def _csv_to_records(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.to_dict(orient="records")


def _discover_workspace(repo_root: Path, jobs: JobManager, db_path: Path | None = None) -> dict[str, Any]:
    bundle_root = repo_root / "dist" / "hk_market_data"
    bundles: list[dict[str, Any]] = []
    if bundle_root.exists():
        for p in sorted(bundle_root.iterdir(), key=lambda x: natural_sort_key(x.name), reverse=True):
            mf = p / "manifest.json"
            if p.is_dir() and mf.exists():
                info = _read_json_file(mf, {})
                bundles.append({
                    "version": p.name,
                    "policy_version": info.get("policy_version"),
                    "schema_version": info.get("schema_version"),
                    "raw_rows": info.get("raw_rows"),
                    "tr_verified_rows": info.get("tr_verified_rows"),
                    "created_at": info.get("created_at"),
                })

    reports_root = repo_root / "reports"
    study_dirs: list[dict[str, Any]] = []
    mc_dirs: list[dict[str, Any]] = []
    touch_dirs: list[dict[str, Any]] = []
    pullback_dirs: list[dict[str, Any]] = []
    ml_dirs: list[dict[str, Any]] = []
    if reports_root.exists():
        for p in sorted(reports_root.iterdir(), key=lambda x: natural_sort_key(x.name), reverse=True):
            if not p.is_dir():
                continue
            if (p / "ablation_abcd.csv").exists():
                csv_count = sum(1 for f in p.glob("*.csv") if f.name in ALLOWED_STUDY_FILES)
                mtime = datetime.fromtimestamp(
                    (p / "ablation_abcd.csv").stat().st_mtime, tz=timezone.utc
                ).isoformat()
                study_dirs.append({
                    "name": p.name,
                    "csv_count": csv_count,
                    "has_2a5": (p / "ignition_ranker_comparison.csv").exists(),
                    "updated_at": mtime,
                })
            if (p / "mc_top_strategies.csv").exists():
                meta = _read_json_file(p / "mc_summary.json", {})
                mc_dirs.append({
                    "name": p.name,
                    "n_trials_total": meta.get("n_trials_total"),
                    "n_trials_evaluated": meta.get("n_trials_evaluated"),
                    "robust_discovered_count": meta.get("robust_discovered_count"),
                    "elapsed_seconds": meta.get("elapsed_seconds"),
                })
            if (p / "touch_xy_frontier.csv").exists():
                meta = _read_json_file(p / "touch_summary.json", {})
                touch_dirs.append({
                    "name": p.name,
                    "n_trials_total": meta.get("n_trials_total"),
                    "n_trials_evaluated": meta.get("n_trials_evaluated"),
                    "robust_liquid_discovered_count": meta.get("robust_liquid_discovered_count"),
                    "elapsed_seconds": meta.get("elapsed_seconds"),
                })
            if (p / "pullback_comparison.csv").exists():
                meta = _read_json_file(p / "pullback_summary.json", {})
                pullback_dirs.append({
                    "name": p.name,
                    "schema_version": meta.get("schema_version"),
                    "rules_count": len(meta.get("rules_evaluated") or []),
                    "elapsed_seconds": meta.get("elapsed_seconds"),
                })
            if (p / "ml_model_comparison.csv").exists() or (p / "ml_alpha_summary.json").exists():
                meta = _read_json_file(p / "ml_alpha_summary.json", {})
                ml_dirs.append({
                    "name": p.name,
                    "schema_version": meta.get("schema_version"),
                    "backend": meta.get("backend"),
                    "models_run": meta.get("models_run") or [],
                    "mtm_mode": meta.get("mtm_mode"),
                    "oos_audit_trade_count": meta.get("oos_audit_trade_count"),
                    "mean_rank_ic": meta.get("mean_rank_ic"),
                    "top1pct_surge_capture_rate": meta.get("top1pct_surge_capture_rate"),
                    "elapsed_seconds": meta.get("elapsed_seconds"),
                })

    daily_dir = reports_root / "daily_monitor"
    ledger_csv = daily_dir / "paper_track_ledger.csv"
    ledger_rows = 0
    if ledger_csv.exists():
        with ledger_csv.open(encoding="utf-8") as lfh:
            ledger_rows = max(0, sum(1 for _ in lfh) - 1)
    daily_status = {
        "dir": "daily_monitor",
        "has_scan": (daily_dir / "daily_scan_latest.csv").exists(),
        "has_ledger": ledger_csv.exists(),
        "scan_updated_at": (
            datetime.fromtimestamp((daily_dir / "daily_scan_latest.csv").stat().st_mtime, tz=timezone.utc).isoformat()
            if (daily_dir / "daily_scan_latest.csv").exists()
            else None
        ),
        "ledger_rows": ledger_rows,
    }

    eff_db = db_path if db_path is not None else (repo_root / "data" / "research.duckdb")
    db_info: dict[str, Any] = {"exists": eff_db.exists(), "busy": False, "tables": []}
    if eff_db.exists():
        if jobs.active_job() is not None:
            db_info["busy"] = True
        else:
            try:
                con = duckdb.connect(str(eff_db), read_only=True)
                try:
                    existing_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
                    if "daily_bars" in existing_tables:
                        rows = con.execute(
                            "SELECT source, adjustment_type, COALESCE(policy_version, '') AS policy_version, "
                            "COUNT(*) AS row_count, COUNT(DISTINCT stock_code) AS securities, "
                            "CAST(MIN(trade_date) AS VARCHAR), CAST(MAX(trade_date) AS VARCHAR) "
                            "FROM daily_bars GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
                        ).fetchall()
                        db_info["tables"] = [
                            {
                                "source": r[0], "adjustment_type": r[1], "policy_version": r[2],
                                "rows": int(r[3]), "securities": int(r[4]),
                                "first_date": r[5], "last_date": r[6],
                            }
                            for r in rows
                        ]
                finally:
                    con.close()
            except Exception as exc:
                db_info["busy"] = True
                db_info["error"] = str(exc)

    return {
        "schema_version": STUDY_SCHEMA_VERSION,
        "repo_name": repo_root.name,
        "bundles": bundles,
        "study_dirs": study_dirs,
        "mc_dirs": mc_dirs,
        "touch_dirs": touch_dirs,
        "pullback_dirs": pullback_dirs,
        "ml_dirs": ml_dirs,
        "daily_monitor": daily_status,
        "db": db_info,
        "actions": ACTION_LABELS,
        "active_job": jobs.active_job(),
    }


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "HKQuantWorkbench/3.0"

    def __init__(
        self,
        *args: Any,
        repo_root: Path,
        jobs: JobManager,
        static_dir: Path,
        db_path: Path | None = None,
        **kwargs: Any,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.jobs = jobs
        self.static_dir = static_dir.resolve()
        self.db_path = db_path
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        LOG.debug("HTTP %s - %s", self.address_string(), format % args)

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_local_host(self) -> bool:
        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            return True
        try:
            parsed_host = urlparse(f"http://{host_hdr}")
            _ = parsed_host.port
        except ValueError:
            return False
        return parsed_host.hostname in ("127.0.0.1", "localhost", "::1")

    def _check_local_origin(self) -> bool:
        if not self._check_local_host():
            return False
        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            parsed = urlparse(origin)
            origin_port = parsed.port if parsed.port is not None else 80
        except ValueError:
            return False
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            return False
        server_port = self.server.server_address[1]
        return origin_port == server_port

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length < 0:
            raise ValueError("Invalid Content-Length")
        if length > MAX_JSON_BODY:
            raise ValueError("Request body too large")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        if not self._check_local_host():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Host header"})
            return
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "schema_version": STUDY_SCHEMA_VERSION,
                "active_job": self.jobs.active_job(),
            })
            return

        if path == "/api/workspace":
            self._send_json(HTTPStatus.OK, _discover_workspace(self.repo_root, self.jobs, self.db_path))
            return

        if path == "/api/jobs":
            self._send_json(HTTPStatus.OK, {
                "active_job": self.jobs.active_job(),
                "jobs": self.jobs.list_jobs(),
            })
            return

        if path.startswith("/api/jobs/"):
            jid = path[len("/api/jobs/"):].strip("/")
            job = self.jobs.get_job(jid)
            if job is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job not found: {jid}"})
            else:
                self._send_json(HTTPStatus.OK, job)
            return

        if path == "/api/files":
            self._handle_get_file(qs)
            return

        if path == "/api/study-bundle":
            self._handle_study_bundle(qs)
            return

        if path == "/api/bars":
            self._handle_bars(qs)
            return

        if path == "/api/ml-position-pnl":
            self._handle_ml_position_pnl(qs)
            return

        if path == "/api/fundamentals":
            self._handle_fundamentals(qs)
            return

        if path == "/api/paper-ledger":
            daily_dir = self.repo_root / "reports" / "daily_monitor"
            self._send_json(HTTPStatus.OK, {
                "daily_scan": _csv_to_records(daily_dir / "daily_scan_latest.csv"),
                "ledger": _csv_to_records(daily_dir / "paper_track_ledger.csv"),
                "summary": _csv_to_records(daily_dir / "paper_track_summary.csv"),
                "summary_md": (daily_dir / "paper_track_summary.md").read_text(encoding="utf-8") if (daily_dir / "paper_track_summary.md").exists() else "",
                "notes": _read_json_file(daily_dir / "web_notes.json", {}),
                "manual_observations": _read_json_file(daily_dir / "manual_observations.json", {}),
                "fundamentals": _read_json_file(daily_dir / "fundamentals_cache.json", {}),
            })
            return

        if path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown API endpoint: {path}"})
            return

        self._serve_static(path)

    def do_POST(self) -> None:
        if not self._check_local_origin():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin POST rejected"})
            return
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/jobs/run":
            try:
                body = self._read_json_body()
                action = str(body.get("action") or "").strip()
                params = body.get("params") if isinstance(body.get("params"), dict) else {}
                rec = self.jobs.submit(action, params)
                self._send_json(HTTPStatus.ACCEPTED, rec)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            return

        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            jid = path[len("/api/jobs/"):-len("/cancel")].strip("/")
            try:
                rec = self.jobs.cancel(jid)
                self._send_json(HTTPStatus.OK, rec)
            except KeyError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job not found: {jid}"})
            return

        if path == "/api/fundamentals":
            try:
                body = self._read_json_body()
                raw_codes = body.get("codes")
                if isinstance(raw_codes, str):
                    tokens = [c.strip() for c in raw_codes.split(",") if c.strip()]
                elif isinstance(raw_codes, list):
                    tokens = [str(c).strip() for c in raw_codes if str(c).strip()]
                else:
                    tokens = []
                force_refresh = bool(body.get("refresh", False))
                ttl_mode = str(body.get("mode") or "").strip().lower()
                self._handle_fundamentals_list(tokens, force_refresh=force_refresh, intraday=(ttl_mode == "intraday"))
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/notes":
            try:
                body = self._read_json_body()
                key = str(body.get("key") or "").strip()
                if not key or len(key) > 64:
                    raise ValueError("Invalid note key")
                notes_path = self.repo_root / "reports" / "daily_monitor" / "web_notes.json"
                notes = _read_json_file(notes_path, {})
                val = str(body.get("value") or "")[:500]
                if val:
                    notes[key] = val
                else:
                    notes.pop(key, None)
                _atomic_write_json(notes_path, notes)
                self._send_json(HTTPStatus.OK, {"ok": True, "key": key, "value": val})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/manual-paper/clear":
            obs_path = self.repo_root / "reports" / "daily_monitor" / "manual_observations.json"
            _atomic_write_json(obs_path, {})
            self._send_json(HTTPStatus.OK, {"ok": True})
            return

        if path == "/api/manual-paper":
            try:
                body = self._read_json_body()
                key = str(body.get("key") or "").strip()
                if not key or len(key) > 64:
                    raise ValueError("Invalid observation key")
                obs_path = self.repo_root / "reports" / "daily_monitor" / "manual_observations.json"
                obs = _read_json_file(obs_path, {})
                allowed_fields = ("spread_pct", "observed_price", "status", "note")
                cur = dict(obs.get(key) or {})
                for k in allowed_fields:
                    if k in body:
                        cur[k] = body[k]
                cur["updated_at"] = datetime.now(timezone.utc).isoformat()
                obs[key] = cur
                _atomic_write_json(obs_path, obs)
                self._send_json(HTTPStatus.OK, {"ok": True, "key": key, "observation": cur})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/custom-eval":
            try:
                body = self._read_json_body()
                h_raw = body.get("horizon")
                pt_raw = body.get("profit_take_pct")
                sl_raw = body.get("stop_loss_pct")
                if h_raw is None or pt_raw is None or str(pt_raw).strip() == "":
                    raise ValueError("请填写观察天数与目标涨幅（例如 5 天、5%）")
                horizon = int(h_raw)
                pt_pct = float(pt_raw)
                if not (1 <= horizon <= 120):
                    raise ValueError("观察天数需在 1 ~ 120 之间")
                if not (0.5 <= pt_pct <= 500.0):
                    raise ValueError("目标涨幅需在 0.5% ~ 500% 之间")
                stop_loss: float | None = None
                if sl_raw is not None and str(sl_raw).strip() != "":
                    sl_pct = float(sl_raw)
                    if sl_pct > 0:
                        sl_pct = -sl_pct
                    if not (-95.0 <= sl_pct <= -0.5):
                        raise ValueError("止损幅度需在 -95% ~ -0.5% 之间（留空表示不设止损）")
                    stop_loss = sl_pct / 100.0
                raw_ds = str(body.get("dataset_version") or "").strip()
                ds_ver = validate_safe_name(raw_ds, label="dataset_version") if raw_ds else _default_dataset_version(self.repo_root)
                if not ds_ver:
                    raise ValueError("未找到可用的 Parquet 数据包，请先在 08 导出数据包")
                bundle_root = self.repo_root / "dist" / "hk_market_data"
                bundle_dir = _resolve_child_dir(bundle_root, ds_ver, label="dataset_version")
                ledger_path = self.repo_root / "reports" / "daily_monitor" / "paper_track_ledger.csv"
                res = evaluate_ledger_custom_params(
                    bundle_dir,
                    ledger_path,
                    horizon=horizon,
                    profit_take=pt_pct / 100.0,
                    stop_loss=stop_loss,
                )
                self._send_json(HTTPStatus.OK, res)
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                LOG.exception("custom-eval failed")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST endpoint: {path}"})

    def _handle_get_file(self, qs: dict[str, list[str]]) -> None:
        raw_dir = (qs.get("dir") or [""])[0]
        raw_name = (qs.get("name") or [""])[0]
        try:
            dname = validate_safe_name(raw_dir, label="dir")
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if raw_name not in ALLOWED_STUDY_FILES and raw_name not in ALLOWED_DAILY_FILES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"File not allowlisted: {raw_name}"})
            return
        reports_root = (self.repo_root / "reports").resolve()
        target = (reports_root / dname / raw_name).resolve()
        if target.parent.parent != reports_root or not target.exists():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"File not found: {dname}/{raw_name}"})
            return
        if raw_name.endswith(".md"):
            ctype = "text/markdown; charset=utf-8"
        elif raw_name.endswith(".json"):
            ctype = "application/json; charset=utf-8"
        else:
            ctype = "text/csv; charset=utf-8"
        self._send_text(HTTPStatus.OK, target.read_text(encoding="utf-8"), ctype)

    def _handle_study_bundle(self, qs: dict[str, list[str]]) -> None:
        raw_dir = (qs.get("dir") or [""])[0]
        if not raw_dir:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing dir query parameter"})
            return
        try:
            dname = validate_safe_name(raw_dir, label="dir")
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        reports_root = (self.repo_root / "reports").resolve()
        tdir = (reports_root / dname).resolve()
        if tdir.parent != reports_root or not tdir.is_dir():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Study directory not found: {dname}"})
            return
        files: dict[str, str] = {}
        for fname in ALLOWED_STUDY_FILES:
            fp = tdir / fname
            if fp.exists():
                files[fname] = fp.read_text(encoding="utf-8")
        # Also include latest daily scan if present.
        ddir = (reports_root / "daily_monitor").resolve()
        daily_files: dict[str, str] = {}
        if ddir.is_dir():
            for fname in ALLOWED_DAILY_FILES:
                fp = ddir / fname
                if fp.exists():
                    daily_files[fname] = fp.read_text(encoding="utf-8")
        self._send_json(HTTPStatus.OK, {
            "dir": dname,
            "files": files,
            "daily_files": daily_files,
            "notes": _read_json_file(ddir / "web_notes.json", {}),
            "manual_observations": _read_json_file(ddir / "manual_observations.json", {}),
            "fundamentals": _read_json_file(ddir / "fundamentals_cache.json", {}),
        })

    def _handle_ml_position_pnl(self, qs: dict[str, list[str]]) -> None:
        import csv

        raw_dir = (qs.get("dir") or [""])[0]
        if not raw_dir:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing dir query parameter"})
            return
        try:
            dname = validate_safe_name(raw_dir, label="dir")
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        reports_root = (self.repo_root / "reports").resolve()
        fp = (reports_root / dname / "ml_daily_position_pnl.csv").resolve()
        if fp.parent.parent != reports_root or not fp.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"ml_daily_position_pnl.csv not found in {dname}"})
            return

        f_strat = (qs.get("strategy") or [""])[0].strip()
        f_query = (qs.get("q") or [""])[0].strip().lower()
        try:
            limit = max(1, min(1000, int((qs.get("limit") or ["200"])[0])))
        except ValueError:
            limit = 200
        try:
            offset = max(0, int((qs.get("offset") or ["0"])[0]))
        except ValueError:
            offset = 0

        strategies: dict[str, int] = {}
        matched_total = 0
        rows_out: list[dict[str, str]] = []
        with fp.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                st = str(row.get("strategy") or "")
                strategies[st] = strategies.get(st, 0) + 1
                if f_strat and st != f_strat:
                    continue
                if f_query:
                    hay = f"{row.get('trade_date', '')} {row.get('stock_code', '')} {row.get('exit_reason', '')} {row.get('model_source', '')}".lower()
                    if f_query not in hay:
                        continue
                if offset <= matched_total < offset + limit:
                    rows_out.append(row)
                matched_total += 1

        summary_json = _read_json_file(fp.parent / "ml_alpha_summary.json", {})
        self._send_json(HTTPStatus.OK, {
            "dir": dname,
            "total_rows": sum(strategies.values()),
            "matched_rows": matched_total,
            "offset": offset,
            "limit": limit,
            "strategies": sorted(strategies.keys()),
            "strategy_counts": strategies,
            "nav_bridge_all_passed": summary_json.get("nav_bridge_all_passed"),
            "nav_bridge_audit": summary_json.get("nav_bridge_audit") or {},
            "rows": rows_out,
        })

    def _handle_bars(self, qs: dict[str, list[str]]) -> None:
        raw_code = (qs.get("code") or [""])[0].strip()
        try:
            codes = normalize_hk_codes([raw_code], max_codes=1)
            if not codes:
                raise ValueError("Missing code query parameter")
            code = codes[0]
            days = int((qs.get("days") or ["120"])[0])
            if not (20 <= days <= 500):
                raise ValueError("days must be in [20, 500]")
            raw_ds = (qs.get("dataset") or [""])[0].strip()
            ds_ver = validate_safe_name(raw_ds, label="dataset") if raw_ds else _default_dataset_version(self.repo_root)
            bundle_root = self.repo_root / "dist" / "hk_market_data"
            bundle_dir = _resolve_child_dir(bundle_root, ds_ver, label="dataset")
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        pq_tr = bundle_dir / "daily_bars_tr_verified.parquet"
        pq_raw = bundle_dir / "daily_bars_raw.parquet"
        if pq_tr.exists():
            pq_path = pq_tr
            price_basis = "tr_verified"
        elif pq_raw.exists():
            pq_path = pq_raw
            price_basis = "raw"
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"No parquet bars found in dataset: {ds_ver}"})
            return

        con = duckdb.connect(":memory:")
        try:
            df = con.execute(
                "SELECT CAST(trade_date AS VARCHAR) AS trade_date, "
                "open, high, low, close, volume, amount "
                "FROM read_parquet(?) "
                "WHERE LPAD(CAST(stock_code AS VARCHAR), 5, '0') = ? "
                "ORDER BY trade_date",
                [str(pq_path), code],
            ).fetchdf()
        except Exception as exc:
            LOG.exception("Failed reading bars parquet for %s", code)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        finally:
            con.close()

        if df.empty:
            self._send_json(HTTPStatus.OK, {
                "code": code,
                "name_zh": "",
                "dataset_version": ds_ver,
                "price_basis": price_basis,
                "bars": [],
                "markers": [],
            })
            return

        close_s = pd.to_numeric(df["close"], errors="coerce")
        df["ma5"] = close_s.rolling(5, min_periods=5).mean()
        df["ma20"] = close_s.rolling(20, min_periods=20).mean()
        df["ma60"] = close_s.rolling(60, min_periods=60).mean()
        tail = df.tail(days).reset_index(drop=True)

        def _num(v: Any) -> float | None:
            try:
                fv = float(v)
                return round(fv, 4) if pd.notna(fv) else None
            except (TypeError, ValueError):
                return None

        bars = [
            {
                "date": str(r["trade_date"])[:10],
                "open": _num(r["open"]),
                "high": _num(r["high"]),
                "low": _num(r["low"]),
                "close": _num(r["close"]),
                "volume": _num(r["volume"]),
                "amount": _num(r["amount"]),
                "ma5": _num(r["ma5"]),
                "ma20": _num(r["ma20"]),
                "ma60": _num(r["ma60"]),
            }
            for r in tail.to_dict("records")
        ]
        min_bar_d = bars[0]["date"] if bars else ""
        max_bar_d = bars[-1]["date"] if bars else ""

        markers: list[dict[str, str]] = []
        daily_dir = self.repo_root / "reports" / "daily_monitor"
        ledger_path = daily_dir / "paper_track_ledger.csv"
        if ledger_path.exists() and ledger_path.stat().st_size > 0:
            try:
                ldf = pd.read_csv(ledger_path, dtype=str, keep_default_na=False)
                if "stock_code" in ldf.columns:
                    sub = ldf[ldf["stock_code"].astype(str).str.zfill(5) == code]
                    for rec in sub.to_dict("records"):
                        sig_d = str(rec.get("signal_date") or "")[:10]
                        ent_d = str(rec.get("entry_date") or "")[:10]
                        ext_d = str(rec.get("tb_exit_date") or "")[:10]
                        if (sig_d and min_bar_d <= sig_d <= max_bar_d) or (ent_d and min_bar_d <= ent_d <= max_bar_d) or (ext_d and min_bar_d <= ext_d <= max_bar_d):
                            markers.append({
                                "signal_date": sig_d,
                                "entry_date": ent_d,
                                "exit_date": ext_d,
                                "rules_triggered": str(rec.get("rules_triggered") or ""),
                                "tb_status": str(rec.get("tb_status") or ""),
                                "gross_return_so_far": str(rec.get("gross_return_so_far") or ""),
                            })
            except Exception:
                pass

        f_cache = _read_json_file(daily_dir / "fundamentals_cache.json", {})
        name_zh = ""
        if isinstance(f_cache, dict) and isinstance(f_cache.get(code), dict):
            name_zh = str(f_cache[code].get("name_zh") or "")

        self._send_json(HTTPStatus.OK, {
            "code": code,
            "name_zh": name_zh,
            "dataset_version": ds_ver,
            "price_basis": price_basis,
            "bars": bars,
            "markers": markers[-30:],
        })

    def _handle_fundamentals(self, qs: dict[str, list[str]]) -> None:
        raw_codes = (qs.get("codes") or [""])[0]
        force_refresh = ((qs.get("refresh") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
        ttl_mode = ((qs.get("mode") or [""])[0]).strip().lower()
        tokens = [c.strip() for c in raw_codes.split(",") if c.strip()]
        try:
            self._handle_fundamentals_list(tokens, force_refresh=force_refresh, intraday=(ttl_mode == "intraday"))
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _handle_fundamentals_list(self, tokens: list[str], *, force_refresh: bool, intraday: bool = False) -> None:
        codes = normalize_hk_codes(tokens, max_codes=MAX_FUNDAMENTALS_BATCH)
        cache_path = self.repo_root / "reports" / "daily_monitor" / "fundamentals_cache.json"
        cache_data = _read_json_file(cache_path, {})
        if not isinstance(cache_data, dict):
            cache_data = {}

        if not codes:
            self._send_json(HTTPStatus.OK, {"items": cache_data, "warnings": [], "stale_fallback": False})
            return

        ttl_sec = INTRADAY_QUOTE_TTL_SECONDS if intraday else FUNDAMENTALS_CACHE_TTL_SECONDS
        now_ts = datetime.now(timezone.utc)
        to_fetch: list[str] = []
        for code in codes:
            entry = cache_data.get(code)
            if force_refresh or not isinstance(entry, dict):
                to_fetch.append(code)
                continue
            fetched_raw = entry.get("fetched_at")
            try:
                age = (now_ts - datetime.fromisoformat(str(fetched_raw))).total_seconds()
            except (TypeError, ValueError):
                age = ttl_sec + 1
            if age > ttl_sec:
                to_fetch.append(code)

        warnings: list[str] = []
        stale_fallback = False
        fetched_count = 0
        if to_fetch:
            for idx in range(0, len(to_fetch), 200):
                chunk = to_fetch[idx : idx + 200]
                try:
                    fresh = fetch_tencent_hk_fundamentals(chunk)
                    cache_data.update(fresh)
                    fetched_count += len(fresh)
                    missing = [c for c in chunk if c not in fresh]
                    if missing:
                        warnings.append(f"部分标的未返回估值快照: {', '.join(missing[:10])}")
                except Exception as exc:
                    stale_fallback = True
                    warnings.append(f"实时估值拉取失败，已回退本地缓存: {exc}")
                    break
            if fetched_count > 0:
                _atomic_write_json(cache_path, cache_data)

        items = {c: cache_data[c] for c in codes if c in cache_data}
        self._send_json(HTTPStatus.OK, {
            "items": items,
            "requested": len(codes),
            "fetched": fetched_count if not stale_fallback else 0,
            "stale_fallback": stale_fallback,
            "warnings": warnings,
        })

    def _serve_static(self, req_path: str) -> None:
        rel = "index.html" if req_path in ("", "/") else req_path.lstrip("/")
        if ".." in Path(rel).parts:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return
        target = (self.static_dir / rel).resolve()
        if self.static_dir not in target.parents and target != self.static_dir:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return
        if not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {req_path}"})
            return
        body = target.read_bytes()
        ctype, _ = mimetypes.guess_type(str(target))
        if ctype and (ctype.startswith("text/") or ctype in ("application/javascript", "application/json")):
            ctype = f"{ctype}; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def create_server(
    repo_root: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    static_dir: Path | None = None,
    config_path: Path | None = None,
    db_path: Path | None = None,
) -> tuple[ThreadingHTTPServer, JobManager]:
    root = Path(repo_root).resolve()
    jobs = JobManager(root, config_path=config_path)
    handler = partial(
        WorkbenchHandler,
        repo_root=root,
        jobs=jobs,
        static_dir=static_dir or STATIC_DIR,
        db_path=db_path,
    )
    httpd = ThreadingHTTPServer((host, int(port)), handler)
    return httpd, jobs


def run_server(
    repo_root: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    open_browser: bool = False,
    config_path: Path | None = None,
    db_path: Path | None = None,
) -> None:
    httpd, jobs = create_server(repo_root, host=host, port=port, config_path=config_path, db_path=db_path)
    actual_port = httpd.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"HK Quant Research Workbench running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping workbench server...")
    finally:
        jobs.shutdown()
        httpd.server_close()
