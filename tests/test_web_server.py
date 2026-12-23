from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from hkrocket.cli import build_parser
from hkrocket.web.jobs import JobManager, build_action_steps, validate_safe_name
from hkrocket.web.server import create_server


def _seed_workspace(tmp_path: Path) -> Path:
    bundle_dir = tmp_path / "dist" / "hk_market_data" / "v20261223_p2"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "manifest.json").write_text(
        json.dumps({"schema_version": "1.0.0", "policy_version": "policy_v2", "raw_rows": 100, "tr_verified_rows": 90}),
        encoding="utf-8",
    )
    study_dir = tmp_path / "reports" / "phase2a5_surge_study"
    study_dir.mkdir(parents=True)
    (study_dir / "ablation_abcd.csv").write_text(
        "rule,horizon,scope,signal_count,u_over_ul,gross_return_mean\n"
        "G_HYBRID_FRESH_IGNITION,20,all,10,0.40,0.02\n",
        encoding="utf-8",
    )
    (study_dir / "ignition_ranker_comparison.csv").write_text(
        "rule,pool_scope,valid_label_count,u_over_ul\n"
        "I_IGNITION_RANK_TOP5,calm_pool,5,0.40\n",
        encoding="utf-8",
    )
    daily_dir = tmp_path / "reports" / "daily_monitor"
    daily_dir.mkdir(parents=True)
    (daily_dir / "daily_scan_latest.csv").write_text(
        "stock_code,trade_date,raw_close,G_HYBRID_FRESH_IGNITION\n"
        "00517,2026-12-22,7.51,True\n",
        encoding="utf-8",
    )
    (daily_dir / "paper_track_ledger.csv").write_text(
        "signal_date,stock_code,tb_status\n2026-12-22,00517,pending_entry\n",
        encoding="utf-8",
    )
    return tmp_path


def test_validate_safe_name_rejects_traversal() -> None:
    assert validate_safe_name("phase2a5_surge_study", label="dir") == "phase2a5_surge_study"
    assert validate_safe_name("v20261223-p2", label="ver") == "v20261223-p2"
    for bad in ("", ".", "..", "../evil", "a/b", "a\\b", "foo.bar", "x;rm -rf"):
        with pytest.raises(ValueError):
            validate_safe_name(bad, label="test")


def test_build_action_steps_allowlist_and_guards(tmp_path: Path) -> None:
    repo = _seed_workspace(tmp_path)
    with pytest.raises(ValueError, match="Unsupported action"):
        build_action_steps("rm_rf", {}, repo_root=repo)

    with pytest.raises(ValueError, match="Invalid output_dir"):
        build_action_steps("run_surge_study", {"output_dir": ".."}, repo_root=repo)

    with pytest.raises(ValueError, match="Invalid start"):
        build_action_steps("backfill_bars", {"source": "tencent", "start": "2020/01/01"}, repo_root=repo)

    with pytest.raises(ValueError, match="must be in"):
        build_action_steps("daily_scan_only", {"horizon": 999}, repo_root=repo)

    # Existing version cannot be overwritten silently without overwrite=True.
    with pytest.raises(ValueError, match="already exists"):
        build_action_steps(
            "daily_sync_and_scan",
            {"lookback_days": 7, "dataset_version": "v20261223_p2"},
            repo_root=repo,
        )

    steps = build_action_steps(
        "daily_sync_and_scan",
        {"lookback_days": 7},
        repo_root=repo,
    )
    assert len(steps) == 8
    assert all(isinstance(argv, list) and "hkrocket.cli" in argv for _, argv in steps)
    export_step = steps[6][1]
    assert "--overwrite" not in export_step

    steps_ow = build_action_steps(
        "export_bundle",
        {"dataset_version": "v20261223_p2", "overwrite": True},
        repo_root=repo,
    )
    assert "--overwrite" in steps_ow[-1][1]

    study_steps = build_action_steps(
        "run_surge_study",
        {"dataset_version": "v20261223_p2", "output_dir": "", "horizons": "10,20"},
        repo_root=repo,
    )
    assert len(study_steps) == 1
    assert "surge-study" in study_steps[0][1]
    assert "--horizons" in study_steps[0][1]
    assert "phase2a5_surge_study_" in study_steps[0][0]


def test_job_manager_single_active_lock_and_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jm = JobManager(tmp_path)
    monkeypatch.setattr(
        "hkrocket.web.jobs.build_action_steps",
        lambda action, params, **_: [("sleep", [sys.executable, "-c", "import time; print('tick'); time.sleep(0.35)"])],
    )
    rec1 = jm.submit("sync_universe", {})
    assert rec1["status"] in ("queued", "running")
    with pytest.raises(RuntimeError, match="already running"):
        jm.submit("sync_factors", {})

    deadline = time.time() + 5.0
    final = rec1
    while time.time() < deadline:
        final = jm.get_job(rec1["job_id"]) or {}
        if final.get("status") in ("succeeded", "failed", "canceled"):
            break
        time.sleep(0.05)

    assert final["status"] == "succeeded"
    assert any("tick" in line for line in final["logs"])
    assert jm.active_job() is None


def test_job_manager_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jm = JobManager(tmp_path)
    monkeypatch.setattr(
        "hkrocket.web.jobs.build_action_steps",
        lambda action, params, **_: [("long", [sys.executable, "-c", "import time; time.sleep(10)"])],
    )
    rec = jm.submit("sync_universe", {})
    time.sleep(0.15)
    jm.cancel(rec["job_id"])
    deadline = time.time() + 5.0
    final = rec
    while time.time() < deadline:
        final = jm.get_job(rec["job_id"]) or {}
        if final.get("status") == "canceled":
            break
        time.sleep(0.05)
    assert final["status"] == "canceled"


def test_cli_serve_parser_and_help() -> None:
    parser = build_parser()
    args = parser.parse_args(["serve", "--port", "8123", "--repo-root", "."])
    assert args.command == "serve"
    assert args.port == 8123
    assert args.host == "127.0.0.1"
    help_text = parser.format_help()
    assert "serve" in help_text


def _http_req(url: str, *, method: str = "GET", body: dict | None = None, headers: dict | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def test_http_server_endpoints_and_security(tmp_path: Path) -> None:
    repo = _seed_workspace(tmp_path)
    httpd, _ = create_server(repo, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, html = _http_req(f"{base}/")
        assert code == 200 and "HK QUANT" in html

        code, raw = _http_req(f"{base}/api/health")
        assert code == 200 and json.loads(raw)["ok"] is True

        code, raw = _http_req(f"{base}/api/workspace")
        ws = json.loads(raw)
        assert code == 200
        assert ws["bundles"][0]["version"] == "v20261223_p2"
        assert ws["study_dirs"][0]["name"] == "phase2a5_surge_study"
        assert ws["study_dirs"][0]["has_2a5"] is True
        assert ws["daily_monitor"]["ledger_rows"] == 1

        code, raw = _http_req(f"{base}/api/study-bundle?dir=phase2a5_surge_study")
        bundle = json.loads(raw)
        assert code == 200
        assert "ablation_abcd.csv" in bundle["files"]
        assert "daily_scan_latest.csv" in bundle["daily_files"]
        assert "00517" in bundle["daily_files"]["daily_scan_latest.csv"]

        # Traversal and non-allowlisted file blocked
        code, _ = _http_req(f"{base}/api/files?dir=..&name=ablation_abcd.csv")
        assert code == 400
        code, _ = _http_req(f"{base}/api/files?dir=phase2a5_surge_study&name=secret.txt")
        assert code == 400
        code, _ = _http_req(f"{base}/../pyproject.toml")
        assert code in (400, 403, 404)

        # Notes & manual paper persistence
        code, _ = _http_req(
            f"{base}/api/notes",
            method="POST",
            body={"key": "00517", "value": "watch breakout"},
            headers={"Origin": f"http://127.0.0.1:{port}"},
        )
        assert code == 200

        code, _ = _http_req(
            f"{base}/api/manual-paper",
            method="POST",
            body={"key": "2026-12-22_00517", "observed_price": "7.55", "spread_pct": "0.3", "status": "观察中"},
            headers={"Origin": f"http://127.0.0.1:{port}"},
        )
        assert code == 200

        code, raw = _http_req(f"{base}/api/paper-ledger")
        pl = json.loads(raw)
        assert code == 200
        assert pl["ledger"][0]["stock_code"] == "00517"
        assert pl["notes"]["00517"] == "watch breakout"
        assert pl["manual_observations"]["2026-12-22_00517"]["spread_pct"] == "0.3"

        # Cross-origin, cross-port loopback Origin, and non-loopback Host POST rejected
        code, _ = _http_req(
            f"{base}/api/notes",
            method="POST",
            body={"key": "00517", "value": "evil"},
            headers={"Origin": "https://evil.example"},
        )
        assert code == 403

        code, _ = _http_req(
            f"{base}/api/notes",
            method="POST",
            body={"key": "00517", "value": "evil_port"},
            headers={"Origin": f"http://127.0.0.1:{port + 1}"},
        )
        assert code == 403

        code, _ = _http_req(
            f"{base}/api/notes",
            method="POST",
            body={"key": "00517", "value": "evil_host"},
            headers={"Host": "evil.example"},
        )
        assert code == 403

        # Invalid job action returns 400
        code, _ = _http_req(
            f"{base}/api/jobs/run",
            method="POST",
            body={"action": "arbitrary_shell", "params": {}},
        )
        assert code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
