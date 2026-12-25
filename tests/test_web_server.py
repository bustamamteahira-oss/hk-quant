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
    hkex_step = steps[2][1]
    assert "sync-hkex-quotations" in hkex_step
    assert "--start" in hkex_step and "--end" in hkex_step
    export_step = steps[6][1]
    assert "--overwrite" not in export_step

    q_steps = build_action_steps("sync_hkex_quotations", {}, repo_root=repo)
    assert len(q_steps) == 1
    assert "--start" in q_steps[0][1] and "--end" in q_steps[0][1]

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

    mc_steps = build_action_steps(
        "run_monte_carlo",
        {"dataset_version": "v20261223_p2", "n_signals": 2000, "n_exits": 50},
        repo_root=repo,
    )
    assert len(mc_steps) == 1
    assert "monte-carlo" in mc_steps[0][1]
    assert "100,000" in mc_steps[0][0]
    assert "monte_carlo_" in mc_steps[0][0]
    with pytest.raises(ValueError, match="must be in"):
        build_action_steps("run_monte_carlo", {"dataset_version": "v20261223_p2", "n_exits": 999}, repo_root=repo)

    touch_steps = build_action_steps(
        "run_touch_study",
        {"dataset_version": "v20261223_p2", "n_signals": 5000, "horizons": "3,5,10", "targets": "0.12,0.15"},
        repo_root=repo,
    )
    assert len(touch_steps) == 1
    assert "touch-study" in touch_steps[0][1]
    assert "30,000" in touch_steps[0][0]
    assert "touch_study_" in touch_steps[0][0]
    with pytest.raises(ValueError, match="Invalid targets"):
        build_action_steps("run_touch_study", {"dataset_version": "v20261223_p2", "targets": "bad"}, repo_root=repo)
    with pytest.raises(ValueError, match="Invalid horizons"):
        build_action_steps("run_touch_study", {"dataset_version": "v20261223_p2", "horizons": "3;rm -rf /"}, repo_root=repo)

    pb_steps = build_action_steps(
        "run_pullback_study",
        {"dataset_version": "v20261223_p2", "cooldown": 10},
        repo_root=repo,
    )
    assert len(pb_steps) == 1
    assert "pullback-study" in pb_steps[0][1]
    assert "pullback_study_" in pb_steps[0][0]
    with pytest.raises(ValueError, match="Invalid output_dir"):
        build_action_steps("run_pullback_study", {"dataset_version": "v20261223_p2", "output_dir": "../bad"}, repo_root=repo)

    ml_steps = build_action_steps(
        "run_ml_alpha",
        {"dataset_version": "v20261223_p2", "horizon": 20, "n_folds": 3},
        repo_root=repo,
    )
    assert len(ml_steps) == 1
    assert "ml-alpha" in ml_steps[0][1]
    assert "--backend" in ml_steps[0][1] and "all" in ml_steps[0][1]
    assert "ml_alpha_" in ml_steps[0][0]
    ml_ens = build_action_steps(
        "run_ml_alpha",
        {"dataset_version": "v20261223_p2", "backend": "ensemble"},
        repo_root=repo,
    )
    assert "--backend" in ml_ens[0][1] and "ensemble" in ml_ens[0][1]
    with pytest.raises(ValueError, match="Invalid backend"):
        build_action_steps("run_ml_alpha", {"dataset_version": "v20261223_p2", "backend": "evil_shell"}, repo_root=repo)
    with pytest.raises(ValueError, match="must be in"):
        build_action_steps("run_ml_alpha", {"dataset_version": "v20261223_p2", "horizon": 999}, repo_root=repo)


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

        # Invalid stock code returns 400
        code, _ = _http_req(f"{base}/api/fundamentals?codes=badcode")
        assert code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_tencent_hk_fundamentals_parser_and_api_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hkrocket.providers.tencent_fundamentals import normalize_hk_codes, parse_tencent_hk_quote_text

    assert normalize_hk_codes(["517", "00517", "00700"]) == ["00517", "00700"]
    with pytest.raises(ValueError):
        normalize_hk_codes(["HK00517"])

    # Synthetic 78-field Tencent HK response matching verified indices.
    f = [""] * 78
    f[1] = "中远海运国际"
    f[2] = "00517"
    f[3] = "7.675"
    f[4] = "7.510"
    f[5] = "7.520"
    f[6] = "1234567"
    f[30] = "2026/12/23 16:08:14"
    f[32] = "2.20"
    f[33] = "7.720"
    f[34] = "7.480"
    f[37] = "9382710.5"
    f[39] = "14.59"
    f[44] = "112.5133"
    f[46] = "COSCO SHIP INTL"
    f[47] = "8.08"
    f[48] = "7.750"
    f[49] = "4.890"
    f[57] = "14.62"
    f[58] = "1.40"
    f[60] = "2000"
    f[72] = "0.620"
    f[75] = "HKD"
    from datetime import datetime, timezone

    raw = 'v_r_hk00517="' + "~".join(f) + '";\n'
    parsed = parse_tencent_hk_quote_text(raw, fetched_at=datetime.now(timezone.utc).isoformat())
    item = parsed["00517"]
    assert item["name_zh"] == "中远海运国际"
    assert item["quote_prev_close"] == pytest.approx(7.510)
    assert item["quote_open"] == pytest.approx(7.520)
    assert item["quote_high"] == pytest.approx(7.720)
    assert item["quote_low"] == pytest.approx(7.480)
    assert item["quote_volume"] == pytest.approx(1234567.0)
    assert item["quote_amount"] == pytest.approx(9382710.5)
    assert item["pe_ttm"] == pytest.approx(14.62)
    assert item["pe_static"] == pytest.approx(14.59)
    assert item["pb"] == pytest.approx(1.40)
    assert item["dividend_yield_pct"] == pytest.approx(8.08)
    assert item["market_cap_hkd_yi"] == pytest.approx(112.5133)
    assert item["board_lot"] == 2000
    assert item["xueqiu_url"] == "https://xueqiu.com/S/00517"

    # Server caches fetched snapshot and serves from cache on repeat requests.
    calls = {"n": 0}

    def _fake_fetch(codes: list[str]) -> dict:
        calls["n"] += 1
        return {c: {**item, "stock_code": c, "xueqiu_url": f"https://xueqiu.com/S/{c}"} for c in codes}

    monkeypatch.setattr("hkrocket.web.server.fetch_tencent_hk_fundamentals", _fake_fetch)
    repo = _seed_workspace(tmp_path)
    httpd, _ = create_server(repo, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        code, body = _http_req(f"http://127.0.0.1:{port}/api/fundamentals?codes=00517")
        data = json.loads(body)
        assert code == 200
        assert data["fetched"] == 1
        assert data["items"]["00517"]["name_zh"] == "中远海运国际"
        assert calls["n"] == 1

        # Second call hits TTL cache (0 upstream fetches).
        code, body = _http_req(f"http://127.0.0.1:{port}/api/fundamentals?codes=00517")
        data2 = json.loads(body)
        assert code == 200
        assert data2["fetched"] == 0
        assert calls["n"] == 1

        # Force refresh fetches again.
        code, _ = _http_req(f"http://127.0.0.1:{port}/api/fundamentals?codes=00517&refresh=1")
        assert code == 200
        assert calls["n"] == 2
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_custom_eval_api_validation_and_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _seed_workspace(tmp_path)

    def _fake_eval(bundle_dir: Path, ledger_path: Path, *, horizon: int, profit_take: float, stop_loss: float | None = None) -> dict:
        assert horizon == 5
        assert profit_take == pytest.approx(0.05)
        assert stop_loss is None
        return {
            "horizon": horizon,
            "profit_take": profit_take,
            "stop_loss": stop_loss,
            "dataset_version": bundle_dir.name,
            "data_as_of": "2026-12-23",
            "evaluated_count": 1,
            "rows": {"2026-12-10|00517|10|0.1500|-0.1500": {"horizon": 5, "profit_take": 0.05, "stop_loss": None, "tb_status": "complete_upper_hit"}},
        }

    monkeypatch.setattr("hkrocket.web.server.evaluate_ledger_custom_params", _fake_eval)
    httpd, _ = create_server(repo, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        code, _ = _http_req(f"{base}/api/custom-eval", method="POST", body={"profit_take_pct": 5, "horizon": 0})
        assert code == 400
        code, _ = _http_req(f"{base}/api/custom-eval", method="POST", body={"profit_take_pct": 0.1, "horizon": 5})
        assert code == 400
        code, body = _http_req(
            f"{base}/api/custom-eval",
            method="POST",
            body={"profit_take_pct": 5, "horizon": 5, "stop_loss_pct": None, "dataset_version": "v20261223_p2"},
        )
        assert code == 200
        payload = json.loads(body)
        assert payload["evaluated_count"] == 1
        assert payload["rows"]["2026-12-10|00517|10|0.1500|-0.1500"]["tb_status"] == "complete_upper_hit"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_job_manager_cancel_before_step_no_deadlock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jm = JobManager(tmp_path)
    monkeypatch.setattr(
        "hkrocket.web.jobs.build_action_steps",
        lambda action, params, **_: [
            ("step1", [sys.executable, "-c", "import time; time.sleep(0.25)"]),
            ("step2", [sys.executable, "-c", "import time; time.sleep(10)"]),
        ],
    )
    rec = jm.submit("sync_universe", {})
    jm.cancel(rec["job_id"])
    deadline = time.time() + 5.0
    final = rec
    while time.time() < deadline:
        final = jm.get_job(rec["job_id"]) or {}
        if final.get("status") in ("succeeded", "failed", "canceled"):
            break
        time.sleep(0.05)
    assert final["status"] == "canceled"
    assert jm.active_job() is None


def test_http_v3_bars_clear_host_and_post_fundamentals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date, datetime, timedelta, timezone

    import pandas as pd

    repo = _seed_workspace(tmp_path)
    bdir = repo / "dist" / "hk_market_data" / "v20261223_p2"
    start_d = date(2026, 9, 1)
    dates = [start_d + timedelta(days=i) for i in range(70)]
    bars_df = pd.DataFrame([
        {
            "stock_code": "00517",
            "trade_date": d.isoformat(),
            "open": 10.0 + i * 0.05,
            "high": 10.3 + i * 0.05,
            "low": 9.8 + i * 0.05,
            "close": 10.1 + i * 0.05,
            "volume": 100000.0 + i * 1000.0,
            "amount": 1010000.0 + i * 15000.0,
        }
        for i, d in enumerate(dates)
    ])
    bars_df.to_parquet(bdir / "daily_bars_tr_verified.parquet", index=False)

    daily_dir = repo / "reports" / "daily_monitor"
    sig_d = dates[-10].isoformat()
    ent_d = dates[-9].isoformat()
    ext_d = dates[-4].isoformat()
    (daily_dir / "paper_track_ledger.csv").write_text(
        "signal_date,entry_date,tb_exit_date,stock_code,rules_triggered,tb_status,gross_return_so_far\n"
        f"{sig_d},{ent_d},{ext_d},00517,G_HYBRID_FRESH_IGNITION,complete_upper_hit,0.15\n",
        encoding="utf-8",
    )
    (daily_dir / "fundamentals_cache.json").write_text(
        json.dumps({"00517": {"name_zh": "中远海运国际", "fetched_at": datetime.now(timezone.utc).isoformat()}}),
        encoding="utf-8",
    )
    pb_dir = repo / "reports" / "pullback_study_demo"
    pb_dir.mkdir(parents=True)
    (pb_dir / "pullback_comparison.csv").write_text("rule,entry_mode\nG_HYBRID_FRESH_IGNITION,C_dryup_reclaim\n", encoding="utf-8")
    (pb_dir / "pullback_summary.json").write_text(json.dumps({"schema_version": "pullback_study_v2_4_causal_limit_audited", "rules_evaluated": ["G"]}), encoding="utf-8")
    ml_dir = repo / "reports" / "ml_alpha_demo"
    ml_dir.mkdir(parents=True)
    (ml_dir / "ml_alpha_summary.json").write_text(
        json.dumps({
            "schema_version": "ml_alpha_v2_ensemble_mtm_audited",
            "backend": "ensemble",
            "models_run": ["sklearn", "numpy_linear"],
            "mtm_mode": "daily_close_tr_verified",
            "oos_audit_trade_count": 12,
            "mean_rank_ic": 0.08,
            "top1pct_surge_capture_rate": 0.35,
        }),
        encoding="utf-8",
    )
    (ml_dir / "ml_oos_trades.csv").write_text("stock_code,gross_return\n00517,0.25\n", encoding="utf-8")
    (ml_dir / "ml_daily_attribution.csv").write_text("trade_date,daily_ret,top_contrib_code\n2026-01-02,0.05,00517\n", encoding="utf-8")
    (ml_dir / "ml_daily_position_pnl.csv").write_text(
        "trade_date,strategy,stock_code,exit_reason,pnl_contrib_ret\n"
        "2026-01-02,ML_TopK_Chandelier,00517,chandelier_stop,0.05\n"
        "2026-01-03,Rule_G_FixedTB,00939,timeout,0.02\n",
        encoding="utf-8",
    )
    (ml_dir / "ml_data_exclusion_audit.csv").write_text("dimension,segment,pool_rows\noverall,all_pool,100\n", encoding="utf-8")
    (ml_dir / "ml_liquidity_tiers.csv").write_text("liquidity_tier,model\nliq_1m,ensemble\n", encoding="utf-8")

    chunk_sizes: list[int] = []

    def _fake_fetch(codes: list[str]) -> dict:
        chunk_sizes.append(len(codes))
        now_iso = datetime.now(timezone.utc).isoformat()
        return {c: {"stock_code": c, "name_zh": f"股{c}", "fetched_at": now_iso, "xueqiu_url": f"https://xueqiu.com/S/{c}"} for c in codes}

    monkeypatch.setattr("hkrocket.web.server.fetch_tencent_hk_fundamentals", _fake_fetch)

    httpd, _ = create_server(repo, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Security headers on static HTML
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("Referrer-Policy") == "no-referrer"
            assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"

        # Non-loopback Host rejected on GET too
        code, _ = _http_req(f"{base}/api/health", headers={"Host": "evil.example"})
        assert code == 403

        # Workspace discovers pullback_dirs and ml_dirs
        code, raw = _http_req(f"{base}/api/workspace")
        ws = json.loads(raw)
        assert code == 200
        assert ws["pullback_dirs"][0]["name"] == "pullback_study_demo"
        assert ws["ml_dirs"][0]["name"] == "ml_alpha_demo"
        assert ws["ml_dirs"][0]["models_run"] == ["sklearn", "numpy_linear"]
        assert ws["ml_dirs"][0]["mtm_mode"] == "daily_close_tr_verified"

        code, raw = _http_req(f"{base}/api/study-bundle?dir=ml_alpha_demo")
        assert code == 200
        ml_bundle = json.loads(raw)
        assert "ml_oos_trades.csv" in ml_bundle["files"]
        assert "ml_daily_attribution.csv" in ml_bundle["files"]
        assert "ml_daily_position_pnl.csv" in ml_bundle["files"]
        assert "ml_data_exclusion_audit.csv" in ml_bundle["files"]
        assert "ml_liquidity_tiers.csv" in ml_bundle["files"]

        code, raw = _http_req(f"{base}/api/ml-position-pnl?dir=ml_alpha_demo&strategy=Rule_G_FixedTB&q=00939")
        assert code == 200
        pnl_j = json.loads(raw)
        assert pnl_j["total_rows"] == 2
        assert pnl_j["matched_rows"] == 1
        assert pnl_j["rows"][0]["stock_code"] == "00939"
        p1_code, p1_raw = _http_req(f"{base}/api/ml-position-pnl?dir=ml_alpha_demo&offset=0&limit=1")
        p2_code, p2_raw = _http_req(f"{base}/api/ml-position-pnl?dir=ml_alpha_demo&offset=1&limit=1")
        assert p1_code == 200 and p2_code == 200
        p1, p2 = json.loads(p1_raw), json.loads(p2_raw)
        assert p1["total_rows"] == 2 and p1["matched_rows"] == 2 and p1["offset"] == 0 and p1["limit"] == 1
        assert p2["total_rows"] == 2 and p2["matched_rows"] == 2 and p2["offset"] == 1 and p2["limit"] == 1
        assert p1["rows"][0]["stock_code"] != p2["rows"][0]["stock_code"]
        bad_code, _ = _http_req(f"{base}/api/ml-position-pnl?dir=..")
        assert bad_code == 400

        # /api/paper-ledger includes daily_scan
        code, raw = _http_req(f"{base}/api/paper-ledger")
        pl = json.loads(raw)
        assert code == 200
        assert pl["daily_scan"][0]["stock_code"] == "00517"

        # /api/bars returns OHLCV + MA5/MA20/MA60 + paper-track markers + cached name_zh
        code, raw = _http_req(f"{base}/api/bars?code=517&days=60")
        bdata = json.loads(raw)
        assert code == 200
        assert bdata["code"] == "00517"
        assert bdata["name_zh"] == "中远海运国际"
        assert bdata["price_basis"] == "tr_verified"
        assert len(bdata["bars"]) == 60
        assert bdata["bars"][-1]["ma5"] is not None
        assert bdata["bars"][-1]["ma20"] is not None
        assert bdata["bars"][-1]["ma60"] is not None
        assert len(bdata["markers"]) == 1
        assert bdata["markers"][0]["exit_date"] == ext_d

        # POST /api/manual-paper/clear persists {}
        code, _ = _http_req(
            f"{base}/api/manual-paper",
            method="POST",
            body={"key": "k1", "spread_pct": "0.2"},
            headers={"Origin": f"http://127.0.0.1:{port}"},
        )
        assert code == 200
        code, _ = _http_req(
            f"{base}/api/manual-paper/clear",
            method="POST",
            body={},
            headers={"Origin": f"http://127.0.0.1:{port}"},
        )
        assert code == 200
        assert json.loads((daily_dir / "manual_observations.json").read_text(encoding="utf-8")) == {}

        # POST /api/fundamentals chunks >200 codes into batches of 200
        codes_205 = [f"{i:05d}" for i in range(1, 206)]
        code, raw = _http_req(
            f"{base}/api/fundamentals",
            method="POST",
            body={"codes": codes_205, "refresh": True},
            headers={"Origin": f"http://127.0.0.1:{port}"},
        )
        fdata = json.loads(raw)
        assert code == 200
        assert fdata["requested"] == 205
        assert fdata["fetched"] == 205
        assert chunk_sizes == [200, 5]
    finally:
        httpd.shutdown()
        httpd.server_close()

