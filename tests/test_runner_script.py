from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path


def _prepare_stub_repo(tmp_path: Path, *, include_ruff: bool = True, fail_source: str = "yahoo") -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    fake_repo = tmp_path / "repo"
    scripts_dir = fake_repo / "scripts"
    bin_dir = fake_repo / ".venv" / "bin"
    scripts_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)

    shutil.copy2(repo_root / "scripts" / "run_full_local.sh", scripts_dir / "run_full_local.sh")
    (scripts_dir / "run_full_local.sh").chmod(0o755)

    # Stub python in .venv/bin so the runner executes offline without triggering pip install.
    py_stub = bin_dir / "python"
    py_stub.write_text(
        """#!/usr/bin/env bash
if [ "$1" = "-c" ]; then
  case "$2" in
    *"sys.version_info >= (3, 10)"*) exit 0 ;;
    *"sys.version_info.major"*) echo "3.12.0"; exit 0 ;;
    *"find_spec"*) echo ""; exit 0 ;;
    *"disk_usage"*) echo "50.0"; exit 0 ;;
    *"MIN_FREE_GB"*|*"float('50.0')"*) echo "0"; exit 0 ;;
    *"ZoneInfo"*) echo "2026-12-22"; exit 0 ;;
    *"timedelta"*) echo "2026-12-12"; exit 0 ;;
  esac
fi
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
  exit 0
fi
if [[ "$1" == *"deep_audit_offline.py" ]]; then
  if [ "${FAIL_DEEP_AUDIT:-0}" = "1" ]; then
    echo "simulated deep audit hard failure" >&2
    exit 2
  fi
  echo "ok: deep_audit_offline.py $*"
  exit 0
fi
# verify_architecture heredoc reads stdin and returns 0 (all invariants pass).
if [ "$1" = "-" ]; then
  cat >/dev/null
  echo "[RESULT] stubbed invariants passed"
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    py_stub.chmod(py_stub.stat().st_mode | stat.S_IXUSR)

    hk_stub = bin_dir / "hkrocket"
    hk_stub.write_text(
        f"""#!/usr/bin/env bash
args="$*"
if [[ "$args" == *"backfill-bars --source {fail_source}"* ]]; then
  echo "simulated throttle for {fail_source}" >&2
  exit 2
fi
if [ -n "${{FAIL_REQUIRED_CMD:-}}" ] && [[ "$args" == *"$FAIL_REQUIRED_CMD"* ]]; then
  echo "simulated required failure: $args" >&2
  exit 2
fi
echo "ok: $args"
exit 0
""",
        encoding="utf-8",
    )
    hk_stub.chmod(hk_stub.stat().st_mode | stat.S_IXUSR)

    if include_ruff:
        for tool in ("ruff", "pytest"):
            t = bin_dir / tool
            t.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            t.chmod(t.stat().st_mode | stat.S_IXUSR)

    return fake_repo


def test_runner_returns_exit_code_2_on_partial_backfill_failure(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=True, fail_source="yahoo")
    env = os.environ.copy()
    env.update({
        "STAGE": "smoke",
        "SKIP_YAHOO": "0",
        "RUN_CHECKS": "1",
        "USE_CAFFEINATE": "0",
    })
    res = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 2, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "最终退出码: 2" in res.stdout


def test_runner_fails_when_run_checks_enabled_and_ruff_missing(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=False, fail_source="none")
    env = os.environ.copy()
    env.update({
        "STAGE": "smoke",
        "RUN_CHECKS": "1",
        "USE_CAFFEINATE": "0",
    })
    res = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 1, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "缺少 ruff" in res.stdout


def test_runner_normalizes_required_downstream_exit_2_to_1(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=True, fail_source="none")
    env = os.environ.copy()
    env.update({
        "STAGE": "downstream",
        "RUN_CHECKS": "0",
        "USE_CAFFEINATE": "0",
        "FAIL_REQUIRED_CMD": "reconcile-bars",
    })
    res = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 1, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "运行结束" in res.stdout
    assert "最终退出码: 1" in res.stdout


def test_runner_normalizes_status_failure_exit_2_to_1(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=True, fail_source="none")
    env = os.environ.copy()
    env.update({
        "STAGE": "status",
        "RUN_CHECKS": "0",
        "USE_CAFFEINATE": "0",
        "FAIL_REQUIRED_CMD": "status",
    })
    res = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 1, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "运行结束" in res.stdout
    assert "最终退出码: 1" in res.stdout


def test_runner_normalizes_sync_universe_failure_exit_2_to_1(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=True, fail_source="none")
    env = os.environ.copy()
    env.update({
        "STAGE": "smoke",
        "RUN_CHECKS": "0",
        "USE_CAFFEINATE": "0",
        "FAIL_REQUIRED_CMD": "sync-universe",
    })
    res = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 1, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "运行结束" in res.stdout
    assert "最终退出码: 1" in res.stdout


def test_runner_normalizes_preflight_ruff_exit_2_to_1(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=True, fail_source="none")
    ruff_stub = fake_repo / ".venv" / "bin" / "ruff"
    ruff_stub.write_text("#!/usr/bin/env bash\necho 'simulated ruff error' >&2\nexit 2\n", encoding="utf-8")
    env = os.environ.copy()
    env.update({
        "STAGE": "smoke",
        "RUN_CHECKS": "1",
        "USE_CAFFEINATE": "0",
    })
    res = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 1, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "运行结束" in res.stdout
    assert "最终退出码: 1" in res.stdout


def test_runner_normalizes_preflight_pip_install_failure_to_1(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=True, fail_source="none")
    py_stub = fake_repo / ".venv" / "bin" / "python"
    txt = py_stub.read_text(encoding="utf-8").replace(
        'if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then\n  exit 0\nfi',
        'if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then\n  echo "simulated pip failure" >&2\n  exit 2\nfi',
    )
    py_stub.write_text(txt, encoding="utf-8")
    env = os.environ.copy()
    env.update({
        "STAGE": "smoke",
        "FORCE_INSTALL": "1",
        "RUN_CHECKS": "1",
        "USE_CAFFEINATE": "0",
    })
    res = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 1, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "运行结束" in res.stdout
    assert "最终退出码: 1" in res.stdout


def test_runner_deep_audit_stage_normalizes_exit_code(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=True, fail_source="none")
    ok_env = os.environ.copy()
    ok_env.update({
        "STAGE": "deep_audit",
        "RUN_CHECKS": "0",
        "USE_CAFFEINATE": "0",
    })
    res_ok = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=ok_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_ok.returncode == 0, f"stdout={res_ok.stdout}\nstderr={res_ok.stderr}"
    assert "ok: deep_audit_offline.py" in res_ok.stdout
    assert "最终退出码: 0" in res_ok.stdout

    fail_env = ok_env.copy()
    fail_env["FAIL_DEEP_AUDIT"] = "1"
    res_fail = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=fail_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_fail.returncode == 1, f"stdout={res_fail.stdout}\nstderr={res_fail.stderr}"
    assert "运行结束" in res_fail.stdout
    assert "最终退出码: 1" in res_fail.stdout


def test_runner_downstream_ordinary_only_forwards_flag(tmp_path):
    fake_repo = _prepare_stub_repo(tmp_path, include_ruff=True, fail_source="none")
    env = os.environ.copy()
    env.update({
        "STAGE": "downstream",
        "POLICY_VERSION": "policy_v2",
        "ORDINARY_ONLY": "1",
        "RUN_CHECKS": "0",
        "USE_CAFFEINATE": "0",
    })
    res = subprocess.run(
        ["bash", str(fake_repo / "scripts" / "run_full_local.sh")],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "ok: reconcile-bars --ordinary-only --start" in res.stdout
    assert "--policy-version policy_v2 --build-canonical" in res.stdout
    assert "ok: build-features --source canonical --policy-version policy_v2 --ordinary-only" in res.stdout
    assert "ok: build-labels --source canonical --policy-version policy_v2 --horizons 10,20,30 --ordinary-only" in res.stdout

