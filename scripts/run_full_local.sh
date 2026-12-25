#!/usr/bin/env bash
# 本地一键全量运行与架构验证脚本（兼容 macOS 默认 bash 3.2 与 Linux bash）
#
# 用法：
#   ./scripts/run_full_local.sh                 # 打开交互式按钮菜单
#   ./scripts/run_full_local.sh smoke           # 10 只试点基准冒烟验证
#   ./scripts/run_full_local.sh batch200        # 200 只分层样本验证
#   ./scripts/run_full_local.sh full            # 2,815 只 ordinary_candidate 全量回补（断点续跑）
#   ./scripts/run_full_local.sh hkex_daily      # 仅归档最近 HKEX 官方报价单（适合 cron/launchd）
#   ./scripts/run_full_local.sh downstream      # 仅重建下游（对账->特征->标签->审计->研究->扫描->校验）
#   ./scripts/run_full_local.sh status          # 仅查看数据库覆盖与架构不变量校验
#   ./scripts/run_full_local.sh dryrun          # 仅预演命令（不联网、不修改数据库）
#   ./scripts/run_full_local.sh deep_audit      # 只读离线深度审计（11项硬不变量+异常CSV+抽检包）
#
# 常用环境变量覆盖：
#   START=2000-01-01 END=2026-12-22 POLICY_VERSION=policy_v1 HORIZONS=10,20,30
#   SAMPLE_SIZE=200 BATCH_SEED=20261222 HKEX_DAYS=65
#   SKIP_UNIVERSE=0 SKIP_HKEX=0 SKIP_YAHOO=0 SKIP_FACTORS=0 RUN_CHECKS=1
#   FORCE_INSTALL=0 CODES_FILE=reports/my_codes.csv ALLOW_UNLISTED=0 CONFIG_PATH=...

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# ------------------------------ 常量与默认值 ------------------------------
STAGE="${1:-${STAGE:-}}"
POLICY_VERSION="${POLICY_VERSION:-policy_v1}"
HORIZONS="${HORIZONS:-10,20,30}"
SAMPLE_SIZE="${SAMPLE_SIZE:-200}"
BATCH_SEED="${BATCH_SEED:-20261222}"
SKIP_UNIVERSE="${SKIP_UNIVERSE:-0}"
SKIP_HKEX="${SKIP_HKEX:-0}"
SKIP_FACTORS="${SKIP_FACTORS:-0}"
FORCE_INSTALL="${FORCE_INSTALL:-0}"
ALLOW_UNLISTED="${ALLOW_UNLISTED:-0}"
ORDINARY_ONLY="${ORDINARY_ONLY:-0}"
CONFIG_PATH="${CONFIG_PATH:-}"
CODES_FILE="${CODES_FILE:-}"
USE_CAFFEINATE="${USE_CAFFEINATE:-1}"
MIN_FREE_GB="${MIN_FREE_GB:-5}"

WARNINGS=()
PARTIAL_FAILURE=0
UNEXPECTED_FAILURE=0
LOG_FILE=""
PYTHON_BIN=""
HKROCKET_BIN=""
RUFF_BIN=""
PYTEST_BIN=""
IS_INTERACTIVE=0

if [ -t 0 ] && [ -t 1 ]; then
  IS_INTERACTIVE=1
fi

# ------------------------------ 输出与日志辅助 ------------------------------
timestamp_utc() {
  date -u +"%Y%m%dT%H%M%SZ"
}

log_msg() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  if [ -n "${LOG_FILE}" ]; then
    printf '%s\n' "${msg}" | tee -a "${LOG_FILE}"
  else
    printf '%s\n' "${msg}"
  fi
}

log_warn() {
  local msg="$*"
  WARNINGS+=("${msg}")
  log_msg "[WARN] ${msg}"
}

init_log_file() {
  mkdir -p "${REPO_ROOT}/reports"
  LOG_FILE="${REPO_ROOT}/reports/full_run_${STAGE}_$(timestamp_utc).log"
  : > "${LOG_FILE}"
  log_msg "日志文件: ${LOG_FILE}"
  log_msg "仓库路径: ${REPO_ROOT}"
  log_msg "运行模式: STAGE=${STAGE} POLICY_VERSION=${POLICY_VERSION} HORIZONS=${HORIZONS}"
}

# 运行命令并同时输出到终端与日志，返回原命令真实退出码（不因非零中断）
run_capture() {
  local rc=0
  local t0
  t0="$(date +%s)"
  local hb_pid=""
  local interval="${HKQ_HEARTBEAT_SEC:-30}"
  if [ "${interval}" -gt 0 ]; then
    (
      s_pid=""
      trap 'if [ -n "${s_pid}" ]; then kill "${s_pid}" 2>/dev/null || true; fi; exit 0' TERM INT
      while true; do
        sleep "${interval}" &
        s_pid=$!
        wait "${s_pid}" 2>/dev/null || exit 0
        s_pid=""
        local now elapsed
        now="$(date +%s)"
        elapsed=$((now - t0))
        printf '[%s] [心跳] 任务仍在运行，已耗时 %ss ...\n' "$(date '+%Y-%m-%d %H:%M:%S')" "${elapsed}" >&2
      done
    ) &
    hb_pid=$!
  fi
  set +e
  "$@" 2>&1 | tee -a "${LOG_FILE}"
  rc=${PIPESTATUS[0]}
  set -e
  if [ -n "${hb_pid}" ]; then
    kill "${hb_pid}" 2>/dev/null || true
    wait "${hb_pid}" 2>/dev/null || true
  fi
  local t1
  t1="$(date +%s)"
  log_msg "    [步骤耗时 $((t1 - t0))s | exit=${rc}]"
  return "${rc}"
}

run_required() {
  local desc="$1"
  shift
  log_msg ">>> ${desc}"
  log_msg "    CMD: $*"
  local rc=0
  run_capture "$@" || rc=$?
  if [ "${rc}" -ne 0 ]; then
    UNEXPECTED_FAILURE=1
    log_msg "[ERROR] ${desc} 失败（原始退出码 ${rc}，归类为硬失败退出码 1）。完整日志见: ${LOG_FILE}"
    return 1
  fi
  return 0
}

run_allow_partial() {
  local desc="$1"
  shift
  log_msg ">>> ${desc}"
  log_msg "    CMD: $*"
  local rc=0
  run_capture "$@" || rc=$?
  if [ "${rc}" -eq 0 ]; then
    return 0
  elif [ "${rc}" -eq 2 ]; then
    PARTIAL_FAILURE=1
    log_warn "${desc} 部分失败或触发限流（退出码 2）。已完成进度已落盘，稍后重跑会自动断点续跑（--retry-failed）。"
    return 0
  else
    UNEXPECTED_FAILURE=1
    log_warn "${desc} 异常退出（退出码 ${rc}），继续执行后续步骤以保留已有验证结果。"
    return 0
  fi
}

# ------------------------------ 交互按钮菜单 ------------------------------
select_stage_menu() {
  cat <<'EOF'

==============================================================
  hk-quant 港股小票点火引擎 — 本地运行菜单
==============================================================
  1) 冒烟测试 (smoke)      10 只试点基准，2024-01-01 ~ 今天，约 1-3 分钟
  2) 分层抽样 (batch200)   200 只分层普通股 (seed=20261222)，约 15-30 分钟
  3) 全量验证 (full)       2,815 只 ordinary_candidate，断点续跑，约 4-8 小时
  4) 每日归档 (hkex_daily) 仅归档最近 7 天 HKEX 官方报价单，约 20 秒
  5) 重建下游 (downstream) 不联网：对账->特征->标签->审计->研究->扫描->校验
  6) 查看状态 (status)     查看数据库覆盖与 9 项架构不变量校验
  7) 预演命令 (dryrun)     仅检查命令与规模，不联网不改库
  8) 深度体检 (deep_audit) 只读深度审计：11 项硬不变量+异常 CSV+外审抽检包
  9) 退出
--------------------------------------------------------------
EOF
  printf '请输入选项编号 [1-9]: '
  local choice=""
  IFS= read -r choice || exit 0
  case "${choice}" in
    1) STAGE="smoke" ;;
    2) STAGE="batch200" ;;
    3) STAGE="full" ;;
    4) STAGE="hkex_daily" ;;
    5) STAGE="downstream" ;;
    6) STAGE="status" ;;
    7) STAGE="dryrun" ;;
    8) STAGE="deep_audit" ;;
    9|q|Q) echo "已退出。"; exit 0 ;;
    *) echo "无效选项: ${choice}" >&2; exit 1 ;;
  esac
}

if [ -z "${STAGE}" ]; then
  if [ "${IS_INTERACTIVE}" -eq 1 ]; then
    select_stage_menu
  else
    echo "非交互模式下必须传入 STAGE（smoke|batch200|full|hkex_daily|downstream|status|dryrun|deep_audit）。" >&2
    exit 1
  fi
fi

case "${STAGE}" in
  smoke|batch200|full|hkex_daily|downstream|status|dryrun|deep_audit) ;;
  *)
    echo "不支持的 STAGE: ${STAGE}" >&2
    echo "可选值: smoke | batch200 | full | hkex_daily | downstream | status | dryrun | deep_audit" >&2
    exit 1
    ;;
esac

export PYTHONUNBUFFERED=1

# 按模式设置默认参数（允许通过环境变量覆盖）
case "${STAGE}" in
  smoke)
    START="${START:-2024-01-01}"
    HKEX_DAYS="${HKEX_DAYS:-10}"
    SKIP_YAHOO="${SKIP_YAHOO:-0}"
    RUN_CHECKS="${RUN_CHECKS:-1}"
    ;;
  batch200)
    START="${START:-2020-01-01}"
    HKEX_DAYS="${HKEX_DAYS:-65}"
    if [ -z "${SKIP_YAHOO+x}" ]; then
      if [ "${IS_INTERACTIVE}" -eq 1 ]; then
        printf '是否同时测试 Yahoo Finance (家庭宽带通常可用，遇 429 会自动熔断继续)? [y/N]: '
        IFS= read -r ans || ans=""
        case "${ans}" in
          y|Y|yes|YES) SKIP_YAHOO=0 ;;
          *) SKIP_YAHOO=1 ;;
        esac
      else
        SKIP_YAHOO=1
      fi
    fi
    RUN_CHECKS="${RUN_CHECKS:-1}"
    ;;
  full)
    START="${START:-2020-01-01}"
    HKEX_DAYS="${HKEX_DAYS:-65}"
    if [ -z "${SKIP_YAHOO+x}" ]; then
      if [ "${IS_INTERACTIVE}" -eq 1 ]; then
        printf '全量 2,815 只是否同时回补 Yahoo Finance (会额外增加约 2 小时，遇 429 自动熔断)? [y/N]: '
        IFS= read -r ans || ans=""
        case "${ans}" in
          y|Y|yes|YES) SKIP_YAHOO=0 ;;
          *) SKIP_YAHOO=1 ;;
        esac
      else
        SKIP_YAHOO=1
      fi
    fi
    RUN_CHECKS="${RUN_CHECKS:-1}"
    ;;
  hkex_daily)
    START="${START:-2024-01-01}"
    HKEX_DAYS="${HKEX_DAYS:-7}"
    SKIP_YAHOO="${SKIP_YAHOO:-1}"
    RUN_CHECKS="${RUN_CHECKS:-0}"
    ;;
  downstream|status|dryrun|deep_audit)
    START="${START:-2020-01-01}"
    HKEX_DAYS="${HKEX_DAYS:-65}"
    SKIP_YAHOO="${SKIP_YAHOO:-1}"
    RUN_CHECKS="${RUN_CHECKS:-0}"
    ;;
esac

# macOS 长任务防休眠包装
if [ "${USE_CAFFEINATE}" = "1" ] && [ "${CAFFEINATED:-0}" != "1" ] && command -v caffeinate >/dev/null 2>&1; then
  if [ "${STAGE}" = "batch200" ] || [ "${STAGE}" = "full" ]; then
    echo "检测到 macOS，自动启用 caffeinate -i 防止运行途中休眠..."
    exec env CAFFEINATED=1 START="${START}" END="${END:-}" SKIP_YAHOO="${SKIP_YAHOO}" \
      POLICY_VERSION="${POLICY_VERSION}" HORIZONS="${HORIZONS}" SAMPLE_SIZE="${SAMPLE_SIZE}" \
      BATCH_SEED="${BATCH_SEED}" HKEX_DAYS="${HKEX_DAYS}" SKIP_UNIVERSE="${SKIP_UNIVERSE}" \
      SKIP_HKEX="${SKIP_HKEX}" SKIP_FACTORS="${SKIP_FACTORS}" RUN_CHECKS="${RUN_CHECKS}" \
      FORCE_INSTALL="${FORCE_INSTALL}" CODES_FILE="${CODES_FILE}" ALLOW_UNLISTED="${ALLOW_UNLISTED}" \
      ORDINARY_ONLY="${ORDINARY_ONLY}" CONFIG_PATH="${CONFIG_PATH}" \
      caffeinate -i bash "${SCRIPT_PATH}" "${STAGE}"
  fi
fi

# ------------------------------ 预检查与虚拟环境 ------------------------------
find_python() {
  local cand
  for cand in \
    "${PYTHON_OVERRIDE:-}" \
    "python3.12" \
    "python3.11" \
    "python3.10" \
    "/opt/homebrew/bin/python3" \
    "/usr/local/bin/python3" \
    "python3" \
    "python"; do
    [ -z "${cand}" ] && continue
    if command -v "${cand}" >/dev/null 2>&1; then
      if "${cand}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        command -v "${cand}"
        return 0
      fi
    fi
  done
  return 1
}

init_log_file

# 组装全局 hkrocket 命令前缀
hk() {
  if [ -n "${CONFIG_PATH}" ]; then
    "${HKROCKET_BIN}" --config "${CONFIG_PATH}" "$@"
  else
    "${HKROCKET_BIN}" "$@"
  fi
}

# 生成默认 10 股试点基准清单（reports/ 已被 gitignore，新克隆本地可能不存在）
ensure_pilot_manifest() {
  local manifest="${1}"
  if [ ! -f "${manifest}" ]; then
    mkdir -p "$(dirname "${manifest}")"
    cat > "${manifest}" <<'EOF'
stock_code
08218
08419
03395
00004
00005
00700
00021
00058
08041
08191
EOF
    log_msg "已自动生成 10 股试点基准清单: ${manifest}"
  fi
}

run_preflight() {
  log_msg "步骤 0/预检查：检查 Python >= 3.10、虚拟环境与磁盘空间..."
  if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    if "${REPO_ROOT}/.venv/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
    fi
  fi

  if [ -z "${PYTHON_BIN}" ]; then
    local sys_py=""
    sys_py="$(find_python || true)"
    if [ -z "${sys_py}" ]; then
      UNEXPECTED_FAILURE=1
      log_msg "[ERROR] 未找到 Python >= 3.10。macOS 可执行: brew install python@3.11"
      return 1
    fi
    log_msg "创建虚拟环境 .venv（基于 ${sys_py}）..."
    run_required "创建 .venv" "${sys_py}" -m venv "${REPO_ROOT}/.venv" || return 1
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  fi

  HKROCKET_BIN="${REPO_ROOT}/.venv/bin/hkrocket"
  RUFF_BIN="${REPO_ROOT}/.venv/bin/ruff"
  PYTEST_BIN="${REPO_ROOT}/.venv/bin/pytest"

  local py_ver=""
  py_ver="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
  log_msg "Python: ${PYTHON_BIN} (${py_ver})"

  local missing_deps=""
  missing_deps="$("${PYTHON_BIN}" -c "
import importlib.util
required = [
    'akshare',
    'duckdb',
    'exchange_calendars',
    'numpy',
    'openpyxl',
    'pandas',
    'pyarrow',
    'yaml',
    'requests',
    'dotenv',
    'hkrocket',
]
if '${RUN_CHECKS}' == '1':
    required.extend(['ruff', 'pytest'])
missing = [m for m in required if importlib.util.find_spec(m) is None]
print(' '.join(missing))
" || true)"

  if [ ! -x "${HKROCKET_BIN}" ] || [ "${FORCE_INSTALL}" = "1" ] || [ -n "${missing_deps}" ] || { [ "${RUN_CHECKS}" = "1" ] && { [ ! -x "${RUFF_BIN}" ] || [ ! -x "${PYTEST_BIN}" ]; }; }; then
    if [ -n "${missing_deps}" ]; then
      log_msg "检测到 .venv 缺少依赖: ${missing_deps}，自动执行 pip install -e .[dev] 补齐..."
    fi
    run_required "安装/更新项目依赖 pip install -e .[dev]" \
      "${PYTHON_BIN}" -m pip install -e "${REPO_ROOT}[dev]" || return 1
  fi

  # 检查可用磁盘空间（兼容 macOS 与 Linux）
  local free_gb=""
  free_gb="$("${PYTHON_BIN}" -c "import shutil, os; d=shutil.disk_usage(os.getcwd()); print(f'{d.free/(1024**3):.1f}')")"
  log_msg "当前可用磁盘空间: ${free_gb} GB"
  local disk_low=""
  disk_low="$("${PYTHON_BIN}" -c "print(1 if float('${free_gb}') < float('${MIN_FREE_GB}') else 0)")"
  if [ "${disk_low}" = "1" ]; then
    log_warn "可用磁盘空间 ${free_gb} GB 低于建议值 ${MIN_FREE_GB} GB（全量运行含 raw HTML/JSON 建议预留 >= 10 GB）。"
  fi

  # 计算香港时区默认结束日期：若早于 16:30 HKT（尚未收盘清算），回退至上一个已完成交易日
  if [ -z "${END:-}" ]; then
    END="$("${PYTHON_BIN}" -c '
from datetime import datetime, timezone, timedelta
try:
    from zoneinfo import ZoneInfo
    now_hk = datetime.now(ZoneInfo("Asia/Hong_Kong"))
except Exception:
    now_hk = datetime.now(timezone(timedelta(hours=8)))
cutoff_d = now_hk.date() - timedelta(days=1) if (now_hk.hour, now_hk.minute) < (16, 30) else now_hk.date()
try:
    from hkrocket.calendar import HKEXCalendar
    sessions = HKEXCalendar().sessions_in_range(cutoff_d - timedelta(days=14), cutoff_d)
    print(sessions[-1].isoformat() if sessions else cutoff_d.isoformat())
except Exception:
    print(cutoff_d.isoformat())
')"
  fi

  HKEX_START="$("${PYTHON_BIN}" -c "
from datetime import date, timedelta
end_d = date.fromisoformat('${END}')
print((end_d - timedelta(days=int('${HKEX_DAYS}'))).isoformat())
")"

  log_msg "日期范围: START=${START} ~ END=${END} | HKEX 归档区间: ${HKEX_START} ~ ${END}"
  if [ "${STAGE}" = "batch200" ] || [ "${STAGE}" = "full" ]; then
    log_msg "提示: 默认 START=2020-01-01 可在 Tencent 单页(2,000根)内拉完，大幅减少翻页与限流风险；如需全史请设 START=2000-01-01。"
  fi

  # ------------------------------ 代码自检 ------------------------------
  if [ "${RUN_CHECKS}" = "1" ]; then
    if [ ! -x "${RUFF_BIN}" ] || [ ! -x "${PYTEST_BIN}" ]; then
      UNEXPECTED_FAILURE=1
      log_msg "[ERROR] RUN_CHECKS=1 但缺少 ruff (${RUFF_BIN}) 或 pytest (${PYTEST_BIN})。如需跳过请显式设置 RUN_CHECKS=0。"
      return 1
    fi
    run_required "静态检查 (ruff check src tests)" "${RUFF_BIN}" check src tests || return 1
    run_required "单元测试 (pytest -q)" "${PYTEST_BIN}" -q || return 1
  fi
  return 0
}

# ------------------------------ 架构不变量验证 ------------------------------
verify_architecture() {
  local target_policy="${1}"
  local check_rc=0
  log_msg ">>> 执行 DuckDB 架构不变量校验与统计摘要 (policy=${target_policy})..."
  set +e
  CONFIG_PATH="${CONFIG_PATH}" POLICY_VERSION="${target_policy}" "${PYTHON_BIN}" - <<'PYEOF' 2>&1 | tee -a "${LOG_FILE}"
import os
import sys
import pandas as pd

from hkrocket.calendar import HKEXCalendar
from hkrocket.config import load_settings
from hkrocket.storage.duckdb_store import DuckDBStore

cfg_path = os.environ.get("CONFIG_PATH") or None
policy_version = os.environ.get("POLICY_VERSION") or "policy_v1"
settings = load_settings(cfg_path)
adj = settings.adjustment or "raw"
min_cov = float(getattr(settings, "min_window_coverage", 1.0))

print("\n================ 架构不变量校验摘要 ================")
print(f"DB: {settings.db_path} | adjustment={adj} | policy={policy_version} | min_cov={min_cov:.2f}")

hard_failures = 0

def report_check(name: str, bad_count: int, detail: str = "") -> None:
    global hard_failures
    status = "PASS" if bad_count == 0 else "FAIL"
    if bad_count != 0:
        hard_failures += 1
    suffix = f" ({detail})" if detail else ""
    print(f"[{status}] {name}: bad={bad_count:,}{suffix}")

with DuckDBStore(settings.db_path, settings.raw_dir) as store:
    # 1. 基础规模统计
    sm_total = int(store.query_df("SELECT COUNT(*) AS n FROM security_master").iloc[0, 0])
    sm_ord = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM security_master "
            "WHERE instrument_type IN ('ordinary', 'ordinary_candidate')"
        ).iloc[0, 0]
    )
    print(f"\n[规模] security_master={sm_total:,}, ordinary/ordinary_candidate={sm_ord:,}")

    hq = store.query_df(
        "SELECT COUNT(*) AS rows, COUNT(DISTINCT stock_code) AS secs, "
        "SUM(CASE WHEN suspended THEN 1 ELSE 0 END) AS susp, "
        "MIN(trade_date) AS d0, MAX(trade_date) AS d1 FROM hkex_official_quotes"
    ).iloc[0]
    print(
        f"[规模] hkex_official_quotes rows={int(hq['rows']):,}, secs={int(hq['secs']):,}, "
        f"suspended={int(hq['susp'] or 0):,}, span={hq['d0']}..{hq['d1']}"
    )

    ca_n = int(store.query_df("SELECT COUNT(*) AS n FROM corporate_action_events").iloc[0, 0])
    print(f"[规模] corporate_action_events={ca_n:,}")

    pver = store.query_df(
        "SELECT provider_name, adjustment_type, COUNT(*) AS versions, "
        "COUNT(DISTINCT (stock_code, trade_date)) AS unique_keys, "
        "COUNT(DISTINCT stock_code) AS secs, "
        "MIN(trade_date) AS d0, MAX(trade_date) AS d1 "
        "FROM provider_daily_bars GROUP BY provider_name, adjustment_type ORDER BY 1, 2"
    )
    print("\n[provider_daily_bars 版本账本]")
    print(pver.to_string(index=False) if not pver.empty else "(空)")

    # 2. 硬不变量校验
    print("\n[硬不变量校验]")
    for tbl in ("daily_bars", "daily_features", "forward_labels"):
        bad_pol = int(
            store.query_df(
                f"SELECT COUNT(*) AS n FROM {tbl} "
                "WHERE COALESCE(source, '') = 'canonical' "
                "AND (policy_version IS NULL OR TRIM(policy_version) = '')"
            ).iloc[0, 0]
        )
        report_check(f"{tbl}.policy_version 非空 (canonical)", bad_pol)

    bad_ccy = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM canonical_daily_bars "
            "WHERE adjustment_type = ? AND policy_version = ? "
            "AND UPPER(COALESCE(currency, '')) <> 'HKD'",
            [adj, policy_version],
        ).iloc[0, 0]
    )
    report_check("canonical_daily_bars 仅含 HKD (无未知/外币泄漏)", bad_ccy)

    susp_markers = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM canonical_daily_bars "
            "WHERE adjustment_type = ? AND policy_version = ? AND COALESCE(suspended, FALSE)",
            [adj, policy_version],
        ).iloc[0, 0]
    )
    bad_susp_price = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM canonical_daily_bars "
            "WHERE adjustment_type = ? AND policy_version = ? AND COALESCE(suspended, FALSE) "
            "AND (open IS NOT NULL OR high IS NOT NULL OR low IS NOT NULL OR close IS NOT NULL)",
            [adj, policy_version],
        ).iloc[0, 0]
    )
    bad_susp_leak = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM daily_bars d "
            "JOIN canonical_daily_bars c "
            "  ON d.stock_code = c.stock_code AND d.trade_date = c.trade_date "
            "  AND d.adjustment_type = c.adjustment_type "
            "  AND COALESCE(d.policy_version, '') = c.policy_version "
            "WHERE d.source = 'canonical' AND c.adjustment_type = ? AND c.policy_version = ? "
            "  AND COALESCE(c.suspended, FALSE)",
            [adj, policy_version],
        ).iloc[0, 0]
    )
    report_check(
        "停牌审计行无伪造 OHLC 且零泄漏进 daily_bars(canonical)",
        bad_susp_price + bad_susp_leak,
        f"suspended_markers={susp_markers:,}, non_null_ohlc={bad_susp_price:,}, leaked={bad_susp_leak:,}",
    )

    cal = HKEXCalendar()
    canon_dates = store.query_df(
        "SELECT DISTINCT trade_date FROM canonical_daily_bars "
        "WHERE adjustment_type = ? AND policy_version = ?",
        [adj, policy_version],
    )
    non_sess_dates = []
    approx_dates = 0
    if not canon_dates.empty:
        for raw_d in canon_dates["trade_date"].tolist():
            d = pd.Timestamp(raw_d).date()
            if not cal.is_session(d):
                non_sess_dates.append(str(d))
            if not cal.is_authoritative_range(d, d):
                approx_dates += 1
    report_check(
        "canonical_daily_bars 仅含 XHKG 交易日",
        len(non_sess_dates),
        f"sample={non_sess_dates[:5]}" if non_sess_dates else f"outside_xhkg_dates={approx_dates}",
    )

    bad_span = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM forward_labels "
            "WHERE COALESCE(source, '') = 'canonical' AND adjustment_type = ? AND policy_version = ? "
            "AND window_span_sessions IS NOT NULL AND window_span_sessions <> horizon",
            [adj, policy_version],
        ).iloc[0, 0]
    )
    report_check("forward_labels window_span_sessions == horizon", bad_span)

    bad_cov = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM forward_labels "
            "WHERE COALESCE(source, '') = 'canonical' AND adjustment_type = ? AND policy_version = ? "
            "AND label_status LIKE 'complete_%' "
            "AND COALESCE(window_coverage_ratio, 0.0) < ?",
            [adj, policy_version, min_cov],
        ).iloc[0, 0]
    )
    report_check(f"forward_labels complete 状态满足覆盖率 >= {min_cov:.2f}", bad_cov)

    canon_elig = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM canonical_daily_bars "
            "WHERE adjustment_type = ? AND policy_version = ? "
            "AND NOT COALESCE(suspended, FALSE) "
            "AND open IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL "
            "AND close IS NOT NULL AND volume IS NOT NULL",
            [adj, policy_version],
        ).iloc[0, 0]
    )
    db_canon = int(
        store.query_df(
            "SELECT COUNT(*) AS n FROM daily_bars "
            "WHERE source = 'canonical' AND adjustment_type = ? AND policy_version = ?",
            [adj, policy_version],
        ).iloc[0, 0]
    )
    report_check(
        "daily_bars(canonical) 与 eligible canonical_daily_bars 行数一致",
        abs(canon_elig - db_canon),
        f"daily_bars={db_canon:,}, eligible_canonical={canon_elig:,}",
    )

    # 3. 分布明细
    aud = store.query_df(
        "SELECT adjustment_type, conflict_type, COUNT(*) AS rows "
        "FROM cross_source_audit GROUP BY 1, 2 ORDER BY 1, 3 DESC"
    )
    print("\n[cross_source_audit 分类分布]")
    print(aud.to_string(index=False) if not aud.empty else "(空)")

    lbl = store.query_df(
        "SELECT horizon, label_status, window_coverage_status, COUNT(*) AS rows "
        "FROM forward_labels "
        "WHERE COALESCE(source, '') = 'canonical' AND adjustment_type = ? AND policy_version = ? "
        "GROUP BY 1, 2, 3 ORDER BY 1, 2, 3",
        [adj, policy_version],
    )
    print("\n[forward_labels 状态与覆盖率分布]")
    print(lbl.to_string(index=False) if not lbl.empty else "(空)")

    cal_approx = int(
        store.query_df(
            "SELECT COALESCE(SUM(CASE WHEN is_approximate THEN 1 ELSE 0 END), 0) AS n FROM trading_calendar"
        ).iloc[0, 0]
    )
    print(f"\n[trading_calendar] is_approximate=TRUE 行数: {cal_approx:,}")

    ing = store.query_df(
        "SELECT source, adjustment_type, status, COUNT(*) AS securities "
        "FROM ingestion_state GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
    )
    print("\n[ingestion_state 断点续跑状态]")
    print(ing.to_string(index=False) if not ing.empty else "(空)")

    legacy_gap = store.query_df(
        "SELECT i.source, i.adjustment_type, COUNT(*) AS missing_in_ledger "
        "FROM ingestion_state i "
        "WHERE i.status = 'success' "
        "  AND NOT EXISTS ("
        "    SELECT 1 FROM provider_daily_bars p "
        "    WHERE p.stock_code = i.stock_code "
        "      AND p.adjustment_type = i.adjustment_type "
        "      AND (p.provider_name = i.source OR p.logical_source = i.source)"
        "  ) "
        "GROUP BY 1, 2 ORDER BY 1, 2"
    )
    if not legacy_gap.empty:
        print("\n[WARN] 以下 ingestion_state=success 标的缺失于 provider_daily_bars（旧库遗留，重跑 backfill 会自动补拉）:")
        print(legacy_gap.to_string(index=False))

print("\n[10 股试点基准参考 (2024-01-02 ~ 2026-12-21, policy_v1)]")
print("  cross_source_audit: 7,184 行 | consistent_active=4,686, single_provider_only=2,221,")
print("                      nominal_close_vs_trade_range=142, amount_scale_mismatch=111, consistent_zero_trade=24")
print("  forward_labels:     21,552 行 | h10=4,954/21, h20=4,856/31, h30=4,771/47 (complete / incomplete_coverage)")
print("  audit-bars:         non_session_rows=0, max_possible_fill_run_len=37, missing_exchange_sessions=67")
print("====================================================")
if hard_failures:
    print(f"[RESULT] 校验发现 {hard_failures} 项硬不变量失败！", file=sys.stderr)
    sys.exit(1)
print("[RESULT] 全部硬不变量校验通过。")
PYEOF
  check_rc=${PIPESTATUS[0]}
  set -e
  if [ "${check_rc}" -ne 0 ]; then
    log_warn "DuckDB 架构不变量校验存在失败项（退出码 ${check_rc}），请查看上方 [FAIL] 详情。"
    return "${check_rc}"
  fi
  return 0
}

# ------------------------------ 下游流水线 ------------------------------
run_downstream() {
  local manifest="${1:-}"
  local rec_args=(reconcile-bars)
  local feat_args=(build-features --source canonical --policy-version "${POLICY_VERSION}")
  local lbl_args=(build-labels --source canonical --policy-version "${POLICY_VERSION}" --horizons "${HORIZONS}")
  local aud_args=(audit-bars --source canonical --policy-version "${POLICY_VERSION}")
  if [ -n "${manifest}" ]; then
    rec_args+=(--codes-file "${manifest}")
    aud_args+=(--codes-file "${manifest}")
    if [ "${ALLOW_UNLISTED}" = "1" ]; then
      rec_args+=(--allow-unlisted)
      aud_args+=(--allow-unlisted)
    fi
  elif [ "${ORDINARY_ONLY}" = "1" ]; then
    rec_args+=(--ordinary-only)
    feat_args+=(--ordinary-only)
    lbl_args+=(--ordinary-only)
  fi
  rec_args+=(--start "${START}" --end "${END}" --policy-version "${POLICY_VERSION}" --build-canonical)
  run_required "跨源对账并构建 canonical (${POLICY_VERSION})" hk "${rec_args[@]}" || return 1

  run_required "构建量价特征 (daily_features)" hk "${feat_args[@]}" || return 1

  run_required "构建固定 XHKG 窗口标签 (forward_labels)" hk "${lbl_args[@]}" || return 1

  run_required "数据质量审计 (audit-bars)" hk "${aud_args[@]}" || return 1

  run_required "事件研究 (event-study horizon=20)" \
    hk event-study --source canonical --policy-version "${POLICY_VERSION}" --horizon 20 || return 1

  run_required "导出最新候选池 (scan)" \
    hk scan --source canonical --policy-version "${POLICY_VERSION}" || return 1

  run_required "查看数据库状态 (status)" hk status || return 1
}

# ------------------------------ 主流程分发 ------------------------------
FINAL_RC=0

run_stage() {
  case "${STAGE}" in
    status)
      run_required "查看数据库状态 (status)" hk status || return 1
      verify_architecture "${POLICY_VERSION}" || return 1
      ;;

    deep_audit)
      local da_args=("${PYTHON_BIN}" "${REPO_ROOT}/scripts/deep_audit_offline.py" --policy-version "${POLICY_VERSION}")
      if [ -n "${CONFIG_PATH}" ]; then
        da_args+=(--config "${CONFIG_PATH}")
      fi
      run_required "只读离线深度审计 (deep_audit_offline.py)" "${da_args[@]}" || return 1
      ;;

    dryrun)
      run_required "预演 sync-universe" hk sync-universe --source auto --dry-run || return 1
      run_required "预演 sync-hkex-quotations" hk sync-hkex-quotations --start "${HKEX_START}" --end "${END}" --boards main,gem --dry-run || return 1
      run_required "预演 backfill-bars (tencent)" hk backfill-bars --source tencent --start "${START}" --end "${END}" --exclude-unknown --dry-run || return 1
      run_required "预演 backfill-bars (sina)" hk backfill-bars --source sina --start "${START}" --end "${END}" --exclude-unknown --dry-run || return 1
      run_required "预演 backfill-bars (yahoo)" hk backfill-bars --source yahoo --start "${START}" --end "${END}" --exclude-unknown --dry-run || return 1
      run_required "预演 sync-factors" hk sync-factors --dry-run || return 1
      run_required "预演 reconcile-bars" hk reconcile-bars --start "${START}" --end "${END}" --policy-version "${POLICY_VERSION}" --build-canonical --dry-run || return 1
      run_required "预演 build-features" hk build-features --source canonical --policy-version "${POLICY_VERSION}" --dry-run || return 1
      run_required "预演 build-labels" hk build-labels --source canonical --policy-version "${POLICY_VERSION}" --horizons "${HORIZONS}" --dry-run || return 1
      run_required "预演 audit-bars" hk audit-bars --source canonical --policy-version "${POLICY_VERSION}" --dry-run || return 1
      run_required "预演 event-study" hk event-study --source canonical --policy-version "${POLICY_VERSION}" --horizon 20 --dry-run || return 1
      run_required "预演 scan" hk scan --source canonical --policy-version "${POLICY_VERSION}" --dry-run || return 1
      ;;

    hkex_daily)
      run_required "归档最近 ${HKEX_DAYS} 天 HKEX 官方报价单 (${HKEX_START} ~ ${END})" \
        hk sync-hkex-quotations --start "${HKEX_START}" --end "${END}" --boards main,gem || return 1
      run_required "查看数据库状态 (status)" hk status || return 1
      ;;

    downstream)
      run_downstream "${CODES_FILE}" || return 1
      verify_architecture "${POLICY_VERSION}" || return 1
      ;;

    smoke|batch200|full)
      if [ "${SKIP_UNIVERSE}" != "1" ]; then
        run_required "同步 HKEX 证券主表 (sync-universe)" hk sync-universe --source auto || return 1
      else
        log_msg "跳过 sync-universe (SKIP_UNIVERSE=1)"
      fi

      MANIFEST=""
      SCOPE_ARGS=()
      FACTOR_SCOPE_ARGS=()
      if [ "${STAGE}" = "smoke" ]; then
        MANIFEST="${CODES_FILE:-${REPO_ROOT}/reports/pilot_cross_source.csv}"
        ensure_pilot_manifest "${MANIFEST}"
        SCOPE_ARGS+=(--codes-file "${MANIFEST}")
        FACTOR_SCOPE_ARGS+=(--codes-file "${MANIFEST}")
        if [ "${ALLOW_UNLISTED}" = "1" ]; then
          SCOPE_ARGS+=(--allow-unlisted)
          FACTOR_SCOPE_ARGS+=(--allow-unlisted)
        fi
        log_msg "冒烟模式: 仅运行试点 10 股清单 ${MANIFEST}"
        log_msg "提示: 若本地已跑过 full，建议设置 POLICY_VERSION=policy_smoke 隔离结果。"
      elif [ "${STAGE}" = "batch200" ]; then
        MANIFEST="${CODES_FILE:-${REPO_ROOT}/reports/validation_batch_${SAMPLE_SIZE}.csv}"
        if [ -z "${CODES_FILE}" ]; then
          run_required "生成分层抽样清单 (${SAMPLE_SIZE} 只, seed=${BATCH_SEED})" \
            hk prepare-validation-batch --size "${SAMPLE_SIZE}" --seed "${BATCH_SEED}" \
            --output "${MANIFEST}" --include-existing-bars || return 1
        fi
        SCOPE_ARGS+=(--codes-file "${MANIFEST}")
        FACTOR_SCOPE_ARGS+=(--codes-file "${MANIFEST}")
        if [ "${ALLOW_UNLISTED}" = "1" ]; then
          SCOPE_ARGS+=(--allow-unlisted)
          FACTOR_SCOPE_ARGS+=(--allow-unlisted)
        fi
      else
        SCOPE_ARGS+=(--exclude-unknown)
        log_msg "全量模式: 目标为全部 ordinary_candidate (约 2,815 只，不含 unknown)。预计耗时 4-8 小时，支持 Ctrl-C 中断后断点续跑。"
      fi

      if [ "${SKIP_HKEX}" != "1" ]; then
        run_allow_partial "归档 HKEX 官方报价单全市场 (${HKEX_START} ~ ${END})" \
          hk sync-hkex-quotations --start "${HKEX_START}" --end "${END}" --boards main,gem
      else
        log_msg "跳过 sync-hkex-quotations (SKIP_HKEX=1)"
      fi

      run_allow_partial "回补日线 Tencent (${START} ~ ${END})" \
        hk backfill-bars --source tencent --start "${START}" --end "${END}" "${SCOPE_ARGS[@]}" --retry-failed

      run_allow_partial "回补日线 Sina (${START} ~ ${END})" \
        hk backfill-bars --source sina --start "${START}" --end "${END}" "${SCOPE_ARGS[@]}" --retry-failed

      if [ "${SKIP_YAHOO}" != "1" ]; then
        run_allow_partial "回补日线 Yahoo Finance (${START} ~ ${END})" \
          hk backfill-bars --source yahoo --start "${START}" --end "${END}" "${SCOPE_ARGS[@]}" --retry-failed
      else
        log_msg "跳过 Yahoo Finance (SKIP_YAHOO=1；如需测试请设 SKIP_YAHOO=0)"
      fi

      if [ "${SKIP_FACTORS}" != "1" ]; then
        if [ -n "${MANIFEST}" ]; then
          run_allow_partial "同步 Sina 复权因子/公司行动 (hfq/qfq)" \
            hk sync-factors "${FACTOR_SCOPE_ARGS[@]}"
        else
          run_allow_partial "同步 Sina 复权因子/公司行动 (hfq/qfq，全池 ordinary_candidate)" \
            hk sync-factors
        fi
      else
        log_msg "跳过 sync-factors (SKIP_FACTORS=1)"
      fi

      run_downstream "${MANIFEST}" || return 1
      verify_architecture "${POLICY_VERSION}" || return 1
      ;;
  esac
}

if run_preflight; then
  run_stage || FINAL_RC=1
else
  FINAL_RC=1
fi

# ------------------------------ 结束汇总 ------------------------------
echo ""
log_msg "==================== 运行结束 ===================="
log_msg "完整日志: ${LOG_FILE}"
log_msg "建议回传核验的文件:"
log_msg "  1) ${LOG_FILE}"
log_msg "  2) reports/cross_source_reconciliation_*.md"
log_msg "  3) reports/data_quality_*.md"
log_msg "  4) reports/event_study_latest.md"
log_msg "  5) reports/offline_deep_audit_latest/（运行 deep_audit 后生成）"
set +u
WARN_N="${#WARNINGS[@]}"
if [ "${WARN_N}" -gt 0 ]; then
  log_msg "本次运行出现 ${WARN_N} 条警告:"
  for w in "${WARNINGS[@]}"; do
    log_msg "  - ${w}"
  done
  log_msg "如需补拉失败/限流标的，直接重跑同一命令即可（脚本默认开启 --retry-failed 且不加 --force）。"
fi
set -u
if [ "${FINAL_RC}" -eq 0 ] && [ "${UNEXPECTED_FAILURE}" -eq 1 ]; then
  FINAL_RC=1
elif [ "${FINAL_RC}" -eq 0 ] && [ "${PARTIAL_FAILURE}" -eq 1 ]; then
  FINAL_RC=2
fi
log_msg "最终退出码: ${FINAL_RC} (0=完整成功, 2=部分回补失败/限流, 1=硬不变量失败或异常)"
exit "${FINAL_RC}"
