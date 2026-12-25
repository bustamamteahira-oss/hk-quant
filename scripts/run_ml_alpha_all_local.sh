#!/usr/bin/env bash
# AI 多头暴涨预测 v4 全模型 + 双轨前向台账一键运行脚本（含实时进度条与心跳提示）
# 兼容 macOS bash 3.2 与 Linux bash
#
# 用法：
#   ./scripts/run_ml_alpha_all_local.sh                  # 自动选最新数据包，运行全部可用模型 + 融合
#   RECORD_PAPER=1 ./scripts/run_ml_alpha_all_local.sh   # 额外将各模型 Top-5 并集双轨记入 paper_track_ledger.csv (ML_CH_* / ML_TB_*)
#   RUN_PULLBACK=1 ./scripts/run_ml_alpha_all_local.sh   # 同步运行回踩确认对比研究 (v2.4)
#   MAX_ENTRY_GAP=1 ./scripts/run_ml_alpha_all_local.sh  # 默认严格 T+1 开盘入场

set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=scripts/_progress.sh
source "${SCRIPT_DIR}/_progress.sh"

BUNDLE_ROOT="${BUNDLE_ROOT:-dist/hk_market_data}"
BUNDLE_DIR="${BUNDLE:-${BUNDLE_DIR:-}}"
if [ -z "${BUNDLE_DIR}" ]; then
  LATEST_MANIFEST="$(ls -1 "${BUNDLE_ROOT}"/*/manifest.json 2>/dev/null | sort | tail -n 1 || true)"
  if [ -z "${LATEST_MANIFEST}" ]; then
    echo "[ERROR] 未在 ${BUNDLE_ROOT} 下找到数据包 manifest.json，请先运行数据导出或通过 BUNDLE=... 指定。" >&2
    exit 1
  fi
  BUNDLE_DIR="$(dirname "${LATEST_MANIFEST}")"
fi

if [ ! -f "${BUNDLE_DIR}/manifest.json" ]; then
  echo "[ERROR] 指定的数据包缺少 manifest.json: ${BUNDLE_DIR}" >&2
  exit 1
fi

mkdir -p reports
STAMP="$(TZ=Asia/Hong_Kong date +%Y%m%d)"
LOG_TS="$(TZ=Asia/Hong_Kong date +%Y%m%dT%H%M%S)"
DEFAULT_OUT="reports/ml_alpha_v4_1_${STAMP}"
BASE_OUT="${OUTPUT_DIR:-${DEFAULT_OUT}}"
OUT_DIR="${BASE_OUT}"
if [ -d "${OUT_DIR}" ] && [ "${OVERWRITE:-0}" != "1" ]; then
  IDX=2
  while [ -d "${BASE_OUT}_${IDX}" ]; do
    IDX=$((IDX + 1))
  done
  OUT_DIR="${BASE_OUT}_${IDX}"
fi

LOG_FILE="reports/ml_alpha_all_${LOG_TS}.log"

HORIZON="${HORIZON:-30}"
INITIAL_SL="${INITIAL_SL:--0.15}"
RATCHET_ARM="${RATCHET_ARM:-0.20}"
RATCHET_LOCK="${RATCHET_LOCK:-0.05}"
TRAIL_ARM="${TRAIL_ARM:-0.30}"
TRAIL_PCT="${TRAIL_PCT:-0.12}"
FIXED_PT="${FIXED_PT:-0.30}"
FIXED_SL="${FIXED_SL:--0.15}"
MAX_ENTRY_GAP="${MAX_ENTRY_GAP:-1}"
TOP_K="${TOP_K:-5}"
MAX_SLOTS="${MAX_SLOTS:-10}"
N_FOLDS="${N_FOLDS:-4}"
SEED="${SEED:-42}"
RUN_PULLBACK="${RUN_PULLBACK:-0}"
RECORD_PAPER="${RECORD_PAPER:-0}"
PAPER_DIR="${PAPER_DIR:-reports/daily_monitor}"

HKROCKET_BIN="${REPO_ROOT}/.venv/bin/hkrocket"
if [ ! -x "${HKROCKET_BIN}" ]; then
  if command -v hkrocket >/dev/null 2>&1; then
    HKROCKET_BIN="$(command -v hkrocket)"
  else
    echo "[ERROR] 未找到 .venv/bin/hkrocket，请先确认虚拟环境已安装。" >&2
    exit 1
  fi
fi

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "[ERROR] 未找到可用的 python3。" >&2
    exit 1
  fi
fi

exec > >(tee -a "${LOG_FILE}") 2>&1

TOTAL_STEPS=2
if [ "${RUN_PULLBACK}" = "1" ]; then
  TOTAL_STEPS=3
fi

hkq_step 1 "${TOTAL_STEPS}" "探测可用模型后端 (LightGBM / scikit-learn / NumPy)"
echo "    数据包: ${BUNDLE_DIR} | 输出目录: ${OUT_DIR} | 日志: ${LOG_FILE}"
echo "    参数: T+${MAX_ENTRY_GAP} HORIZON=${HORIZON} SL=${INITIAL_SL} RATCHET=${RATCHET_ARM}->${RATCHET_LOCK} TRAIL=${TRAIL_ARM}/${TRAIL_PCT} TOP_K=${TOP_K} SLOTS=${MAX_SLOTS} FOLDS=${N_FOLDS} RECORD_PAPER=${RECORD_PAPER}"

"${PYTHON_BIN}" - <<'PY'
import sys
for pkg, label in [("lightgbm", "LightGBM"), ("sklearn", "scikit-learn"), ("numpy", "NumPy")]:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "unknown")
        print(f"  [OK]   {label}: {ver}")
    except Exception as exc:
        print(f"  [SKIP] {label}: {type(exc).__name__}: {exc}")
        if pkg == "lightgbm":
            hint = "brew install libomp && pip install -e '.[dev,ml]'" if sys.platform == "darwin" else "pip install -e '.[dev,ml]'"
            print(f"         提示（启用真正 LightGBM）: {hint}")
PY

"${PYTHON_BIN}" - "${BUNDLE_DIR}" <<'PY'
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import pandas as pd
    from hkrocket.calendar import HKEXCalendar

    bdir = Path(sys.argv[1])
    bars = pd.read_parquet(bdir / "daily_bars_tr_verified.parquet", columns=["trade_date"])
    if not bars.empty:
        bmax = pd.to_datetime(bars["trade_date"]).dt.date.max()
        now_hk = datetime.now(ZoneInfo("Asia/Hong_Kong"))
        win_end = now_hk.date()
        if now_hk.hour < 16 or (now_hk.hour == 16 and now_hk.minute < 30):
            win_end = win_end - timedelta(days=1)
        cal = HKEXCalendar()
        if bmax < win_end and cal.is_authoritative_range(bmax, win_end):
            sdf = cal.build_calendar_frame(bmax + timedelta(days=1), win_end, allow_approx=False)
            if not sdf.empty:
                miss = [str(d) for d in sdf["trade_date"].tolist()]
                print(
                    f"  [WARN] 数据包 {bdir.name} 最新交易日为 {bmax}，落后已收盘 XHKG 交易日 {miss}（含半日市）。\n"
                    "         如需刷新行情并回填 T+1 入场，请先运行: UPDATE_DATA=1 ./scripts/run_daily_monitor_local.sh"
                )
except Exception:
    pass
PY

RUN_CMD=(
  "${HKROCKET_BIN}" ml-alpha
  --bundle "${BUNDLE_DIR}"
  --output-dir "${OUT_DIR}"
  --backend all
  --horizon "${HORIZON}"
  --initial-sl "${INITIAL_SL}"
  --ratchet-arm "${RATCHET_ARM}"
  --ratchet-lock "${RATCHET_LOCK}"
  --trail-arm "${TRAIL_ARM}"
  --trail-pct "${TRAIL_PCT}"
  --fixed-pt "${FIXED_PT}"
  --fixed-sl "${FIXED_SL}"
  --max-entry-gap "${MAX_ENTRY_GAP}"
  --top-k "${TOP_K}"
  --max-slots "${MAX_SLOTS}"
  --n-folds "${N_FOLDS}"
  --seed "${SEED}"
)
if [ "${RECORD_PAPER}" = "1" ]; then
  RUN_CMD+=(--record-paper --paper-dir "${PAPER_DIR}")
fi

hkq_step 2 "${TOTAL_STEPS}" "运行 ML Alpha v4.1 全模型融合 + 精确200种子MTM基准 + 全策略NAV桥"
if command -v caffeinate >/dev/null 2>&1; then
  hkq_run_heartbeat "ML Alpha v4.1" caffeinate -i "${RUN_CMD[@]}"
else
  hkq_run_heartbeat "ML Alpha v4.1" "${RUN_CMD[@]}"
fi

if [ "${RUN_PULLBACK}" = "1" ]; then
  PB_BASE="reports/pullback_study_${STAMP}"
  PB_OUT="${PB_BASE}"
  if [ -d "${PB_OUT}" ] && [ "${OVERWRITE:-0}" != "1" ]; then
    PB_IDX=2
    while [ -d "${PB_BASE}_${PB_IDX}" ]; do
      PB_IDX=$((PB_IDX + 1))
    done
    PB_OUT="${PB_BASE}_${PB_IDX}"
  fi
  hkq_step 3 "${TOTAL_STEPS}" "运行回踩确认对比研究 (v2.4) -> ${PB_OUT}"
  if command -v caffeinate >/dev/null 2>&1; then
    hkq_run_heartbeat "Pullback v2.4" caffeinate -i "${HKROCKET_BIN}" pullback-study --bundle "${BUNDLE_DIR}" --output-dir "${PB_OUT}"
  else
    hkq_run_heartbeat "Pullback v2.4" "${HKROCKET_BIN}" pullback-study --bundle "${BUNDLE_DIR}" --output-dir "${PB_OUT}"
  fi
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] $(hkq_progress_bar "${TOTAL_STEPS}" "${TOTAL_STEPS}") 全部完成！核心报告:"
echo "  - ${OUT_DIR}/ml_alpha_report.md"
echo "  - ${OUT_DIR}/ml_model_comparison.csv"
echo "  - ${OUT_DIR}/ml_data_exclusion_audit.csv"
echo "  - ${OUT_DIR}/ml_daily_attribution.csv"
echo "  - ${OUT_DIR}/ml_daily_position_pnl.csv"
echo "  - ${OUT_DIR}/ml_liquidity_tiers.csv"
echo "  - ${OUT_DIR}/ml_oos_trades.csv"
echo "  - ${OUT_DIR}/ml_latest_signals.csv"
echo "  - 双轨台账（若开启 RECORD_PAPER=1）: ${PAPER_DIR}/paper_track_summary.md"
echo "  - 可在 ./start_workbench.command 打开工作台 Tab 09 交互查看。"
