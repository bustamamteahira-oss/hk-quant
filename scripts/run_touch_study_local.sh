#!/usr/bin/env bash
# 短中线暴涨触达概率蒙特卡洛研究（x 天内曾涨过 +y%，x < 30, y > 10%）
# 兼容 macOS bash 3.2 与 Linux bash
#
# 用法：
#   ./scripts/run_touch_study_local.sh                    # 默认 5,000 组信号 x 6 周期 x 8 目标 = 240,000 组合
#   N_SIGNALS=10000 ./scripts/run_touch_study_local.sh    # 放大到 480,000 组合
#   HORIZONS=3,5,10,15,20,25 TARGETS=0.12,0.15,0.20,0.25,0.30,0.35,0.40,0.50 ./scripts/run_touch_study_local.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=scripts/_progress.sh
source "${SCRIPT_DIR}/_progress.sh"

BUNDLE_ROOT="${BUNDLE_ROOT:-dist/hk_market_data}"
if [ -z "${BUNDLE_DIR:-}" ]; then
  LATEST_MANIFEST="$(ls -1 "${BUNDLE_ROOT}"/*/manifest.json 2>/dev/null | sort | tail -n 1 || true)"
  if [ -z "${LATEST_MANIFEST}" ]; then
    echo "[ERROR] 未在 ${BUNDLE_ROOT} 下找到数据包 manifest.json，请先导出数据包。" >&2
    exit 1
  fi
  BUNDLE_DIR="$(dirname "${LATEST_MANIFEST}")"
fi

DEFAULT_OUT="reports/touch_study_$(TZ=Asia/Hong_Kong date +%Y%m%d)"
BASE_OUT="${OUTPUT_DIR:-${DEFAULT_OUT}}"
OUTPUT_DIR="${BASE_OUT}"
if [ -d "${OUTPUT_DIR}" ] && [ "${OVERWRITE:-0}" != "1" ]; then
  IDX=2
  while [ -d "${BASE_OUT}_${IDX}" ]; do
    IDX=$((IDX + 1))
  done
  OUTPUT_DIR="${BASE_OUT}_${IDX}"
fi

N_SIGNALS="${N_SIGNALS:-5000}"
HORIZONS="${HORIZONS:-3,5,10,15,20,25}"
TARGETS="${TARGETS:-0.12,0.15,0.20,0.25,0.30,0.35,0.40,0.50}"
MIN_TRAIN="${MIN_TRAIN:-500}"
PER_XY_TOP="${PER_XY_TOP:-5}"
SEED="${SEED:-42}"
COOLDOWN="${COOLDOWN:-10}"

HKROCKET_BIN="${REPO_ROOT}/.venv/bin/hkrocket"
if [ ! -x "${HKROCKET_BIN}" ]; then
  if command -v hkrocket >/dev/null 2>&1; then
    HKROCKET_BIN="$(command -v hkrocket)"
  else
    echo "[ERROR] 未找到 .venv/bin/hkrocket，请先确认虚拟环境已安装。" >&2
    exit 1
  fi
fi

hkq_step 1 2 "检查数据包与输出路径 (${BUNDLE_DIR} -> ${OUTPUT_DIR})"
echo "    N_SIGNALS=${N_SIGNALS} | HORIZONS=${HORIZONS} | TARGETS=${TARGETS} | MIN_TRAIN=${MIN_TRAIN}"

RUN_CMD=(
  "${HKROCKET_BIN}" touch-study
  --bundle "${BUNDLE_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --n-signals "${N_SIGNALS}"
  --horizons "${HORIZONS}"
  --targets "${TARGETS}"
  --min-train-signals "${MIN_TRAIN}"
  --per-xy-top "${PER_XY_TOP}"
  --seed "${SEED}"
  --cooldown "${COOLDOWN}"
)

hkq_step 2 2 "启动触达概率研究 (x<30, y>10%)"
if command -v caffeinate >/dev/null 2>&1; then
  hkq_run_heartbeat "Touch Study" caffeinate -i "${RUN_CMD[@]}"
else
  hkq_run_heartbeat "Touch Study" "${RUN_CMD[@]}"
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] $(hkq_progress_bar 2 2) 完成！请查看 ${OUTPUT_DIR}/touch_report.md 与 ${OUTPUT_DIR}/touch_best_by_xy.csv"
