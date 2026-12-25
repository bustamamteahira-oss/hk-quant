#!/usr/bin/env bash
# Phase 2A-4 本地一键运行脚本（严格 XHKG 交易日窗口 + raw vs tr_verified 真实归因 + 杂交规则 + 全市场扫描）
# 兼容 macOS bash 3.2 与 Linux bash
#
# 用法：
#   ./scripts/run_phase2a4_local.sh
#
# 可选环境变量：
#   REFRESH_TR=1           # 先重跑 build-adjusted-bars 以应用 PR #8 的 02473 stale_raw_on_ex_date 隔离并覆盖数据包
#   OVERWRITE_BUNDLE=1     # 强制重新导出 v1.0.0 Parquet 数据包
#   SAVE_FEATURES=1        # 额外导出全量因果特征 Parquet（供 ML/明细查询）
#   POLICY_VERSION=policy_v2
#   DATASET_VERSION=v20261223_p2
#   OUTPUT_DIR=reports/phase2a4_surge_study

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

POLICY_VERSION="${POLICY_VERSION:-policy_v2}"
DATASET_VERSION="${DATASET_VERSION:-v$(date -u +%Y%m%d)_p2}"
BUNDLE_ROOT="${BUNDLE_ROOT:-dist/hk_market_data}"
BUNDLE_DIR="${BUNDLE_DIR:-${BUNDLE_ROOT}/${DATASET_VERSION}}"
OUTPUT_DIR="${OUTPUT_DIR:-reports/phase2a4_surge_study}"
HORIZONS="${HORIZONS:-10,20,30}"
PRIMARY_HORIZON="${PRIMARY_HORIZON:-20}"
PROFIT_TAKE="${PROFIT_TAKE:-0.30}"
STOP_LOSS="${STOP_LOSS:--0.15}"
COOLDOWN="${COOLDOWN:-10}"
CA_PROX="${CA_PROX:-5}"
REFRESH_TR="${REFRESH_TR:-0}"
SAVE_FEATURES="${SAVE_FEATURES:-0}"
OVERWRITE_BUNDLE="${OVERWRITE_BUNDLE:-0}"
SKIP_EXPORT="${SKIP_EXPORT:-0}"
USE_CAFFEINATE="${USE_CAFFEINATE:-1}"

if [ "${REFRESH_TR}" = "1" ]; then
  OVERWRITE_BUNDLE=1
fi

if [ "${USE_CAFFEINATE}" = "1" ] && [ "$(uname -s)" = "Darwin" ] && command -v caffeinate >/dev/null 2>&1 && [ -z "${HKQ_CAFFEINATED:-}" ]; then
  echo "检测到 macOS，自动启用 caffeinate -i 防止运行途中休眠..."
  export HKQ_CAFFEINATED=1
  exec caffeinate -i bash "${SCRIPT_PATH}" "$@"
fi

HKROCKET_BIN="${REPO_ROOT}/.venv/bin/hkrocket"
if [ ! -x "${HKROCKET_BIN}" ]; then
  if command -v hkrocket >/dev/null 2>&1; then
    HKROCKET_BIN="$(command -v hkrocket)"
  else
    echo "[ERROR] 未找到 .venv/bin/hkrocket，请先确认虚拟环境已安装。" >&2
    exit 1
  fi
fi

mkdir -p "${REPO_ROOT}/reports"
LOG_FILE="${REPO_ROOT}/reports/phase2a4_surge_study_$(date -u +%Y%m%dT%H%M%SZ).log"
: > "${LOG_FILE}"

log_msg() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "${LOG_FILE}"
}

# shellcheck source=scripts/_progress.sh
source "${SCRIPT_DIR}/_progress.sh"

log_msg "日志文件: ${LOG_FILE}"
log_msg "策略口径: POLICY_VERSION=${POLICY_VERSION} | 数据包: ${BUNDLE_DIR} | 输出目录: ${OUTPUT_DIR}"
log_msg "Phase 2A-4: 严格 XHKG RANGE 窗口 | 纯毛收益无交易成本 | REFRESH_TR=${REFRESH_TR}"

P4_TOT=2
P4_CUR=0
if [ "${REFRESH_TR}" = "1" ]; then
  P4_TOT=3
  P4_CUR=1
  hkq_step "${P4_CUR}" "${P4_TOT}" "刷新 tr_verified（应用 stale_raw_on_ex_date 隔离）" | tee -a "${LOG_FILE}"
  hkq_run_heartbeat "tr_verified 刷新" "${HKROCKET_BIN}" build-adjusted-bars --policy-version "${POLICY_VERSION}" --ordinary-only 2>&1 | tee -a "${LOG_FILE}"
fi

P4_CUR=$((P4_CUR + 1))
if [ "${SKIP_EXPORT}" != "1" ]; then
  if [ -f "${BUNDLE_DIR}/manifest.json" ] && [ "${OVERWRITE_BUNDLE}" != "1" ]; then
    hkq_step "${P4_CUR}" "${P4_TOT}" "复用已有数据包 ${BUNDLE_DIR}（跳过导出）" | tee -a "${LOG_FILE}"
  else
    EXPORT_ARGS=(
      export-data-product
      --output-dir "${BUNDLE_ROOT}"
      --version "$(basename "${BUNDLE_DIR}")"
      --policy-version "${POLICY_VERSION}"
    )
    if [ "${OVERWRITE_BUNDLE}" = "1" ]; then
      EXPORT_ARGS+=(--overwrite)
    fi
    hkq_step "${P4_CUR}" "${P4_TOT}" "导出独立数据产品 v1.0.0 Parquet 包" | tee -a "${LOG_FILE}"
    hkq_run_heartbeat "导出数据包" "${HKROCKET_BIN}" "${EXPORT_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
  fi
else
  hkq_step "${P4_CUR}" "${P4_TOT}" "跳过数据包导出 (SKIP_EXPORT=1)" | tee -a "${LOG_FILE}"
fi

if [ ! -f "${BUNDLE_DIR}/manifest.json" ]; then
  log_msg "[ERROR] 未找到数据包 manifest.json: ${BUNDLE_DIR}/manifest.json"
  exit 1
fi

STUDY_ARGS=(
  surge-study
  --bundle "${BUNDLE_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --horizons "${HORIZONS}"
  --primary-horizon "${PRIMARY_HORIZON}"
  --profit-take "${PROFIT_TAKE}"
  --stop-loss "${STOP_LOSS}"
  --cooldown "${COOLDOWN}"
  --ca-proximity-sessions "${CA_PROX}"
)
if [ "${SAVE_FEATURES}" = "1" ]; then
  STUDY_ARGS+=(--save-features)
fi

P4_CUR=$((P4_CUR + 1))
hkq_step "${P4_CUR}" "${P4_TOT}" "运行 Phase 2A-4 严格 XHKG 窗口研究套件" | tee -a "${LOG_FILE}"
hkq_run_heartbeat "Phase 2A-4 研究" "${HKROCKET_BIN}" "${STUDY_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"

log_msg "$(hkq_progress_bar "${P4_TOT}" "${P4_TOT}") 完成！汇总报告: ${OUTPUT_DIR}/surge_study_latest.md"
log_msg "新增/更新文件:"
log_msg "  - ${OUTPUT_DIR}/window_coverage_diagnostics.csv"
log_msg "  - ${OUTPUT_DIR}/raw_vs_tr_attribution.csv"
log_msg "  - ${OUTPUT_DIR}/raw_vs_tr_flip_securities.csv"
log_msg "  - ${OUTPUT_DIR}/tr_verified_status_counts.csv"
log_msg "  - ${OUTPUT_DIR}/rv_20_tier_diagnostics.csv"
log_msg "  - ${OUTPUT_DIR}/latest_candidates_full_market.csv"
