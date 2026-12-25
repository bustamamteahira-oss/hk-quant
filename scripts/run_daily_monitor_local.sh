#!/usr/bin/env bash
# 每日收盘后秒级候选扫描 + 模拟盘前向跟踪台账更新（Phase 2A-5 P0-2）
# 兼容 macOS bash 3.2 与 Linux bash
#
# 用法：
#   ./scripts/run_daily_monitor_local.sh                    # 直接扫描已有数据包并追加/回填台账（~1-3 秒）
#   UPDATE_DATA=1 ./scripts/run_daily_monitor_local.sh      # 先拉取最新日线/报价单/因子、对账复权导出，再扫描并更新台账
#   UPDATE_DATA=1 SKIP_BARS=1 ./scripts/run_daily_monitor_local.sh  # 跳过已完成的 Tencent/Sina 拉取，从 HKEX 报价单续跑
#   BACKFILL_SESSIONS=40 ./scripts/run_daily_monitor_local.sh  # 首次预热回放最近 40 个交易日到台账（标记 seeded_replay）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=scripts/_progress.sh
source "${SCRIPT_DIR}/_progress.sh"

POLICY_VERSION="${POLICY_VERSION:-policy_v2}"
BUNDLE_ROOT="${BUNDLE_ROOT:-dist/hk_market_data}"
OUTPUT_DIR="${OUTPUT_DIR:-reports/daily_monitor}"
LEDGER_PATH="${LEDGER_PATH:-${OUTPUT_DIR}/paper_track_ledger.csv}"
UPDATE_DATA="${UPDATE_DATA:-0}"
SKIP_BARS="${SKIP_BARS:-0}"
OVERWRITE="${OVERWRITE:-0}"
BACKFILL_SESSIONS="${BACKFILL_SESSIONS:-0}"
LOOKBACK_DAYS="${LOOKBACK_DAYS:-10}"
AS_OF="${AS_OF:-}"

if [ -z "${DATASET_VERSION:-}" ]; then
  if [ "${UPDATE_DATA}" = "1" ]; then
    BASE_VER="v$(TZ=Asia/Hong_Kong date +%Y%m%d)_p2"
    DATASET_VERSION="${BASE_VER}"
    if [ "${OVERWRITE}" != "1" ] && [ -d "${BUNDLE_ROOT}/${DATASET_VERSION}" ]; then
      IDX=2
      while [ -d "${BUNDLE_ROOT}/${BASE_VER}_${IDX}" ]; do
        IDX=$((IDX + 1))
      done
      DATASET_VERSION="${BASE_VER}_${IDX}"
    fi
  else
    LATEST_MANIFEST="$(ls -1 "${BUNDLE_ROOT}"/*/manifest.json 2>/dev/null | sort | tail -n 1 || true)"
    if [ -n "${LATEST_MANIFEST}" ]; then
      DATASET_VERSION="$(basename "$(dirname "${LATEST_MANIFEST}")")"
    else
      DATASET_VERSION="v20261223_p2"
    fi
  fi
fi
BUNDLE_DIR="${BUNDLE_DIR:-${BUNDLE_ROOT}/${DATASET_VERSION}}"

HKROCKET_BIN="${REPO_ROOT}/.venv/bin/hkrocket"
if [ ! -x "${HKROCKET_BIN}" ]; then
  if command -v hkrocket >/dev/null 2>&1; then
    HKROCKET_BIN="$(command -v hkrocket)"
  else
    echo "[ERROR] 未找到 .venv/bin/hkrocket，请先确认虚拟环境已安装。" >&2
    exit 1
  fi
fi

mkdir -p "${OUTPUT_DIR}"

DM_TOTAL=1
DM_CUR=0
if [ "${UPDATE_DATA}" = "1" ]; then
  DM_TOTAL=$((DM_TOTAL + 5))
  if [ "${SKIP_BARS}" != "1" ]; then
    DM_TOTAL=$((DM_TOTAL + 2))
  fi
fi
if [ "${BACKFILL_SESSIONS}" -gt 0 ]; then
  DM_TOTAL=$((DM_TOTAL + 1))
fi

if [ "${UPDATE_DATA}" = "1" ]; then
  if [ "${SKIP_BARS}" = "1" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] >>> SKIP_BARS=1：跳过 Tencent / Sina 日线拉取，直接续跑 HKEX 报价单与后续步骤..."
  else
    DM_CUR=$((DM_CUR + 1))
    hkq_step "${DM_CUR}" "${DM_TOTAL}" "增量同步 Tencent 日线 (lookback=${LOOKBACK_DAYS}d)"
    hkq_run_heartbeat "Tencent 日线" "${HKROCKET_BIN}" update-daily --source tencent --lookback-days "${LOOKBACK_DAYS}"
    DM_CUR=$((DM_CUR + 1))
    hkq_step "${DM_CUR}" "${DM_TOTAL}" "增量同步 Sina 日线 (lookback=${LOOKBACK_DAYS}d)"
    hkq_run_heartbeat "Sina 日线" "${HKROCKET_BIN}" update-daily --source sina --lookback-days "${LOOKBACK_DAYS}"
  fi
  Q_END="${Q_END:-$(TZ=Asia/Hong_Kong date +%Y-%m-%d)}"
  if [ -n "${Q_START:-}" ]; then
    Q_START_VAL="${Q_START}"
  elif TZ=Asia/Hong_Kong date -v-7d +%Y-%m-%d >/dev/null 2>&1; then
    Q_START_VAL="$(TZ=Asia/Hong_Kong date -v-"${LOOKBACK_DAYS}"d +%Y-%m-%d)"
  else
    Q_START_VAL="$(TZ=Asia/Hong_Kong date -d "${LOOKBACK_DAYS} days ago" +%Y-%m-%d)"
  fi
  DM_CUR=$((DM_CUR + 1))
  hkq_step "${DM_CUR}" "${DM_TOTAL}" "同步 HKEX 报价单 (${Q_START_VAL} ~ ${Q_END})"
  hkq_run_heartbeat "HKEX 报价单" "${HKROCKET_BIN}" sync-hkex-quotations --start "${Q_START_VAL}" --end "${Q_END}"
  DM_CUR=$((DM_CUR + 1))
  hkq_step "${DM_CUR}" "${DM_TOTAL}" "同步 Sina 复权因子"
  hkq_run_heartbeat "复权因子同步" "${HKROCKET_BIN}" sync-factors
  DM_CUR=$((DM_CUR + 1))
  hkq_step "${DM_CUR}" "${DM_TOTAL}" "跨源对账主线 (${POLICY_VERSION})"
  hkq_run_heartbeat "跨源对账" "${HKROCKET_BIN}" reconcile-bars --build-canonical --policy-version "${POLICY_VERSION}" --ordinary-only
  DM_CUR=$((DM_CUR + 1))
  hkq_step "${DM_CUR}" "${DM_TOTAL}" "重建 tr_verified 前复权序列"
  hkq_run_heartbeat "tr_verified 重建" "${HKROCKET_BIN}" build-adjusted-bars --policy-version "${POLICY_VERSION}" --ordinary-only
  EXPORT_ARGS=(
    export-data-product
    --output-dir "${BUNDLE_ROOT}"
    --version "$(basename "${BUNDLE_DIR}")"
    --policy-version "${POLICY_VERSION}"
  )
  if [ "${OVERWRITE}" = "1" ]; then
    EXPORT_ARGS+=(--overwrite)
  fi
  DM_CUR=$((DM_CUR + 1))
  hkq_step "${DM_CUR}" "${DM_TOTAL}" "导出只读 Parquet 数据包 (${DATASET_VERSION})"
  hkq_run_heartbeat "导出数据包" "${HKROCKET_BIN}" "${EXPORT_ARGS[@]}"
fi

if [ ! -f "${BUNDLE_DIR}/manifest.json" ]; then
  echo "[ERROR] 未找到数据包 manifest.json: ${BUNDLE_DIR}/manifest.json" >&2
  exit 1
fi

if [ "${BACKFILL_SESSIONS}" -gt 0 ]; then
  DM_CUR=$((DM_CUR + 1))
  hkq_step "${DM_CUR}" "${DM_TOTAL}" "回放预热最近 ${BACKFILL_SESSIONS} 个交易日到模拟盘台账 (seeded_replay)"
  PT_ARGS=(
    paper-track
    --bundle "${BUNDLE_DIR}"
    --ledger "${LEDGER_PATH}"
    --backfill-sessions "${BACKFILL_SESSIONS}"
  )
  if [ -n "${AS_OF}" ]; then
    PT_ARGS+=(--as-of "${AS_OF}")
  fi
  hkq_run_heartbeat "台账回放" "${HKROCKET_BIN}" "${PT_ARGS[@]}"
fi

SCAN_ARGS=(
  daily-scan
  --bundle "${BUNDLE_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --ledger "${LEDGER_PATH}"
  --update-ledger
)
if [ -n "${AS_OF}" ]; then
  SCAN_ARGS+=(--as-of "${AS_OF}")
fi

DM_CUR=$((DM_CUR + 1))
hkq_step "${DM_CUR}" "${DM_TOTAL}" "执行秒级收盘后候选扫描并更新台账"
hkq_run_heartbeat "每日扫描" "${HKROCKET_BIN}" "${SCAN_ARGS[@]}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] $(hkq_progress_bar "${DM_TOTAL}" "${DM_TOTAL}") 完成！查看 ${OUTPUT_DIR}/daily_scan_latest.md 与 ${OUTPUT_DIR}/paper_track_summary.md"
