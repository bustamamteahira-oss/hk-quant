#!/usr/bin/env bash
# 每日收盘后秒级候选扫描 + 模拟盘前向跟踪台账更新（Phase 2A-5 P0-2）
# 兼容 macOS bash 3.2 与 Linux bash
#
# 用法：
#   ./scripts/run_daily_monitor_local.sh                    # 直接扫描已有数据包并追加/回填台账（~1-3 秒）
#   UPDATE_DATA=1 ./scripts/run_daily_monitor_local.sh      # 先拉取最新日线/报价单/因子、对账复权导出，再扫描并更新台账
#   BACKFILL_SESSIONS=40 ./scripts/run_daily_monitor_local.sh  # 首次预热回放最近 40 个交易日到台账（标记 seeded_replay）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

POLICY_VERSION="${POLICY_VERSION:-policy_v2}"
DATASET_VERSION="${DATASET_VERSION:-v20261223_p2}"
BUNDLE_ROOT="${BUNDLE_ROOT:-dist/hk_market_data}"
BUNDLE_DIR="${BUNDLE_DIR:-${BUNDLE_ROOT}/${DATASET_VERSION}}"
OUTPUT_DIR="${OUTPUT_DIR:-reports/daily_monitor}"
LEDGER_PATH="${LEDGER_PATH:-${OUTPUT_DIR}/paper_track_ledger.csv}"
UPDATE_DATA="${UPDATE_DATA:-0}"
BACKFILL_SESSIONS="${BACKFILL_SESSIONS:-0}"
LOOKBACK_DAYS="${LOOKBACK_DAYS:-10}"
AS_OF="${AS_OF:-}"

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

if [ "${UPDATE_DATA}" = "1" ]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] >>> 增量同步 Tencent / Sina / HKEX 报价单 / 复权因子..."
  "${HKROCKET_BIN}" update-daily --source tencent --lookback-days "${LOOKBACK_DAYS}"
  "${HKROCKET_BIN}" update-daily --source sina --lookback-days "${LOOKBACK_DAYS}"
  if date -v-7d +%Y-%m-%d >/dev/null 2>&1; then
    Q_START="$(date -v-7d +%Y-%m-%d)"
  else
    Q_START="$(date -d '7 days ago' +%Y-%m-%d)"
  fi
  "${HKROCKET_BIN}" sync-hkex-quotations --start "${Q_START}"
  "${HKROCKET_BIN}" sync-factors
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] >>> 对账主线、重建 tr_verified 并覆盖导出数据包..."
  "${HKROCKET_BIN}" reconcile-bars --build-canonical --policy-version "${POLICY_VERSION}" --ordinary-only
  "${HKROCKET_BIN}" build-adjusted-bars --policy-version "${POLICY_VERSION}" --ordinary-only
  "${HKROCKET_BIN}" export-data-product --output-dir "${BUNDLE_ROOT}" --version "$(basename "${BUNDLE_DIR}")" --policy-version "${POLICY_VERSION}" --overwrite
fi

if [ ! -f "${BUNDLE_DIR}/manifest.json" ]; then
  echo "[ERROR] 未找到数据包 manifest.json: ${BUNDLE_DIR}/manifest.json" >&2
  exit 1
fi

if [ "${BACKFILL_SESSIONS}" -gt 0 ]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] >>> 回放预热最近 ${BACKFILL_SESSIONS} 个交易日到模拟盘台账 (seeded_replay)..."
  PT_ARGS=(
    paper-track
    --bundle "${BUNDLE_DIR}"
    --ledger "${LEDGER_PATH}"
    --backfill-sessions "${BACKFILL_SESSIONS}"
  )
  if [ -n "${AS_OF}" ]; then
    PT_ARGS+=(--as-of "${AS_OF}")
  fi
  "${HKROCKET_BIN}" "${PT_ARGS[@]}"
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

echo "[$(date '+%Y-%m-%d %H:%M:%S')] >>> 执行秒级收盘后候选扫描并更新台账..."
"${HKROCKET_BIN}" "${SCAN_ARGS[@]}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 完成！查看 ${OUTPUT_DIR}/daily_scan_latest.md 与 ${OUTPUT_DIR}/paper_track_summary.md"
