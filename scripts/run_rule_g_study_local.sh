#!/usr/bin/env bash
# Stage A：Rule G 过滤池条件归因、开盘跳空分档、流动性衰减与中高流动性异构启动模板研究
# 兼容 macOS bash 3.2 与 Linux bash（纯毛收益口径，忽略交易成本，不修改任何实盘规则）
#
# 用法：
#   ./scripts/run_rule_g_study_local.sh
#   N_BOOT=2000 N_SEEDS=200 ./scripts/run_rule_g_study_local.sh
#   BUNDLE_DIR=dist/hk_market_data/v20261226_p2 ./scripts/run_rule_g_study_local.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=scripts/_progress.sh
source "${SCRIPT_DIR}/_progress.sh"

BUNDLE_ROOT="${BUNDLE_ROOT:-dist/hk_market_data}"
if [ -z "${BUNDLE_DIR:-}" ]; then
  LATEST_MANIFEST="$(ls -1 "${BUNDLE_ROOT}"/*/manifest.json 2>/dev/null | sort | tail -n 1 || true)"
  if [ -n "${LATEST_MANIFEST}" ]; then
    BUNDLE_DIR="$(dirname "${LATEST_MANIFEST}")"
  else
    echo "[ERROR] 未找到数据包 manifest.json，请先指定 BUNDLE_DIR。" >&2
    exit 1
  fi
fi

if [ ! -f "${BUNDLE_DIR}/manifest.json" ]; then
  echo "[ERROR] 未找到数据包 manifest.json: ${BUNDLE_DIR}/manifest.json" >&2
  exit 1
fi

STAMP="$(TZ=Asia/Hong_Kong date +%Y%m%d)"
OUT_DIR="${OUT_DIR:-reports/rule_g_study_${STAMP}}"
HORIZON="${HORIZON:-30}"
FIXED_PT="${FIXED_PT:-0.30}"
FIXED_SL="${FIXED_SL:--0.15}"
COOLDOWN="${COOLDOWN:-10}"
DISCOVERY_FRAC="${DISCOVERY_FRAC:-0.75}"
BLOCK_LEN="${BLOCK_LEN:-30}"
N_BOOT="${N_BOOT:-10000}"
N_SEEDS="${N_SEEDS:-200}"
SEED="${SEED:-42}"

HKROCKET_BIN="${REPO_ROOT}/.venv/bin/hkrocket"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [ ! -x "${HKROCKET_BIN}" ]; then
  if command -v hkrocket >/dev/null 2>&1; then
    HKROCKET_BIN="$(command -v hkrocket)"
    PYTHON_BIN="$(command -v python3)"
  else
    echo "[ERROR] 未找到 .venv/bin/hkrocket，请先确认虚拟环境已安装。" >&2
    exit 1
  fi
fi

mkdir -p reports
LOG_FILE="reports/rule_g_study_$(TZ=Asia/Hong_Kong date +%Y%m%dT%H%M%S).log"

ALLOW_STALE="${ALLOW_STALE:-0}"
hkq_step 1 2 "检查数据包新鲜度 (${BUNDLE_DIR})"
"${PYTHON_BIN}" - "${BUNDLE_DIR}" "${ALLOW_STALE}" <<'PY'
import sys
from pathlib import Path

bdir = Path(sys.argv[1])
allow_stale = str(sys.argv[2]).strip() == "1"
try:
    import pandas as pd
    from hkrocket.calendar import check_bundle_freshness

    bars = pd.read_parquet(bdir / "daily_bars_tr_verified.parquet", columns=["trade_date"])
    info = check_bundle_freshness(None if bars.empty else pd.to_datetime(bars["trade_date"]).dt.date.max())
    if info["status"] in ("stale", "unverified"):
        if allow_stale:
            print(f"  [WARN] [{info['status']}] 数据包 {bdir.name}: {info['message']} (ALLOW_STALE=1 已放行)")
        else:
            print(
                f"  [ERROR] [{info['status']}] 数据包 {bdir.name}: {info['message']} "
                "（如需研究历史数据包，请显式设置 ALLOW_STALE=1）",
                file=sys.stderr,
            )
            sys.exit(2)
    else:
        print(f"  [OK] 数据包 {bdir.name} 数据新鲜度: fresh ({info['target_date']})")
except SystemExit:
    raise
except Exception as exc:
    if allow_stale:
        print(f"  [WARN] [unverified] 数据包 {bdir.name}: 无法验证新鲜度 ({type(exc).__name__}: {exc}) (ALLOW_STALE=1 已放行)")
    else:
        print(
            f"  [ERROR] [unverified] 数据包 {bdir.name}: 无法验证新鲜度 ({type(exc).__name__}: {exc}) "
            "（如需放行，请显式设置 ALLOW_STALE=1）",
            file=sys.stderr,
        )
        sys.exit(2)
PY

mkdir -p "$(dirname "${OUT_DIR}")"
hkq_step 2 2 "运行 Stage A Rule G 归因与流动性衰减研究 -> ${OUT_DIR}"
CMD=(
  "${HKROCKET_BIN}" rule-g-study
  --bundle "${BUNDLE_DIR}"
  --output-dir "${OUT_DIR}"
  --horizon "${HORIZON}"
  --fixed-pt "${FIXED_PT}"
  --fixed-sl "${FIXED_SL}"
  --cooldown "${COOLDOWN}"
  --discovery-frac "${DISCOVERY_FRAC}"
  --block-len "${BLOCK_LEN}"
  --n-boot "${N_BOOT}"
  --n-random-seeds "${N_SEEDS}"
  --seed "${SEED}"
)
hkq_run_heartbeat "Stage A Rule G 研究" "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] $(hkq_progress_bar 2 2) 完成！报告目录: ${OUT_DIR}"
echo "  - ${OUT_DIR}/rule_g_study_report.md"
echo "  - ${OUT_DIR}/rule_g_label_status_audit.csv"
echo "  - ${OUT_DIR}/rule_g_bad_bar_diagnostics.csv"
echo "  - ${OUT_DIR}/rule_g_gap_buckets.csv"
echo "  - ${OUT_DIR}/rule_g_condition_ablation.csv"
echo "  - ${OUT_DIR}/rule_g_interactions.csv"
echo "  - ${OUT_DIR}/rule_g_liquidity_tiers.csv"
echo "  - ${OUT_DIR}/rule_g_adv20_matrix.csv"
echo "  - ${OUT_DIR}/rule_g_high_liq_candidates.csv"
echo "  - ${OUT_DIR}/rule_g_regime_sensitivity.csv"
echo "  - ${OUT_DIR}/rule_g_cost_sensitivity.csv"
echo "  - 日志: ${LOG_FILE}"
