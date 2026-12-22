#!/usr/bin/env bash
# macOS 双击启动器：在 Finder 中双击即可打开终端并显示 hk-quant 一键运行菜单
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

chmod +x "${SCRIPT_DIR}/run_full_local.sh"

RC=0
bash "${SCRIPT_DIR}/run_full_local.sh" "$@" || RC=$?

echo ""
echo "执行结束（退出码: ${RC}）。按回车键关闭窗口..."
read -r _ || true
exit "${RC}"
