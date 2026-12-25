#!/bin/bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"
PORT="${HKQ_PORT:-8080}"
set +e
if [ -x "${REPO_ROOT}/.venv/bin/hkrocket" ]; then
  "${REPO_ROOT}/.venv/bin/hkrocket" serve --host 127.0.0.1 --port "$PORT" --open
  rc=$?
elif command -v hkrocket >/dev/null 2>&1; then
  hkrocket serve --host 127.0.0.1 --port "$PORT" --open
  rc=$?
else
  python3 -m hkrocket.cli serve --host 127.0.0.1 --port "$PORT" --open
  rc=$?
fi
set -e
if [ "$rc" -ne 0 ]; then
  echo ""
  echo "[ERROR] 工作台启动失败（退出码 ${rc}）。"
  echo "请检查端口 ${PORT} 是否被占用，或是否已安装虚拟环境依赖 (.venv/bin/hkrocket)。"
  if [ -t 0 ]; then
    read -r -p "按回车键关闭窗口..." _dummy || true
  fi
  exit "$rc"
fi
