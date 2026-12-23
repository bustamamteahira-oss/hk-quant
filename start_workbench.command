#!/bin/bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"
PORT="${HKQ_PORT:-8080}"
if [ -x "${REPO_ROOT}/.venv/bin/hkrocket" ]; then
  exec "${REPO_ROOT}/.venv/bin/hkrocket" serve --host 127.0.0.1 --port "$PORT" --open
elif command -v hkrocket >/dev/null 2>&1; then
  exec hkrocket serve --host 127.0.0.1 --port "$PORT" --open
else
  exec python3 -m hkrocket.cli serve --host 127.0.0.1 --port "$PORT" --open
fi
