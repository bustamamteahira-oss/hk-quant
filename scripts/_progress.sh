#!/usr/bin/env bash
# Bash 3.2 兼容的进度条与心跳提示工具（供 scripts/*.sh source 使用）

hkq_fmt_sec() {
  local s="${1:-0}"
  if [ "${s}" -lt 60 ]; then
    printf "%ds" "${s}"
  elif [ "${s}" -lt 3600 ]; then
    printf "%dm%02ds" "$((s / 60))" "$((s % 60))"
  else
    printf "%dh%02dm" "$((s / 3600))" "$(((s % 3600) / 60))"
  fi
}

hkq_progress_bar() {
  local cur="${1:-0}"
  local tot="${2:-1}"
  local width="${3:-20}"
  if [ "${tot}" -le 0 ]; then
    tot=1
  fi
  if [ "${cur}" -gt "${tot}" ]; then
    cur="${tot}"
  fi
  if [ "${cur}" -lt 0 ]; then
    cur=0
  fi
  local filled=$((cur * width / tot))
  local empty=$((width - filled))
  local bar=""
  local i=0
  while [ "${i}" -lt "${filled}" ]; do
    bar="${bar}█"
    i=$((i + 1))
  done
  i=0
  while [ "${i}" -lt "${empty}" ]; do
    bar="${bar}░"
    i=$((i + 1))
  done
  local pct=$((cur * 100 / tot))
  printf "[%s] %3d%% (%d/%d)" "${bar}" "${pct}" "${cur}" "${tot}"
}

hkq_step() {
  local cur="${1:-1}"
  local tot="${2:-1}"
  shift 2
  local msg="$*"
  printf "[%s] %s %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$(hkq_progress_bar "${cur}" "${tot}")" "${msg}"
}

hkq_run_heartbeat() {
  local label="$1"
  shift
  local interval="${HKQ_HEARTBEAT_SEC:-30}"
  local t0
  t0="$(date +%s)"
  local hb_pid=""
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
        printf "[%s] [心跳] %s 仍在运行，已耗时 %s ...\n" "$(date '+%Y-%m-%d %H:%M:%S')" "${label}" "$(hkq_fmt_sec "${elapsed}")" >&2
      done
    ) &
    hb_pid=$!
  fi

  local rc=0
  if "$@"; then
    rc=0
  else
    rc=$?
  fi

  if [ -n "${hb_pid}" ]; then
    kill "${hb_pid}" 2>/dev/null || true
    wait "${hb_pid}" 2>/dev/null || true
  fi

  local t1 dur
  t1="$(date +%s)"
  dur=$((t1 - t0))
  if [ "${rc}" -eq 0 ]; then
    printf "[%s] [完成] %s（耗时 %s）\n" "$(date '+%Y-%m-%d %H:%M:%S')" "${label}" "$(hkq_fmt_sec "${dur}")"
  else
    printf "[%s] [失败 rc=%d] %s（耗时 %s）\n" "$(date '+%Y-%m-%d %H:%M:%S')" "${rc}" "${label}" "$(hkq_fmt_sec "${dur}")" >&2
  fi
  return "${rc}"
}
