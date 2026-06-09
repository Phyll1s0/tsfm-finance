#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${PID_FILE:-results/logs/p99_p95b_scale1000_failure_diagnostic.pid}"
LOG="${LOG:-results/logs/p99_p95b_scale1000_failure_diagnostic.log}"
PREFIX="${PREFIX:-results/metrics/p99_p95b_scale1000_failure_diagnostic}"

echo "P99 P95b scale=1000 failure diagnostic"
if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE" || true)"
  if [[ -n "${pid}" ]] && ps -p "$pid" >/dev/null 2>&1; then
    echo "running: yes pid=$pid"
    ps -o pid,ppid,etime,%cpu,%mem,rss,stat,cmd -p "$pid" || true
  else
    echo "running: no stale_pid=${pid:-}"
  fi
else
  echo "running: no pid_file_missing"
fi

echo
echo "Matched processes:"
pgrep -af "build_p99_scale_failure_diagnostic.py|p99_p95b_scale1000_failure" || true

echo
echo "Outputs:"
find results/metrics -maxdepth 1 -type f -name "$(basename "$PREFIX")*" -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' 2>/dev/null | sort || true

echo
echo "Log tail:"
if [[ -f "$LOG" ]]; then
  tail -n 60 "$LOG" || true
else
  echo "missing log $LOG"
fi
