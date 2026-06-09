#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${PID_FILE:-results/logs/p97_moe_economic_industry_audit.pid}"
LOG_FILE="${LOG_FILE:-results/logs/p97_moe_economic_industry_audit.log}"
PREFIX="${PREFIX:-results/metrics/p97_moe_economic_industry_audit_remote_p92_scale300}"

echo "P97 MoE economic / industry exposure audit"

if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE")"
  if ps -p "$pid" >/dev/null 2>&1; then
    echo "launcher running: yes pid=$pid"
    ps -p "$pid" -o pid,ppid,etime,%cpu,%mem,rss,stat,cmd
  else
    echo "launcher running: no pid=$pid"
  fi
else
  echo "launcher running: unknown; missing $PID_FILE"
fi

echo
echo "Matched P97 processes:"
ps -eo pid,ppid,etime,%cpu,%mem,rss,stat,cmd | grep -F "build_p97_moe_economic_industry_audit.py" | grep -v grep || true

echo
echo "Output files:"
find "$(dirname "$PREFIX")" -maxdepth 1 -type f -name "$(basename "$PREFIX")*" -printf "%f %s\n" 2>/dev/null | sort || true

echo
echo "Log tail:"
if [[ -f "$LOG_FILE" ]]; then
  tail -80 "$LOG_FILE"
else
  echo "missing $LOG_FILE"
fi
