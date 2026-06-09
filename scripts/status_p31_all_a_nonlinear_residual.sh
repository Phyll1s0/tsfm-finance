#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PID_FILE="results/logs/p31_all_a_nonlinear_residual.pid"
if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if ps -p "$PID" >/dev/null 2>&1; then
    echo "P31 process running: $PID"
  else
    echo "P31 process not running: $PID"
  fi
else
  echo "No P31 PID file found."
fi

echo
echo "P31 outputs:"
ls -lh results/metrics/p31_all_a_nonlinear_residual_* 2>/dev/null || true

echo
echo "Latest P31 log tail:"
LATEST_LOG="$(ls -t results/logs/p31_all_a_nonlinear_residual_*.log 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST_LOG" ]]; then
  echo "$LATEST_LOG"
  tail -80 "$LATEST_LOG"
else
  echo "no log yet"
fi
