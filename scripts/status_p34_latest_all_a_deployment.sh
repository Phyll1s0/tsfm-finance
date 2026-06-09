#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PID_FILE="results/logs/p34_latest_all_a_deployment.pid"
if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if ps -p "$PID" >/dev/null 2>&1; then
    echo "P34 process running: $PID"
  else
    echo "P34 process not running: $PID"
  fi
else
  echo "No P34 PID file found."
fi

echo
echo "P34 outputs:"
ls -lh results/scores/p34_latest_all_a_deployment_scores.csv results/metrics/p34_latest_all_a_deployment_* 2>/dev/null || true

echo
echo "Latest P34 log tail:"
LATEST_LOG="$(ls -t results/logs/p34_latest_all_a_deployment_*.log 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST_LOG" ]]; then
  echo "$LATEST_LOG"
  tail -80 "$LATEST_LOG"
else
  echo "no log yet"
fi
