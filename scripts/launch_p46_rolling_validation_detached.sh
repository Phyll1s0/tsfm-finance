#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs results/metrics

PID_FILE="results/logs/p46_rolling_validation.pid"
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if ps -p "$OLD_PID" >/dev/null 2>&1; then
    echo "P46 rolling validation already running: $OLD_PID"
    exit 0
  fi
fi

LOG_FILE="results/logs/p46_rolling_validation_$(date +%Y%m%d_%H%M%S).log"
nohup python3 scripts/evaluate_p46_all_a_rolling_validation.py \
  --sample-size 1000 \
  --horizons 20 30 \
  >"$LOG_FILE" 2>&1 &
PID="$!"
echo "$PID" >"$PID_FILE"

echo "Started P46 rolling validation: $PID"
echo "Log: $LOG_FILE"
