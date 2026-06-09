#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs results/metrics

PID_FILE="results/logs/p44_soft_moe_full.pid"
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if ps -p "$OLD_PID" >/dev/null 2>&1; then
    echo "P44 full already running: $OLD_PID"
    exit 0
  fi
fi

LOG_FILE="results/logs/p44_soft_moe_full_$(date +%Y%m%d_%H%M%S).log"
nohup python3 scripts/train_p44_soft_moe_all_a.py \
  --sample-size 3000 \
  --horizons 5 20 30 \
  --gate-grid light \
  >"$LOG_FILE" 2>&1 &
PID="$!"
echo "$PID" >"$PID_FILE"

echo "Started P44 full: $PID"
echo "Log: $LOG_FILE"
