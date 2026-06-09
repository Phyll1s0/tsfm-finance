#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PID_FILE="results/logs/p33_board_neutral_moe.pid"
if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if ps -p "$PID" >/dev/null 2>&1; then
    echo "P33 process running: $PID"
  else
    echo "P33 process not running: $PID"
  fi
else
  echo "No P33 PID file found."
fi

echo
echo "P33 outputs:"
ls -lh results/metrics/p33_board_neutral_moe_* 2>/dev/null || true

echo
echo "Latest P33 log tail:"
LATEST_LOG="$(ls -t results/logs/p33_board_neutral_moe_*.log 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST_LOG" ]]; then
  echo "$LATEST_LOG"
  tail -100 "$LATEST_LOG"
else
  echo "no log yet"
fi
