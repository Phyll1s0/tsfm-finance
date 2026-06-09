#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PID_FILE="results/logs/p30_all_a_scale.pid"
if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if ps -p "$PID" >/dev/null 2>&1; then
    echo "P30 process running: $PID"
  else
    echo "P30 process not running: $PID"
  fi
else
  echo "No PID file found."
fi

echo
echo "Raw symbol files:"
if [[ -d data/raw/baostock/all_a_daily ]]; then
  find data/raw/baostock/all_a_daily -name '*.csv' | wc -l
else
  echo 0
fi

echo
echo "Combined data:"
if [[ -f data/processed/baostock_all_a_daily_ohlcv.csv ]]; then
  ls -lh data/processed/baostock_all_a_daily_ohlcv.csv
  wc -l data/processed/baostock_all_a_daily_ohlcv.csv
else
  echo "not ready"
fi

echo
echo "P30 outputs:"
ls -lh results/metrics/p30_all_a_scale_effect_* 2>/dev/null || true

echo
echo "Latest P30 log tail:"
LATEST_LOG="$(ls -t results/logs/p30_all_a_scale_*.log 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST_LOG" ]]; then
  echo "$LATEST_LOG"
  tail -80 "$LATEST_LOG"
else
  echo "no log yet"
fi
