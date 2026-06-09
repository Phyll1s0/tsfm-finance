#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs results/metrics

PID_FILE="results/logs/p48_lowmem_rolling_smoke.pid"
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if ps -p "$OLD_PID" >/dev/null 2>&1; then
    echo "P48 lowmem smoke already running: $OLD_PID"
    exit 0
  fi
fi

PY="${PYTHON:-.venv-p30/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

LOG_FILE="results/logs/p48_lowmem_rolling_smoke_$(date +%Y%m%d_%H%M%S).log"
nohup "$PY" -u scripts/evaluate_p48_all_a_lowmem_rolling.py \
  --sample-size 3000 \
  --horizons 20 \
  --max-windows 1 \
  --batch-size 250 \
  --max-train-rows 180000 \
  --summary-output results/metrics/p48_lowmem_rolling_smoke_summary.csv \
  --window-output results/metrics/p48_lowmem_rolling_smoke_by_window.csv \
  --rankic-output results/metrics/p48_lowmem_rolling_smoke_rankic_by_date.csv \
  --portfolio-output results/metrics/p48_lowmem_rolling_smoke_portfolio_by_date.csv \
  --risk-output results/metrics/p48_lowmem_rolling_smoke_top_risk_by_date.csv \
  --regime-output results/metrics/p48_lowmem_regime_smoke_breakdown.csv \
  --report-output results/metrics/p48_lowmem_rolling_smoke_report.md \
  >"$LOG_FILE" 2>&1 &
PID="$!"
echo "$PID" >"$PID_FILE"

echo "Started P48 lowmem rolling smoke: $PID"
echo "Log: $LOG_FILE"
