#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs results/metrics

PID_FILE="results/logs/p50_liquidity_guard_v2_full.pid"
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if ps -p "$OLD_PID" >/dev/null 2>&1; then
    echo "P50 liquidity guard v2 full already running: $OLD_PID"
    exit 0
  fi
fi

PY="${PYTHON:-.venv-p30/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

LOG_FILE="results/logs/p50_liquidity_guard_v2_full_$(date +%Y%m%d_%H%M%S).log"
rm -f \
  results/metrics/p50_liquidity_guard_v2_summary.csv \
  results/metrics/p50_liquidity_guard_v2_by_window.csv \
  results/metrics/p50_liquidity_guard_v2_rankic_by_date.csv \
  results/metrics/p50_liquidity_guard_v2_portfolio_by_date.csv \
  results/metrics/p50_liquidity_guard_v2_top_risk_by_date.csv \
  results/metrics/p50_liquidity_guard_v2_regime_breakdown.csv \
  results/metrics/p50_liquidity_guard_v2_report.md
nohup "$PY" -u scripts/evaluate_p48_all_a_lowmem_rolling.py \
  --sample-size 3000 \
  --horizons 20 30 \
  --batch-size 250 \
  --max-train-rows 240000 \
  --summary-output results/metrics/p50_liquidity_guard_v2_summary.csv \
  --window-output results/metrics/p50_liquidity_guard_v2_by_window.csv \
  --rankic-output results/metrics/p50_liquidity_guard_v2_rankic_by_date.csv \
  --portfolio-output results/metrics/p50_liquidity_guard_v2_portfolio_by_date.csv \
  --risk-output results/metrics/p50_liquidity_guard_v2_top_risk_by_date.csv \
  --regime-output results/metrics/p50_liquidity_guard_v2_regime_breakdown.csv \
  --report-output results/metrics/p50_liquidity_guard_v2_report.md \
  >"$LOG_FILE" 2>&1 &
PID="$!"
echo "$PID" >"$PID_FILE"

echo "Started P50 liquidity guard v2 full: $PID"
echo "Log: $LOG_FILE"
