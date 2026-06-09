#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="results/logs/p31b_all_a_nonlinear_residual_3000_${STAMP}.log"

echo "Launching P31b all-A 3000-pool nonlinear residual ranker"
echo "Log: $LOG"

nohup bash -lc '
set -euo pipefail
cd '"$(printf '%q' "$ROOT")"'
PY=.venv-p30/bin/python
"$PY" -u scripts/train_p31_all_a_nonlinear_residual.py \
  --sample-size 3000 \
  --horizons 5 20 30 \
  --max-train-rows 400000 \
  --max-val-fit-rows 160000 \
  --hgb-max-iter 80 \
  --hgb-learning-rate 0.03 \
  --hgb-max-leaf-nodes 31 \
  --hgb-l2 0.02 \
  --summary-output results/metrics/p31b_all_a_nonlinear_residual_3000_summary.csv \
  --rankic-output results/metrics/p31b_all_a_nonlinear_residual_3000_rankic_by_date.csv \
  --portfolio-output results/metrics/p31b_all_a_nonlinear_residual_3000_portfolio_by_date.csv \
  --report-output results/metrics/p31b_all_a_nonlinear_residual_3000_report.md
' > "$LOG" 2>&1 &

echo $! > results/logs/p31b_all_a_nonlinear_residual_3000.pid
echo "PID: $(cat results/logs/p31b_all_a_nonlinear_residual_3000.pid)"
