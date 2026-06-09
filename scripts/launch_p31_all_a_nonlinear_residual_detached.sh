#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="results/logs/p31_all_a_nonlinear_residual_${STAMP}.log"

echo "Launching P31 all-A nonlinear residual ranker"
echo "Log: $LOG"

nohup bash -lc '
set -euo pipefail
cd '"$(printf '%q' "$ROOT")"'
PY=.venv-p30/bin/python
"$PY" -u scripts/train_p31_all_a_nonlinear_residual.py \
  --sample-size 1000 \
  --horizons 5 20 30 \
  --max-train-rows 500000 \
  --max-val-fit-rows 250000 \
  --hgb-max-iter 120 \
  --hgb-learning-rate 0.035 \
  --hgb-max-leaf-nodes 31 \
  --hgb-l2 0.01
' > "$LOG" 2>&1 &

echo $! > results/logs/p31_all_a_nonlinear_residual.pid
echo "PID: $(cat results/logs/p31_all_a_nonlinear_residual.pid)"
