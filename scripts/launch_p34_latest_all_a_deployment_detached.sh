#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="results/logs/p34_latest_all_a_deployment_${STAMP}.log"

echo "Launching P34 latest all-A research scoring"
echo "Log: $LOG"

nohup bash -lc '
set -euo pipefail
cd '"$(printf '%q' "$ROOT")"'
PY=.venv-p30/bin/python
"$PY" -u scripts/score_p34_latest_all_a_deployment.py \
  --sample-size 3000 \
  --horizons 5 20 30 \
  --weights 0.15 0.55 0.30 \
  --max-global-train-rows 360000 \
  --max-board-train-rows 140000 \
  --hgb-max-iter 80 \
  --hgb-learning-rate 0.03 \
  --hgb-max-leaf-nodes 31 \
  --hgb-l2 0.02 \
  --top-k 30
' > "$LOG" 2>&1 &

echo $! > results/logs/p34_latest_all_a_deployment.pid
echo "PID: $(cat results/logs/p34_latest_all_a_deployment.pid)"
