#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="results/logs/p33_board_neutral_moe_${STAMP}.log"

echo "Launching P33 board-neutral MoE audit"
echo "Log: $LOG"

nohup bash -lc '
set -euo pipefail
cd '"$(printf '%q' "$ROOT")"'
PY=.venv-p30/bin/python
"$PY" -u scripts/train_p33_board_neutral_moe.py \
  --sample-size 3000 \
  --horizons 5 20 30 \
  --max-global-train-rows 320000 \
  --max-board-train-rows 120000 \
  --hgb-max-iter 70 \
  --hgb-learning-rate 0.03 \
  --hgb-max-leaf-nodes 31 \
  --hgb-l2 0.02
' > "$LOG" 2>&1 &

echo $! > results/logs/p33_board_neutral_moe.pid
echo "PID: $(cat results/logs/p33_board_neutral_moe.pid)"
