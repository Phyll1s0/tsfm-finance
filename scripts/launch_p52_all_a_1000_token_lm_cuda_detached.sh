#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p52_all_a_1000_kronos_style_token_lm_cuda}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models

if pgrep -af "train_p52_kronos_style_token_lm.py.*${PREFIX}" >/dev/null; then
  echo "P52 all-A 1000 token LM already running:"
  pgrep -af "train_p52_kronos_style_token_lm.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/train_p52_kronos_style_token_lm.py \
  --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
  --sample-size 1000 \
  --min-history-days 720 \
  --start-date 2016-01-01 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --context-length 60 \
  --prediction-length 30 \
  --epochs 6 \
  --batch-size 256 \
  --d-model 64 \
  --num-layers 2 \
  --num-heads 4 \
  --lr 8e-4 \
  --weight-decay 1e-4 \
  --max-train-samples 200000 \
  --max-val-samples 50000 \
  --max-test-samples 50000 \
  --output-prefix "${PREFIX}" \
  --device cuda \
  --amp \
  >"${LOG_PATH}" 2>&1 &

echo "started P52 all-A 1000 Kronos-style token LM"
echo "pid=$!"
echo "log=${LOG_PATH}"
