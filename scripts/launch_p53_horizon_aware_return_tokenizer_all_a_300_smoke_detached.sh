#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p53_all_a_300_horizon_aware_return_tokenizer_smoke_cuda}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models

if pgrep -af "train_p53_return_aware_tokenizer.py.*${PREFIX}" >/dev/null; then
  echo "P53.9 horizon-aware return tokenizer all-A 300 smoke already running:"
  pgrep -af "train_p53_return_aware_tokenizer.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/train_p53_return_aware_tokenizer.py \
  --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
  --sample-size 300 \
  --min-history-days 720 \
  --start-date 2016-01-01 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --context-length 60 \
  --prediction-length 30 \
  --horizons 1 5 20 30 \
  --epochs 5 \
  --batch-size 512 \
  --d-model 96 \
  --s1-vocab-size 64 \
  --s2-vocab-size 128 \
  --balance-weight 0.02 \
  --return-weight 0.22 \
  --direction-weight 0.08 \
  --horizon-loss-weights 0.50 0.75 1.75 2.25 \
  --horizon-score-weights 0.25 0.50 2.00 2.50 \
  --max-train-samples 80000 \
  --max-val-samples 20000 \
  --max-test-samples 20000 \
  --output-prefix "${PREFIX}" \
  --device cuda \
  --amp \
  >"${LOG_PATH}" 2>&1 &

echo "started P53.9 horizon-aware return tokenizer all-A 300 smoke"
echo "pid=$!"
echo "log=${LOG_PATH}"
