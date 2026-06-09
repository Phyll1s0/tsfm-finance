#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p53_all_a_1000_h5_aware_return_tokenizer_adapt_cuda}"
INIT_PREFIX="${INIT_PREFIX:-p53_all_a_300_horizon_aware_return_tokenizer_smoke_cuda}"
INIT_CKPT="results/models/${INIT_PREFIX}.pt"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models

if [[ ! -f "${INIT_CKPT}" ]]; then
  echo "missing init checkpoint: ${INIT_CKPT}" >&2
  exit 1
fi

if pgrep -af "train_p53_return_aware_tokenizer.py.*${PREFIX}" >/dev/null; then
  echo "P53.13.5 h5-aware tokenizer adaptation already running:"
  pgrep -af "train_p53_return_aware_tokenizer.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/train_p53_return_aware_tokenizer.py \
  --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
  --sample-size 1000 \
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
  --horizon-loss-weights 1.25 2.50 0.75 0.50 \
  --horizon-score-weights 0.75 2.50 0.50 0.25 \
  --max-train-samples 160000 \
  --max-val-samples 40000 \
  --max-test-samples 40000 \
  --init-checkpoint "${INIT_CKPT}" \
  --output-prefix "${PREFIX}" \
  --device cuda \
  --amp \
  >"${LOG_PATH}" 2>&1 &

echo "started P53.13.5 h5-aware tokenizer adaptation"
echo "pid=$!"
echo "log=${LOG_PATH}"
