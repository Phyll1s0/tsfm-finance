#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p53_all_a_300_learned_kline_tokenizer_smoke_cuda}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models

if pgrep -af "train_p53_learned_kline_tokenizer.py.*${PREFIX}" >/dev/null; then
  echo "P53 learned tokenizer all-A 300 smoke already running:"
  pgrep -af "train_p53_learned_kline_tokenizer.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/train_p53_learned_kline_tokenizer.py \
  --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
  --sample-size 300 \
  --min-history-days 720 \
  --start-date 2016-01-01 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --context-length 60 \
  --prediction-length 30 \
  --epochs 5 \
  --batch-size 512 \
  --d-model 96 \
  --s1-vocab-size 64 \
  --s2-vocab-size 128 \
  --balance-weight 0.02 \
  --max-train-samples 80000 \
  --max-val-samples 20000 \
  --max-test-samples 20000 \
  --output-prefix "${PREFIX}" \
  --device cuda \
  --amp \
  >"${LOG_PATH}" 2>&1 &

echo "started P53 learned K-line tokenizer all-A 300 smoke"
echo "pid=$!"
echo "log=${LOG_PATH}"
