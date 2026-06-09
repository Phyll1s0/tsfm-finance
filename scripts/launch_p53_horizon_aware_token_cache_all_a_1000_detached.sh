#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p53_all_a_1000_horizon_aware_token_cache}"
TOKENIZER_PREFIX="${TOKENIZER_PREFIX:-p53_all_a_300_horizon_aware_return_tokenizer_smoke_cuda}"
TOKENIZER_CKPT="results/models/${TOKENIZER_PREFIX}.pt"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics data/processed/p53_token_cache

if [[ ! -f "${TOKENIZER_CKPT}" ]]; then
  echo "missing tokenizer checkpoint: ${TOKENIZER_CKPT}" >&2
  exit 1
fi

if pgrep -af "build_p53_learned_token_cache.py.*${PREFIX}" >/dev/null; then
  echo "P53.13 1000 token cache already running:"
  pgrep -af "build_p53_learned_token_cache.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/build_p53_learned_token_cache.py \
  --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
  --tokenizer-checkpoint "${TOKENIZER_CKPT}" \
  --sample-size 1000 \
  --min-history-days 720 \
  --start-date 2016-01-01 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --context-length 60 \
  --prediction-length 30 \
  --horizons 1 5 20 30 \
  --max-train-samples 240000 \
  --max-val-samples 60000 \
  --max-test-samples 60000 \
  --batch-size 1024 \
  --output-prefix "${PREFIX}" \
  --device cuda \
  >"${LOG_PATH}" 2>&1 &

echo "started P53.13 1000 horizon-aware token cache"
echo "pid=$!"
echo "log=${LOG_PATH}"
