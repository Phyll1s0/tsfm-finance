#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

CACHE_PREFIX="${CACHE_PREFIX:-p57_p53_all_a_300_longtoken_ctx120_token_cache_pilot}"
ADAPTER_PREFIX="${ADAPTER_PREFIX:-p57_p53_all_a_300_longtoken_ctx120_cached_adapter_pilot}"
TOKENIZER_PREFIX="${TOKENIZER_PREFIX:-p53_all_a_300_horizon_aware_return_tokenizer_smoke_cuda}"
TOKENIZER_CKPT="results/models/${TOKENIZER_PREFIX}.pt"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models data/processed/p53_token_cache

if [[ ! -f "${TOKENIZER_CKPT}" ]]; then
  echo "missing tokenizer checkpoint: ${TOKENIZER_CKPT}" >&2
  exit 1
fi

if pgrep -af "p57_p53_longtoken_ctx120.*${ADAPTER_PREFIX}" >/dev/null; then
  echo "P57.5 P53 long-token context120 pilot already running:"
  pgrep -af "p57_p53_longtoken_ctx120.*${ADAPTER_PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${ADAPTER_PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 bash -lc "
  set -euo pipefail
  cd '${ROOT}'
  source scripts/env_wsl_cuda.sh
  echo '[P57.5] start context120 token cache + cached adapter'
  echo '[P57.5] cache_prefix=${CACHE_PREFIX}'
  echo '[P57.5] adapter_prefix=${ADAPTER_PREFIX}'
  if [[ ! -f 'data/processed/p53_token_cache/${CACHE_PREFIX}_train.npz' || ! -f 'data/processed/p53_token_cache/${CACHE_PREFIX}_val.npz' || ! -f 'data/processed/p53_token_cache/${CACHE_PREFIX}_test.npz' ]]; then
    .venv-p30/bin/python scripts/build_p53_learned_token_cache.py \
      --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
      --tokenizer-checkpoint '${TOKENIZER_CKPT}' \
      --sample-size 300 \
      --min-history-days 720 \
      --start-date 2016-01-01 \
      --train-end 2021-12-31 \
      --val-end 2023-12-31 \
      --context-length 120 \
      --prediction-length 30 \
      --horizons 1 5 20 30 \
      --max-train-samples 120000 \
      --max-val-samples 30000 \
      --max-test-samples 30000 \
      --batch-size 768 \
      --output-prefix '${CACHE_PREFIX}' \
      --device cuda
  else
    echo '[P57.5] existing cache found, skip cache build'
  fi
  .venv-p30/bin/python scripts/train_p53_cached_horizon_adapter.py \
    --cache-prefix '${CACHE_PREFIX}' \
    --output-prefix '${ADAPTER_PREFIX}' \
    --context-length 120 \
    --epochs 6 \
    --batch-size 384 \
    --d-model 96 \
    --num-layers 2 \
    --num-heads 4 \
    --lr 8e-4 \
    --weight-decay 1e-4 \
    --return-scale 100 \
    --direction-weight 0.05 \
    --horizon-loss-weights 0.50 0.75 1.75 2.25 \
    --horizon-score-weights 0.25 0.50 2.00 2.50 \
    --device cuda \
    --amp
  echo '[P57.5] done'
" >"${LOG_PATH}" 2>&1 &

echo "started P57.5 P53 long-token context120 pilot"
echo "pid=$!"
echo "log=${LOG_PATH}"
