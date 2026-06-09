#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p53_all_a_300_horizon_aware_token_lm_cuda}"
TOKENIZER_PREFIX="${TOKENIZER_PREFIX:-p53_all_a_300_horizon_aware_return_tokenizer_smoke_cuda}"
TOKENIZER_CKPT="results/models/${TOKENIZER_PREFIX}.pt"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models

if [[ ! -f "${TOKENIZER_CKPT}" ]]; then
  echo "missing tokenizer checkpoint: ${TOKENIZER_CKPT}" >&2
  exit 1
fi

if pgrep -af "train_p53_learned_token_lm.py.*${PREFIX}" >/dev/null; then
  echo "P53.10 horizon-aware-token LM all-A 300 already running:"
  pgrep -af "train_p53_learned_token_lm.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/train_p53_learned_token_lm.py \
  --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
  --tokenizer-checkpoint "${TOKENIZER_CKPT}" \
  --sample-size 300 \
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
  --max-train-samples 120000 \
  --max-val-samples 30000 \
  --max-test-samples 30000 \
  --output-prefix "${PREFIX}" \
  --device cuda \
  --amp \
  >"${LOG_PATH}" 2>&1 &

echo "started P53.10 horizon-aware-token Kronos-style LM all-A 300"
echo "pid=$!"
echo "log=${LOG_PATH}"
