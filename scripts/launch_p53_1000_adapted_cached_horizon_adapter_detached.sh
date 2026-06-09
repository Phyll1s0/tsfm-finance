#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p53_all_a_1000_adapted_cached_horizon_adapter_cuda}"
CACHE_PREFIX="${CACHE_PREFIX:-p53_all_a_1000_adapted_token_cache}"
SEED="${SEED:-7}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models

if [[ ! -f "data/processed/p53_token_cache/${CACHE_PREFIX}_train.npz" ]]; then
  echo "missing cache files for prefix: ${CACHE_PREFIX}" >&2
  exit 1
fi

if pgrep -af "train_p53_cached_horizon_adapter.py.*${PREFIX}" >/dev/null; then
  echo "P53.13.3 adapted cached horizon adapter already running:"
  pgrep -af "train_p53_cached_horizon_adapter.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/train_p53_cached_horizon_adapter.py \
  --cache-prefix "${CACHE_PREFIX}" \
  --output-prefix "${PREFIX}" \
  --context-length 60 \
  --epochs 8 \
  --batch-size 512 \
  --d-model 96 \
  --num-layers 2 \
  --num-heads 4 \
  --lr 8e-4 \
  --weight-decay 1e-4 \
  --return-scale 100 \
  --direction-weight 0.05 \
  --horizon-loss-weights 0.50 0.75 1.75 2.25 \
  --horizon-score-weights 0.25 0.50 2.00 2.50 \
  --seed "${SEED}" \
  --device cuda \
  --amp \
  >"${LOG_PATH}" 2>&1 &

echo "started P53.13.3 adapted cached horizon adapter"
echo "pid=$!"
echo "log=${LOG_PATH}"
