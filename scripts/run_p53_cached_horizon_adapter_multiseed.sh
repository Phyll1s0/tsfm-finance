#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

CACHE_PREFIX="${CACHE_PREFIX:-p53_all_a_300_horizon_aware_token_cache}"
PREFIX_STEM="${PREFIX_STEM:-p53_all_a_300_cached_horizon_adapter_cuda_multiseed}"
SEEDS="${SEEDS:-7 42 2026}"

mkdir -p results/metrics results/models results/logs

if [[ ! -f "data/processed/p53_token_cache/${CACHE_PREFIX}_train.npz" ]]; then
  echo "missing cache files for prefix: ${CACHE_PREFIX}" >&2
  exit 1
fi

for SEED in ${SEEDS}; do
  PREFIX="${PREFIX_STEM}_seed${SEED}"
  if [[ -f "results/metrics/${PREFIX}_summary.csv" ]]; then
    echo "skip existing ${PREFIX}"
    continue
  fi
  echo "--- running ${PREFIX}"
  .venv-p30/bin/python scripts/train_p53_cached_horizon_adapter.py \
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
    --amp
done

.venv-p30/bin/python scripts/build_p53_cached_horizon_adapter_multiseed_report.py \
  --prefix-stem "${PREFIX_STEM}" \
  --output-prefix "${PREFIX_STEM}" \
  --seeds ${SEEDS}
