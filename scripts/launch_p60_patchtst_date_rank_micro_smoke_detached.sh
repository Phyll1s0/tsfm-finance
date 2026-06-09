#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p30/bin/python}"
FEATURES="${FEATURES:-data/processed/p51_all_a_300_features_h5_h20_h30.csv}"
RANK_WEIGHT="${RANK_WEIGHT:-0.01}"
RANK_TAG="${RANK_TAG:-rw001}"
SEED="${SEED:-7}"
PREFIX="${PREFIX:-p60_patchtst_date_rank_micro_smoke_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_${RANK_TAG}_seed${SEED}}"
LOG="results/logs/${PREFIX}.log"
PID_FILE="results/logs/${PREFIX}.pid"

mkdir -p results/logs results/metrics results/models

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p60-date-rank-launch] already running pid=${PID} prefix=${PREFIX}"
    exit 0
  fi
fi

echo "[p60-date-rank-launch] prefix=${PREFIX} rank_weight=${RANK_WEIGHT} log=${LOG}"
(
  export PYTHONUNBUFFERED=1
  "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
    --features "${FEATURES}" \
    --horizons 5 20 30 \
    --model-family patchtst \
    --model-name p60_patchtst_date_rank_micro_smoke_all_a_300 \
    --output-prefix "${PREFIX}" \
    --context-length "${CONTEXT_LENGTH:-60}" \
    --patch-length "${PATCH_LENGTH:-15}" \
    --patch-stride "${PATCH_STRIDE:-15}" \
    --d-model "${D_MODEL:-16}" \
    --num-layers "${NUM_LAYERS:-1}" \
    --num-heads "${NUM_HEADS:-4}" \
    --epochs "${EPOCHS:-1}" \
    --batch-size "${BATCH_SIZE:-64}" \
    --batch-mode date \
    --date-batch-count "${DATE_BATCH_COUNT:-1}" \
    --lr "${LR:-8e-4}" \
    --weight-decay "${WEIGHT_DECAY:-1e-4}" \
    --dropout "${DROPOUT:-0.1}" \
    --head-hidden "${HEAD_HIDDEN:-64}" \
    --direction-weight "${DIRECTION_WEIGHT:-0.03}" \
    --volatility-weight "${VOLATILITY_WEIGHT:-0.01}" \
    --rank-weight "${RANK_WEIGHT}" \
    --rank-temperature "${RANK_TEMPERATURE:-1.0}" \
    --max-rank-assets-per-group "${MAX_RANK_ASSETS_PER_GROUP:-96}" \
    --return-bins 0 \
    --ce-weight 0 \
    --patience "${PATIENCE:-1}" \
    --seed "${SEED}" \
    --device "${DEVICE:-cuda}" \
    --amp
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p60-date-rank-launch] pid=${PID}"
