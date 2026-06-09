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
SEED="${SEED:-7}"
RANK_WEIGHT="${RANK_WEIGHT:-0.003}"
TAIL_WEIGHT="${TAIL_WEIGHT:-2.0}"
TAIL_QUANTILE="${TAIL_QUANTILE:-0.2}"
LR="${LR:-1e-4}"
EPOCHS="${EPOCHS:-1}"
INIT_PREFIX="${INIT_PREFIX:-p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-results/models/${INIT_PREFIX}_seed${SEED}.pt}"
PREFIX="${PREFIX:-p60_patchtst_asym_short_finetune_from_daterank_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_tail2_q20_lr1e4_seed${SEED}}"
LOG="results/logs/${PREFIX}.log"
PID_FILE="results/logs/${PREFIX}.pid"

mkdir -p results/logs results/metrics results/models

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p60-asym-short-launch] already running pid=${PID} prefix=${PREFIX}"
    exit 0
  fi
fi

if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "[p60-asym-short-launch] missing init checkpoint: ${INIT_CHECKPOINT}" >&2
  exit 1
fi

echo "[p60-asym-short-launch] prefix=${PREFIX}"
echo "[p60-asym-short-launch] init=${INIT_CHECKPOINT} rank_weight=${RANK_WEIGHT} tail_weight=${TAIL_WEIGHT} tail_quantile=${TAIL_QUANTILE} lr=${LR}"
(
  export PYTHONUNBUFFERED=1
  "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
    --features "${FEATURES}" \
    --horizons 5 20 30 \
    --model-family patchtst \
    --model-name p60_patchtst_asym_short_finetune_all_a_300 \
    --output-prefix "${PREFIX}" \
    --context-length "${CONTEXT_LENGTH:-60}" \
    --patch-length "${PATCH_LENGTH:-15}" \
    --patch-stride "${PATCH_STRIDE:-15}" \
    --d-model "${D_MODEL:-16}" \
    --num-layers "${NUM_LAYERS:-1}" \
    --num-heads "${NUM_HEADS:-4}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE:-64}" \
    --batch-mode date \
    --date-batch-count "${DATE_BATCH_COUNT:-1}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY:-1e-4}" \
    --dropout "${DROPOUT:-0.1}" \
    --head-hidden "${HEAD_HIDDEN:-64}" \
    --direction-weight "${DIRECTION_WEIGHT:-0.03}" \
    --volatility-weight "${VOLATILITY_WEIGHT:-0.01}" \
    --rank-weight "${RANK_WEIGHT}" \
    --rank-temperature "${RANK_TEMPERATURE:-1.0}" \
    --rank-tail-weight "${TAIL_WEIGHT}" \
    --rank-tail-quantile "${TAIL_QUANTILE}" \
    --max-rank-assets-per-group "${MAX_RANK_ASSETS_PER_GROUP:-96}" \
    --return-bins 0 \
    --ce-weight 0 \
    --patience "${PATIENCE:-1}" \
    --init-checkpoint "${INIT_CHECKPOINT}" \
    --seed "${SEED}" \
    --device "${DEVICE:-cuda}" \
    --amp
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p60-asym-short-launch] pid=${PID}"
