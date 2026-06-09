#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p30/bin/python}"
FEATURES="${FEATURES:-data/processed/p63_all_a_300_features_h12.csv}"
SEEDS_STR="${SEEDS:-7}"
PATCH_PREFIX_BASE="${PATCH_PREFIX_BASE:-p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1}"
DLINEAR_PREFIX="${DLINEAR_PREFIX:-p63_dlinear_all_a_300_h12_ctx40_seed7}"
LOG_PREFIX="${LOG_PREFIX:-p63_all_a_300_h12_tsfm_baselines}"
LOG="results/logs/${LOG_PREFIX}.log"
PID_FILE="results/logs/${LOG_PREFIX}.pid"

mkdir -p results/logs

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p63-tsfm-launch] already running pid=${PID} prefix=${LOG_PREFIX}"
    exit 0
  fi
fi

echo "[p63-tsfm-launch] log=${LOG}"
(
  export PYTHONUNBUFFERED=1
  if [[ ! -s "${FEATURES}" ]]; then
    echo "[p63-tsfm] missing features=${FEATURES}; run scripts/launch_p63_h12_ridge_detached.sh first" >&2
    exit 1
  fi

  if [[ "${RUN_DLINEAR:-1}" == "1" ]]; then
    "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
      --features "${FEATURES}" \
      --horizons 12 \
      --model-family dlinear \
      --model-name p63_dlinear_h12 \
      --output-prefix "${DLINEAR_PREFIX}" \
      --context-length 40 \
      --decomposition-kernel 25 \
      --epochs "${DLINEAR_EPOCHS:-12}" \
      --batch-size "${DLINEAR_BATCH_SIZE:-1024}" \
      --batch-mode random \
      --lr "${DLINEAR_LR:-8e-4}" \
      --weight-decay "${WEIGHT_DECAY:-1e-4}" \
      --dropout "${DROPOUT:-0.1}" \
      --head-hidden "${HEAD_HIDDEN:-128}" \
      --direction-weight "${DIRECTION_WEIGHT:-0.03}" \
      --volatility-weight "${VOLATILITY_WEIGHT:-0.01}" \
      --rank-weight "${RANK_WEIGHT:-0.0}" \
      --return-bins 0 \
      --ce-weight 0 \
      --patience "${DLINEAR_PATIENCE:-4}" \
      --seed 7 \
      --device "${DEVICE:-cuda}" \
      --amp
  fi

  if [[ "${RUN_PATCHTST:-1}" == "1" ]]; then
    for SEED in ${SEEDS_STR}; do
      PREFIX="${PATCH_PREFIX_BASE}_seed${SEED}"
      "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
        --features "${FEATURES}" \
        --horizons 12 \
        --model-family patchtst \
        --model-name p63_patchtst_tiny_h12 \
        --output-prefix "${PREFIX}" \
        --context-length 40 \
        --patch-length "${PATCH_LENGTH:-10}" \
        --patch-stride "${PATCH_STRIDE:-5}" \
        --d-model "${D_MODEL:-16}" \
        --num-layers "${NUM_LAYERS:-1}" \
        --num-heads "${NUM_HEADS:-4}" \
        --epochs "${PATCH_EPOCHS:-8}" \
        --batch-size "${PATCH_BATCH_SIZE:-384}" \
        --batch-mode random \
        --lr "${PATCH_LR:-8e-4}" \
        --weight-decay "${WEIGHT_DECAY:-1e-4}" \
        --dropout "${DROPOUT:-0.1}" \
        --head-hidden "${HEAD_HIDDEN:-128}" \
        --direction-weight "${DIRECTION_WEIGHT:-0.03}" \
        --volatility-weight "${VOLATILITY_WEIGHT:-0.01}" \
        --rank-weight "${RANK_WEIGHT:-0.0}" \
        --return-bins 0 \
        --ce-weight 0 \
        --patience "${PATCH_PATIENCE:-3}" \
        --seed "${SEED}" \
        --device "${DEVICE:-cuda}" \
        --amp
    done
  fi
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p63-tsfm-launch] pid=${PID}"
