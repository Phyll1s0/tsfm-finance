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
SEEDS="${SEEDS:-7 42 2026}"
PREFIX_STEM="${PREFIX_STEM:-p60_patchtst_tiny_robust_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1}"
AUDIT_PREFIX="${AUDIT_PREFIX:-p60_patchtst_tiny_robustness_audit}"
LOG="results/logs/${AUDIT_PREFIX}.log"
PID_FILE="results/logs/${AUDIT_PREFIX}.pid"

mkdir -p results/logs results/metrics results/models

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p60-patchtst-audit-launch] already running pid=${PID} audit_prefix=${AUDIT_PREFIX}"
    exit 0
  fi
fi

echo "[p60-patchtst-audit-launch] audit_prefix=${AUDIT_PREFIX} log=${LOG}"
(
  export PYTHONUNBUFFERED=1
  echo "[p60-patchtst-audit] started $(date -Is)"
  echo "[p60-patchtst-audit] seeds=${SEEDS}"
  for CURRENT_SEED in ${SEEDS}; do
    PREFIX="${PREFIX_STEM}_seed${CURRENT_SEED}"
    SUMMARY="results/metrics/${PREFIX}_rankic_summary.csv"
    MODEL="results/models/${PREFIX}.pt"
    if [[ -f "${SUMMARY}" && -f "${MODEL}" && "${FORCE:-0}" != "1" ]]; then
      echo "[p60-patchtst-audit] skip completed seed=${CURRENT_SEED} prefix=${PREFIX}"
      continue
    fi
    echo "[p60-patchtst-audit] train seed=${CURRENT_SEED} prefix=${PREFIX} $(date -Is)"
    "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
      --features "${FEATURES}" \
      --horizons 5 20 30 \
      --model-family patchtst \
      --model-name p60_patchtst_all_a_300 \
      --output-prefix "${PREFIX}" \
      --context-length "${CONTEXT_LENGTH:-60}" \
      --patch-length "${PATCH_LENGTH:-15}" \
      --patch-stride "${PATCH_STRIDE:-15}" \
      --d-model "${D_MODEL:-16}" \
      --num-layers "${NUM_LAYERS:-1}" \
      --num-heads "${NUM_HEADS:-4}" \
      --epochs "${EPOCHS:-1}" \
      --batch-size "${BATCH_SIZE:-64}" \
      --batch-mode "${BATCH_MODE:-random}" \
      --date-batch-count "${DATE_BATCH_COUNT:-1}" \
      --lr "${LR:-8e-4}" \
      --weight-decay "${WEIGHT_DECAY:-1e-4}" \
      --dropout "${DROPOUT:-0.1}" \
      --head-hidden "${HEAD_HIDDEN:-64}" \
      --direction-weight "${DIRECTION_WEIGHT:-0.03}" \
      --volatility-weight "${VOLATILITY_WEIGHT:-0.01}" \
      --rank-weight "${RANK_WEIGHT:-0}" \
      --return-bins 0 \
      --ce-weight 0 \
      --patience "${PATIENCE:-1}" \
      --seed "${CURRENT_SEED}" \
      --device "${DEVICE:-cuda}" \
      --amp
  done

  echo "[p60-patchtst-audit] build robustness report $(date -Is)"
  "${PYTHON}" scripts/audit_p60_patchtst_robustness.py \
    --prefix-stem "${PREFIX_STEM}" \
    --output-prefix "${AUDIT_PREFIX}" \
    --seeds ${SEEDS} \
    --frozen-tail-dates "${FROZEN_TAIL_DATES:-120}"
  echo "[p60-patchtst-audit] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p60-patchtst-audit-launch] pid=${PID}"
