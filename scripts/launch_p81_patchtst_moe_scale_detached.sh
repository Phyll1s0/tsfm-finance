#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p84/bin/python}"
VENV_DIR="$(dirname "$(dirname "${PYTHON}")")"
SCALES="${SCALES:-300 1000}"
SEEDS="${SEEDS:-7}"
FEATURE_DIR="${FEATURE_DIR:-data/processed}"
LOG="results/logs/p81_patchtst_moe_scale.log"
PID_FILE="results/logs/p81_patchtst_moe_scale.pid"

mkdir -p results/logs results/metrics results/models

if [[ ! -x "${PYTHON}" ]]; then
  uv venv "${VENV_DIR}"
fi
"${PYTHON}" -c "import pandas, numpy, torch" >/dev/null 2>&1 || \
  uv pip install --python "${PYTHON}" pandas numpy torch

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p81-moe-scale] already running pid=${PID}"
    exit 0
  fi
fi

echo "[p81-moe-scale] log=${LOG} scales=${SCALES} seeds=${SEEDS}"
(
  export PYTHONUNBUFFERED=1
  echo "[p81-moe-scale] started $(date -Is)"
  for SCALE in ${SCALES}; do
    FEATURES="${FEATURE_DIR}/p51_all_a_${SCALE}_features_h5_h20_h30.csv"
    if [[ ! -f "${FEATURES}" ]]; then
      echo "[p81-moe-scale] missing features=${FEATURES}, skipped"
      continue
    fi
    for CURRENT_SEED in ${SEEDS}; do
      PREFIX="p81_patchtst_moe_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_e${MOE_EXPERTS:-4}_seed${CURRENT_SEED}"
      SUMMARY="results/metrics/${PREFIX}_rankic_summary.csv"
      MODEL="results/models/${PREFIX}.pt"
      if [[ -f "${SUMMARY}" && -f "${MODEL}" && "${FORCE:-0}" != "1" ]]; then
        echo "[p81-moe-scale] skip completed scale=${SCALE} seed=${CURRENT_SEED} prefix=${PREFIX}"
        continue
      fi
      echo "[p81-moe-scale] train scale=${SCALE} seed=${CURRENT_SEED} prefix=${PREFIX} $(date -Is)"
      "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
        --features "${FEATURES}" \
        --horizons 5 20 30 \
        --model-family patchtst_moe \
        --model-name p81_patchtst_moe_all_a_${SCALE} \
        --output-prefix "${PREFIX}" \
        --context-length "${CONTEXT_LENGTH:-60}" \
        --patch-length "${PATCH_LENGTH:-15}" \
        --patch-stride "${PATCH_STRIDE:-15}" \
        --d-model "${D_MODEL:-16}" \
        --num-layers "${NUM_LAYERS:-1}" \
        --num-heads "${NUM_HEADS:-4}" \
        --epochs "${EPOCHS:-2}" \
        --batch-size "${BATCH_SIZE:-96}" \
        --batch-mode "${BATCH_MODE:-random}" \
        --date-batch-count "${DATE_BATCH_COUNT:-1}" \
        --lr "${LR:-8e-4}" \
        --weight-decay "${WEIGHT_DECAY:-1e-4}" \
        --dropout "${DROPOUT:-0.1}" \
        --head-hidden "${HEAD_HIDDEN:-64}" \
        --direction-weight "${DIRECTION_WEIGHT:-0.03}" \
        --volatility-weight "${VOLATILITY_WEIGHT:-0.01}" \
        --rank-weight "${RANK_WEIGHT:-0.03}" \
        --return-bins 0 \
        --ce-weight 0 \
        --moe-experts "${MOE_EXPERTS:-4}" \
        --moe-gate-temperature "${MOE_GATE_TEMPERATURE:-1.0}" \
        --moe-balance-weight "${MOE_BALANCE_WEIGHT:-0.01}" \
        --patience "${PATIENCE:-1}" \
        --seed "${CURRENT_SEED}" \
        --device "${DEVICE:-auto}" \
        --amp
    done
  done
  echo "[p81-moe-scale] rebuild reports $(date -Is)"
  "${PYTHON}" scripts/build_p81_transformer_moe_comparison_report.py || true
  "${PYTHON}" scripts/build_p82_gate_condition_audit_report.py || true
  "${PYTHON}" scripts/build_p84_industry_moe_report.py || true
  "${PYTHON}" scripts/build_p84_main_selling_point_decision.py || true
  echo "[p81-moe-scale] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p81-moe-scale] pid=${PID}"
