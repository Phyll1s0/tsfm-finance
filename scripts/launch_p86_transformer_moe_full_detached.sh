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
FEATURE_DIR="${FEATURE_DIR:-data/processed}"
INDUSTRY_LABELS="${INDUSTRY_LABELS:-configs/p84_condition_labels.csv}"
SCALES="${SCALES:-1000 3000}"
SEEDS="${SEEDS:-7 42 2026}"
CONDITION_COLUMNS="${CONDITION_COLUMNS:-industry_l1}"
VARIANT_TAG="${VARIANT_TAG:-l1}"
TEMPERATURE="${TEMPERATURE:-0.7}"
BALANCE_WEIGHT="${BALANCE_WEIGHT:-0.02}"
CONDITION_DROPOUT="${CONDITION_DROPOUT:-0}"
HORIZON_SPECIFIC_GATE="${HORIZON_SPECIFIC_GATE:-0}"
EPOCHS="${EPOCHS:-3}"
DEVICE="${DEVICE:-auto}"
LOG="results/logs/p86_transformer_moe_full.log"
PID_FILE="results/logs/p86_transformer_moe_full.pid"

mkdir -p results/logs results/metrics results/models

if [[ ! -x "${PYTHON}" ]]; then
  uv venv "${VENV_DIR}"
fi
"${PYTHON}" -c "import pandas, numpy, torch" >/dev/null 2>&1 || \
  uv pip install --python "${PYTHON}" pandas numpy torch

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p86-moe-full] already running pid=${PID}"
    exit 0
  fi
fi

find_p60_checkpoint() {
  local seed="$1"
  local candidates=(
    "results/models/p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4_seed${seed}.pt"
    "results/models/p60_patchtst_asym_short_finetune_from_daterank_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_tail2_q20_lr1e4_seed${seed}.pt"
    "results/models/p60_patchtst_tiny_smoke_all_a_300_epoch1.pt"
  )
  for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

safe_tag() {
  echo "$1" | sed 's/\./p/g; s/[[:space:]]/_/g; s/[^[:alnum:]_-]/_/g'
}

TEMP_TAG="$(safe_tag "${TEMPERATURE}")"
BALANCE_TAG="$(safe_tag "${BALANCE_WEIGHT}")"
CDROP_TAG="$(safe_tag "${CONDITION_DROPOUT}")"
CDROP_SUFFIX=""
if [[ "${CONDITION_DROPOUT}" != "0" && "${CONDITION_DROPOUT}" != "0.0" && "${CONDITION_DROPOUT}" != "0.00" ]]; then
  CDROP_SUFFIX="_cdrop${CDROP_TAG}"
fi
HGATE_SUFFIX=""
HGATE_ARG=""
if [[ "${HORIZON_SPECIFIC_GATE}" == "1" || "${HORIZON_SPECIFIC_GATE}" == "true" || "${HORIZON_SPECIFIC_GATE}" == "TRUE" ]]; then
  HGATE_SUFFIX="_hgate1"
  HGATE_ARG="--moe-horizon-specific-gate"
fi

echo "[p86-moe-full] log=${LOG} scales=${SCALES} seeds=${SEEDS} variant=${VARIANT_TAG} temp=${TEMPERATURE} balance=${BALANCE_WEIGHT} cdrop=${CONDITION_DROPOUT} hgate=${HORIZON_SPECIFIC_GATE}"
(
  export PYTHONUNBUFFERED=1
  echo "[p86-moe-full] started $(date -Is)"
  for SCALE in ${SCALES}; do
    FEATURES="${FEATURE_DIR}/p51_all_a_${SCALE}_features_h5_h20_h30.csv"
    if [[ ! -f "${FEATURES}" ]]; then
      echo "[p86-moe-full] missing features=${FEATURES}, skipped"
      continue
    fi
    for CURRENT_SEED in ${SEEDS}; do
      INIT_CHECKPOINT="$(find_p60_checkpoint "${CURRENT_SEED}" || true)"
      if [[ -z "${INIT_CHECKPOINT}" ]]; then
        echo "[p86-moe-full] missing P60 checkpoint for seed=${CURRENT_SEED}, skipped"
        continue
      fi
      PREFIX="p86_transformer_moe_full_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_e${MOE_EXPERTS:-6}_${VARIANT_TAG}_temp${TEMP_TAG}_bal${BALANCE_TAG}${CDROP_SUFFIX}${HGATE_SUFFIX}_seed${CURRENT_SEED}"
      SUMMARY="results/metrics/${PREFIX}_rankic_summary.csv"
      MODEL="results/models/${PREFIX}.pt"
      if [[ -f "${SUMMARY}" && -f "${MODEL}" && "${FORCE:-0}" != "1" ]]; then
        echo "[p86-moe-full] skip completed prefix=${PREFIX}"
        continue
      fi
      echo "[p86-moe-full] train scale=${SCALE} seed=${CURRENT_SEED} prefix=${PREFIX} $(date -Is)"
      "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
        --features "${FEATURES}" \
        --industry-labels "${INDUSTRY_LABELS}" \
        --horizons 5 20 30 \
        --model-family patchtst_moe \
        --model-name p86_transformer_moe_full_all_a_${SCALE} \
        --output-prefix "${PREFIX}" \
        --init-checkpoint "${INIT_CHECKPOINT}" \
        --init-non-strict \
        --context-length "${CONTEXT_LENGTH:-60}" \
        --patch-length "${PATCH_LENGTH:-15}" \
        --patch-stride "${PATCH_STRIDE:-15}" \
        --patch-pooling "${PATCH_POOLING:-mean}" \
        --d-model "${D_MODEL:-16}" \
        --num-layers "${NUM_LAYERS:-1}" \
        --num-heads "${NUM_HEADS:-4}" \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE:-96}" \
        --batch-mode "${BATCH_MODE:-random}" \
        --date-batch-count "${DATE_BATCH_COUNT:-1}" \
        --lr "${LR:-2e-4}" \
        --weight-decay "${WEIGHT_DECAY:-1e-4}" \
        --dropout "${DROPOUT:-0.1}" \
        --head-hidden "${HEAD_HIDDEN:-64}" \
        --direction-weight "${DIRECTION_WEIGHT:-0.03}" \
        --volatility-weight "${VOLATILITY_WEIGHT:-0.01}" \
        --rank-weight "${RANK_WEIGHT:-0.03}" \
        --return-bins 0 \
        --ce-weight 0 \
        --moe-experts "${MOE_EXPERTS:-6}" \
        --moe-gate-temperature "${TEMPERATURE}" \
        --moe-balance-weight "${BALANCE_WEIGHT}" \
        --moe-condition-dropout "${CONDITION_DROPOUT}" \
        ${HGATE_ARG} \
        --moe-condition-columns ${CONDITION_COLUMNS} \
        --moe-condition-embedding-dim "${MOE_CONDITION_EMBEDDING_DIM:-8}" \
        --patience "${PATIENCE:-1}" \
        --seed "${CURRENT_SEED}" \
        --device "${DEVICE}" \
        --amp
    done
  done
  echo "[p86-moe-full] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p86-moe-full] pid=${PID}"
