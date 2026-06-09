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
SCALES="${SCALES:-300}"
SEEDS="${SEEDS:-7}"
TEMPERATURES="${TEMPERATURES:-1.0 0.7}"
BALANCE_WEIGHTS="${BALANCE_WEIGHTS:-0.02}"
CONDITION_DROPOUTS="${CONDITION_DROPOUTS:-0}"
HORIZON_SPECIFIC_GATES="${HORIZON_SPECIFIC_GATES:-0}"
EPOCHS="${EPOCHS:-2}"
DEVICE="${DEVICE:-auto}"
VARIANT_FILTER="${VARIANT_FILTER:-}"
LOG="results/logs/p85_transformer_moe_gate_tuning.log"
PID_FILE="results/logs/p85_transformer_moe_gate_tuning.pid"

mkdir -p results/logs results/metrics results/models

if [[ ! -x "${PYTHON}" ]]; then
  uv venv "${VENV_DIR}"
fi
"${PYTHON}" -c "import pandas, numpy, torch" >/dev/null 2>&1 || \
  uv pip install --python "${PYTHON}" pandas numpy torch

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p85-moe-tune] already running pid=${PID}"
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

VARIANT_SPECS=(
  "l1::industry_l1"
  "l1_l2::industry_l1 industry_l2"
  "l1_l2_board::industry_l1 industry_l2 board_group"
  "full::industry_l1 industry_l2 board_group volatility_regime liquidity_regime"
)

echo "[p85-moe-tune] log=${LOG} scales=${SCALES} seeds=${SEEDS} temps=${TEMPERATURES} balances=${BALANCE_WEIGHTS} condition_dropouts=${CONDITION_DROPOUTS} horizon_specific_gates=${HORIZON_SPECIFIC_GATES}"
(
  export PYTHONUNBUFFERED=1
  echo "[p85-moe-tune] started $(date -Is)"
  for SCALE in ${SCALES}; do
    FEATURES="${FEATURE_DIR}/p51_all_a_${SCALE}_features_h5_h20_h30.csv"
    if [[ ! -f "${FEATURES}" ]]; then
      echo "[p85-moe-tune] missing features=${FEATURES}, skipped"
      continue
    fi
    for CURRENT_SEED in ${SEEDS}; do
      INIT_CHECKPOINT="$(find_p60_checkpoint "${CURRENT_SEED}" || true)"
      if [[ -z "${INIT_CHECKPOINT}" ]]; then
        echo "[p85-moe-tune] missing P60 checkpoint for seed=${CURRENT_SEED}, skipped"
        continue
      fi
      for VARIANT_SPEC in "${VARIANT_SPECS[@]}"; do
        VARIANT_TAG="${VARIANT_SPEC%%::*}"
        CONDITION_COLUMNS="${VARIANT_SPEC#*::}"
        if [[ -n "${VARIANT_FILTER}" ]]; then
          ALLOWED_VARIANT=0
          for FILTER_ITEM in ${VARIANT_FILTER//,/ }; do
            if [[ "${VARIANT_TAG}" == "${FILTER_ITEM}" ]]; then
              ALLOWED_VARIANT=1
              break
            fi
          done
          if [[ "${ALLOWED_VARIANT}" != "1" ]]; then
            continue
          fi
        fi
        for TEMP in ${TEMPERATURES}; do
          for BALANCE in ${BALANCE_WEIGHTS}; do
            for CONDITION_DROPOUT in ${CONDITION_DROPOUTS}; do
              for HORIZON_SPECIFIC_GATE in ${HORIZON_SPECIFIC_GATES}; do
                TEMP_TAG="$(safe_tag "${TEMP}")"
                BALANCE_TAG="$(safe_tag "${BALANCE}")"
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
                PREFIX="p85_patchtst_moe_gate_tune_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_e${MOE_EXPERTS:-6}_${VARIANT_TAG}_temp${TEMP_TAG}_bal${BALANCE_TAG}${CDROP_SUFFIX}${HGATE_SUFFIX}_seed${CURRENT_SEED}"
                SUMMARY="results/metrics/${PREFIX}_rankic_summary.csv"
                MODEL="results/models/${PREFIX}.pt"
                if [[ -f "${SUMMARY}" && -f "${MODEL}" && "${FORCE:-0}" != "1" ]]; then
                  echo "[p85-moe-tune] skip completed prefix=${PREFIX}"
                  continue
                fi
                echo "[p85-moe-tune] train scale=${SCALE} seed=${CURRENT_SEED} variant=${VARIANT_TAG} temp=${TEMP} balance=${BALANCE} cdrop=${CONDITION_DROPOUT} hgate=${HORIZON_SPECIFIC_GATE} $(date -Is)"
                "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
                  --features "${FEATURES}" \
                  --industry-labels "${INDUSTRY_LABELS}" \
                  --horizons 5 20 30 \
                  --model-family patchtst_moe \
                  --model-name p85_patchtst_moe_gate_tune_all_a_${SCALE} \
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
                  --moe-gate-temperature "${TEMP}" \
                  --moe-balance-weight "${BALANCE}" \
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
          done
        done
      done
    done
  done
  echo "[p85-moe-tune] rebuild reports $(date -Is)"
  "${PYTHON}" scripts/build_p82_gate_condition_audit_report.py || true
  "${PYTHON}" scripts/build_p85_transformer_moe_tuning_report.py || true
  echo "[p85-moe-tune] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p85-moe-tune] pid=${PID}"
