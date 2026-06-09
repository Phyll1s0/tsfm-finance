#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

UV="${UV:-uv}"
PYTHON="${PYTHON:-.venv-p84-cu126/bin/python}"
FEATURES="${FEATURES:-data/processed/p63_all_a_300_features_h12.csv}"
FEATURE_SUMMARY="${FEATURE_SUMMARY:-data/processed/p63_all_a_300_features_h12_summary.csv}"
INDUSTRY_LABELS="${INDUSTRY_LABELS:-configs/p87_industry_expert_labels.csv}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-p103_ic_moe_patchtst_all_a_300_h12_ctx60_p15s15_dm16_l1_e6_supergroup_adapter_s0p10_prior0p002_seed7}"
LOG="${LOG:-results/logs/p103_ic_moe_patchtst_h12.log}"
PID_FILE="${PID_FILE:-results/logs/p103_ic_moe_patchtst_h12.pid}"

mkdir -p results/logs results/metrics results/models configs data/processed

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p103-h12] already running pid=${PID}"
    exit 0
  fi
fi

echo "[p103-h12] log=${LOG} output_prefix=${OUTPUT_PREFIX}"
(
  export PYTHONUNBUFFERED=1
  echo "[p103-h12] started $(date -Is)"
  echo "[p103-h12] python=${PYTHON}"

  "${UV}" run --python "${PYTHON}" python scripts/build_p87_industry_expert_labels.py \
    --input configs/p84_condition_labels.csv \
    --output "${INDUSTRY_LABELS}"

  if [[ ! -f "${FEATURES}" ]]; then
    echo "[p103-h12] building h12 features"
    "${UV}" run --python "${PYTHON}" python scripts/build_p63_h12_features.py \
      --output "${FEATURES}" \
      --summary-output "${FEATURE_SUMMARY}"
  else
    echo "[p103-h12] reuse features=${FEATURES}"
  fi

  if [[ -f "${FEATURE_SUMMARY}" ]]; then
    echo "[p103-h12] feature summary"
    cat "${FEATURE_SUMMARY}"
  fi

  echo "[p103-h12] training same-task h12 IC-MoE PatchTST $(date -Is)"
  "${UV}" run --python "${PYTHON}" python scripts/train_p51_financial_patch_transformer.py \
    --features "${FEATURES}" \
    --industry-labels "${INDUSTRY_LABELS}" \
    --horizons 12 \
    --model-family patchtst_moe \
    --model-name p103_ic_moe_patchtst_h12 \
    --output-prefix "${OUTPUT_PREFIX}" \
    --context-length "${CONTEXT_LENGTH:-60}" \
    --patch-length "${PATCH_LENGTH:-15}" \
    --patch-stride "${PATCH_STRIDE:-15}" \
    --patch-pooling "${PATCH_POOLING:-mean}" \
    --d-model "${D_MODEL:-16}" \
    --num-layers "${NUM_LAYERS:-1}" \
    --num-heads "${NUM_HEADS:-4}" \
    --epochs "${EPOCHS:-6}" \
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
    --moe-gate-temperature "${TEMPERATURE:-0.7}" \
    --moe-balance-weight "${BALANCE_WEIGHT:-0.02}" \
    --moe-condition-columns industry_supergroup \
    --moe-condition-embedding-dim "${MOE_CONDITION_EMBEDDING_DIM:-8}" \
    --moe-condition-adapter-hidden "${ADAPTER_HIDDEN:-32}" \
    --moe-condition-adapter-scale "${ADAPTER_SCALE:-0.10}" \
    --moe-route-prior-column industry_expert_id \
    --moe-route-prior-weight "${ROUTE_PRIOR_WEIGHT:-0.002}" \
    --moe-route-prior-balance "${ROUTE_PRIOR_BALANCE:-inverse_sqrt}" \
    --moe-route-prior-effective-beta "${ROUTE_PRIOR_EFFECTIVE_BETA:-0.999}" \
    --patience "${PATIENCE:-2}" \
    --seed "${SEED:-7}" \
    --device "${DEVICE:-auto}" \
    --amp

  SUMMARY="results/metrics/${OUTPUT_PREFIX}_rankic_summary.csv"
  echo "[p103-h12] finished $(date -Is)"
  if [[ -f "${SUMMARY}" ]]; then
    echo "[p103-h12] summary=${SUMMARY}"
    cat "${SUMMARY}"
  else
    echo "[p103-h12] missing summary=${SUMMARY}"
  fi
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p103-h12] pid=${PID}"
