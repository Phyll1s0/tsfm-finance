#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p84-cu126/bin/python}"
FEATURE_DIR="${FEATURE_DIR:-data/processed}"
INDUSTRY_LABELS="${INDUSTRY_LABELS:-configs/p87_industry_expert_labels.csv}"
SCALE="${SCALE:-300}"
SEEDS="${SEEDS:-7}"
ADAPTER_SCALES="${ADAPTER_SCALES:-0.05 0.20}"
ADAPTER_HIDDEN="${ADAPTER_HIDDEN:-32}"
LOG="${LOG:-results/logs/p101_adapter_scale_sweep.log}"
PID_FILE="${PID_FILE:-results/logs/p101_adapter_scale_sweep.pid}"

mkdir -p results/logs results/metrics results/models configs

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p101-adapter-scale] already running pid=${PID}"
    exit 0
  fi
fi

safe_tag() {
  echo "$1" | sed 's/\./p/g; s/[[:space:]]/_/g; s/[^[:alnum:]_-]/_/g'
}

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

echo "[p101-adapter-scale] log=${LOG} scale=${SCALE} seeds=${SEEDS} adapter_scales=${ADAPTER_SCALES}"
(
  export PYTHONUNBUFFERED=1
  echo "[p101-adapter-scale] started $(date -Is)"
  "${PYTHON}" scripts/build_p87_industry_expert_labels.py \
    --input configs/p84_condition_labels.csv \
    --output "${INDUSTRY_LABELS}"

  FEATURES="${FEATURE_DIR}/p51_all_a_${SCALE}_features_h5_h20_h30.csv"
  if [[ ! -f "${FEATURES}" ]]; then
    echo "[p101-adapter-scale] missing features=${FEATURES}"
    exit 1
  fi

  for ADAPTER_SCALE in ${ADAPTER_SCALES}; do
    SCALE_TAG="$(safe_tag "${ADAPTER_SCALE}")"
    for CURRENT_SEED in ${SEEDS}; do
      INIT_CHECKPOINT="$(find_p60_checkpoint "${CURRENT_SEED}" || true)"
      if [[ -z "${INIT_CHECKPOINT}" ]]; then
        echo "[p101-adapter-scale] missing P60 checkpoint for seed=${CURRENT_SEED}, skipped"
        continue
      fi
      PREFIX="p87_industry_prior_moe_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_e${MOE_EXPERTS:-6}_p101_condition_adapter_scale_s${SCALE_TAG}_h${ADAPTER_HIDDEN}_no_prior_temp0p7_bal0p02_prior0_seed${CURRENT_SEED}"
      SUMMARY="results/metrics/${PREFIX}_rankic_summary.csv"
      MODEL="results/models/${PREFIX}.pt"
      if [[ -f "${SUMMARY}" && -f "${MODEL}" && "${FORCE:-0}" != "1" ]]; then
        echo "[p101-adapter-scale] skip completed prefix=${PREFIX}"
        continue
      fi
      echo "[p101-adapter-scale] train adapter_scale=${ADAPTER_SCALE} seed=${CURRENT_SEED} prefix=${PREFIX} $(date -Is)"
      "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
        --features "${FEATURES}" \
        --industry-labels "${INDUSTRY_LABELS}" \
        --horizons 5 20 30 \
        --model-family patchtst_moe \
        --model-name "p87_industry_prior_moe_all_a_${SCALE}" \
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
        --epochs "${EPOCHS:-3}" \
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
        --moe-gate-entropy-floor 0 \
        --moe-gate-entropy-floor-weight 0 \
        --moe-condition-columns industry_supergroup \
        --moe-condition-embedding-dim "${MOE_CONDITION_EMBEDDING_DIM:-8}" \
        --moe-condition-adapter-hidden "${ADAPTER_HIDDEN}" \
        --moe-condition-adapter-scale "${ADAPTER_SCALE}" \
        --moe-route-prior-column industry_expert_id \
        --moe-route-prior-weight 0 \
        --moe-route-prior-balance none \
        --moe-route-prior-effective-beta 0.999 \
        --patience "${PATIENCE:-1}" \
        --seed "${CURRENT_SEED}" \
        --device "${DEVICE:-auto}" \
        --amp
    done
  done

  echo "[p101-adapter-scale] rebuild report $(date -Is)"
  "${PYTHON}" scripts/build_p87_industry_prior_moe_report.py || true
  echo "[p101-adapter-scale] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p101-adapter-scale] pid=${PID}"
