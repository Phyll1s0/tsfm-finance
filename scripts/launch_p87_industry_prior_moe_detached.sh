#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p84-cu126/bin/python}"
VENV_DIR="$(dirname "$(dirname "${PYTHON}")")"
FEATURE_DIR="${FEATURE_DIR:-data/processed}"
INDUSTRY_LABELS="${INDUSTRY_LABELS:-configs/p87_industry_expert_labels.csv}"
SCALES="${SCALES:-300}"
SEEDS="${SEEDS:-7 42 2026}"
EPOCHS="${EPOCHS:-3}"
DEVICE="${DEVICE:-auto}"
ROUTE_PRIOR_WEIGHT="${ROUTE_PRIOR_WEIGHT:-0.03}"
ROUTE_PRIOR_BALANCE="${ROUTE_PRIOR_BALANCE:-none}"
ROUTE_PRIOR_EFFECTIVE_BETA="${ROUTE_PRIOR_EFFECTIVE_BETA:-0.999}"
TEMPERATURE="${TEMPERATURE:-0.7}"
BALANCE_WEIGHT="${BALANCE_WEIGHT:-0.02}"
GATE_ENTROPY_FLOOR="${GATE_ENTROPY_FLOOR:-0}"
GATE_ENTROPY_FLOOR_WEIGHT="${GATE_ENTROPY_FLOOR_WEIGHT:-0}"
CONDITION_COLUMNS="${CONDITION_COLUMNS:-industry_supergroup}"
CONDITION_ADAPTER_HIDDEN="${CONDITION_ADAPTER_HIDDEN:-0}"
CONDITION_ADAPTER_SCALE="${CONDITION_ADAPTER_SCALE:-0}"
if [[ "${ROUTE_PRIOR_BALANCE}" == "none" ]]; then
  VARIANT_TAG="${VARIANT_TAG:-supergroup_prior}"
else
  VARIANT_TAG="${VARIANT_TAG:-supergroup_prior_${ROUTE_PRIOR_BALANCE}}"
fi
WAIT_FOR_P86="${WAIT_FOR_P86:-1}"
LOG="${LOG:-results/logs/p87_industry_prior_moe.log}"
PID_FILE="${PID_FILE:-results/logs/p87_industry_prior_moe.pid}"

mkdir -p results/logs results/metrics results/models configs

if [[ ! -x "${PYTHON}" ]]; then
  uv venv "${VENV_DIR}"
fi
"${PYTHON}" -c "import pandas, numpy, torch" >/dev/null 2>&1 || \
  uv pip install --python "${PYTHON}" pandas numpy torch

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p87-industry-prior-moe] already running pid=${PID}"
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

echo "[p87-industry-prior-moe] log=${LOG} scales=${SCALES} seeds=${SEEDS} prior_weight=${ROUTE_PRIOR_WEIGHT} prior_balance=${ROUTE_PRIOR_BALANCE} condition_adapter_hidden=${CONDITION_ADAPTER_HIDDEN} condition_adapter_scale=${CONDITION_ADAPTER_SCALE}"
(
  export PYTHONUNBUFFERED=1
  echo "[p87-industry-prior-moe] started $(date -Is)"
  if [[ "${WAIT_FOR_P86}" == "1" && -f results/logs/p86_transformer_moe_full.pid ]]; then
    P86_PID="$(cat results/logs/p86_transformer_moe_full.pid || true)"
    while [[ -n "${P86_PID}" ]] && ps -p "${P86_PID}" >/dev/null 2>&1; do
      echo "[p87-industry-prior-moe] waiting for P86 pid=${P86_PID} $(date -Is)"
      sleep "${WAIT_SECONDS:-300}"
      P86_PID="$(cat results/logs/p86_transformer_moe_full.pid || true)"
    done
  fi
  for WAIT_PID_FILE in ${WAIT_FOR_EXTRA_PID_FILES:-}; do
    if [[ -f "${WAIT_PID_FILE}" ]]; then
      WAIT_PID="$(cat "${WAIT_PID_FILE}" || true)"
      while [[ -n "${WAIT_PID}" ]] && ps -p "${WAIT_PID}" >/dev/null 2>&1; do
        echo "[p87-industry-prior-moe] waiting for extra pid_file=${WAIT_PID_FILE} pid=${WAIT_PID} $(date -Is)"
        sleep "${WAIT_SECONDS:-300}"
        WAIT_PID="$(cat "${WAIT_PID_FILE}" || true)"
      done
    fi
  done
  "${PYTHON}" scripts/build_p87_industry_expert_labels.py \
    --input configs/p84_condition_labels.csv \
    --output "${INDUSTRY_LABELS}"

  TEMP_TAG="$(safe_tag "${TEMPERATURE}")"
  BALANCE_TAG="$(safe_tag "${BALANCE_WEIGHT}")"
  PRIOR_TAG="$(safe_tag "${ROUTE_PRIOR_WEIGHT}")"
  for SCALE in ${SCALES}; do
    FEATURES="${FEATURE_DIR}/p51_all_a_${SCALE}_features_h5_h20_h30.csv"
    if [[ ! -f "${FEATURES}" ]]; then
      echo "[p87-industry-prior-moe] missing features=${FEATURES}, skipped"
      continue
    fi
    for CURRENT_SEED in ${SEEDS}; do
      INIT_CHECKPOINT="$(find_p60_checkpoint "${CURRENT_SEED}" || true)"
      if [[ -z "${INIT_CHECKPOINT}" ]]; then
        echo "[p87-industry-prior-moe] missing P60 checkpoint for seed=${CURRENT_SEED}, skipped"
        continue
      fi
      PREFIX="p87_industry_prior_moe_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_e${MOE_EXPERTS:-6}_${VARIANT_TAG}_temp${TEMP_TAG}_bal${BALANCE_TAG}_prior${PRIOR_TAG}_seed${CURRENT_SEED}"
      SUMMARY="results/metrics/${PREFIX}_rankic_summary.csv"
      MODEL="results/models/${PREFIX}.pt"
      if [[ -f "${SUMMARY}" && -f "${MODEL}" && "${FORCE:-0}" != "1" ]]; then
        echo "[p87-industry-prior-moe] skip completed prefix=${PREFIX}"
        continue
      fi
      echo "[p87-industry-prior-moe] train scale=${SCALE} seed=${CURRENT_SEED} prefix=${PREFIX} $(date -Is)"
      "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
        --features "${FEATURES}" \
        --industry-labels "${INDUSTRY_LABELS}" \
        --horizons 5 20 30 \
        --model-family patchtst_moe \
        --model-name p87_industry_prior_moe_all_a_${SCALE} \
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
        --moe-gate-entropy-floor "${GATE_ENTROPY_FLOOR}" \
        --moe-gate-entropy-floor-weight "${GATE_ENTROPY_FLOOR_WEIGHT}" \
        --moe-condition-columns ${CONDITION_COLUMNS} \
        --moe-condition-embedding-dim "${MOE_CONDITION_EMBEDDING_DIM:-8}" \
        --moe-condition-adapter-hidden "${CONDITION_ADAPTER_HIDDEN}" \
        --moe-condition-adapter-scale "${CONDITION_ADAPTER_SCALE}" \
        --moe-route-prior-column industry_expert_id \
        --moe-route-prior-weight "${ROUTE_PRIOR_WEIGHT}" \
        --moe-route-prior-balance "${ROUTE_PRIOR_BALANCE}" \
        --moe-route-prior-effective-beta "${ROUTE_PRIOR_EFFECTIVE_BETA}" \
        --patience "${PATIENCE:-1}" \
        --seed "${CURRENT_SEED}" \
        --device "${DEVICE}" \
        --amp
    done
  done
  echo "[p87-industry-prior-moe] rebuild report $(date -Is)"
  "${PYTHON}" scripts/build_p87_industry_prior_moe_report.py || true
  echo "[p87-industry-prior-moe] rebuild unified gate audit $(date -Is)"
  "${PYTHON}" scripts/build_p87_unified_moe_gate_audit.py \
    --patterns \
      p87_industry_prior_moe*_directions.csv \
      p87_smoke_prior_debug_directions.csv \
      p86_transformer_moe_full*_directions.csv \
      p85_patchtst_moe_gate_tune_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_l1_temp0p7_bal0p02_seed*_directions.csv \
    --condition-columns industry_supergroup industry_l1 industry_expert_name \
    --output-prefix results/metrics/p87_unified_moe_gate_audit_official || true
  echo "[p87-industry-prior-moe] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p87-industry-prior-moe] pid=${PID}"
