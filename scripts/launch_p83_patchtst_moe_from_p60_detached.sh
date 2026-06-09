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
LOG="results/logs/p83_patchtst_moe_from_p60.log"
PID_FILE="results/logs/p83_patchtst_moe_from_p60.pid"

mkdir -p results/logs results/metrics results/models

if [[ ! -x "${PYTHON}" ]]; then
  uv venv "${VENV_DIR}"
fi
"${PYTHON}" -c "import pandas, numpy, torch" >/dev/null 2>&1 || \
  uv pip install --python "${PYTHON}" pandas numpy torch

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p83-moe-from-p60] already running pid=${PID}"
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

echo "[p83-moe-from-p60] log=${LOG} scales=${SCALES} seeds=${SEEDS}"
(
  export PYTHONUNBUFFERED=1
  echo "[p83-moe-from-p60] started $(date -Is)"
  for SCALE in ${SCALES}; do
    FEATURES="${FEATURE_DIR}/p51_all_a_${SCALE}_features_h5_h20_h30.csv"
    if [[ ! -f "${FEATURES}" ]]; then
      echo "[p83-moe-from-p60] missing features=${FEATURES}, skipped"
      continue
    fi
    for CURRENT_SEED in ${SEEDS}; do
      CURRENT_INIT_CHECKPOINT="${INIT_CHECKPOINT:-}"
      if [[ -z "${CURRENT_INIT_CHECKPOINT}" ]]; then
        if ! CURRENT_INIT_CHECKPOINT="$(find_p60_checkpoint "${CURRENT_SEED}")"; then
          echo "[p83-moe-from-p60] missing P60 checkpoint for seed=${CURRENT_SEED}, skipped"
          continue
        fi
      fi
      PREFIX="p83_patchtst_moe_from_p60_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_e${MOE_EXPERTS:-6}_seed${CURRENT_SEED}"
      SUMMARY="results/metrics/${PREFIX}_rankic_summary.csv"
      MODEL="results/models/${PREFIX}.pt"
      if [[ -f "${SUMMARY}" && -f "${MODEL}" && "${FORCE:-0}" != "1" ]]; then
        echo "[p83-moe-from-p60] skip completed scale=${SCALE} seed=${CURRENT_SEED} prefix=${PREFIX}"
        continue
      fi
      echo "[p83-moe-from-p60] train scale=${SCALE} seed=${CURRENT_SEED} init=${CURRENT_INIT_CHECKPOINT} prefix=${PREFIX} $(date -Is)"
      "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
        --features "${FEATURES}" \
        --horizons 5 20 30 \
        --model-family patchtst_moe \
        --model-name p83_patchtst_moe_from_p60_all_a_${SCALE} \
        --output-prefix "${PREFIX}" \
        --init-checkpoint "${CURRENT_INIT_CHECKPOINT}" \
        --init-non-strict \
        --context-length "${CONTEXT_LENGTH:-60}" \
        --patch-length "${PATCH_LENGTH:-15}" \
        --patch-stride "${PATCH_STRIDE:-15}" \
        --patch-pooling "${PATCH_POOLING:-mean}" \
        --d-model "${D_MODEL:-16}" \
        --num-layers "${NUM_LAYERS:-1}" \
        --num-heads "${NUM_HEADS:-4}" \
        --epochs "${EPOCHS:-2}" \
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
        --moe-gate-temperature "${MOE_GATE_TEMPERATURE:-1.0}" \
        --moe-balance-weight "${MOE_BALANCE_WEIGHT:-0.02}" \
        --patience "${PATIENCE:-1}" \
        --seed "${CURRENT_SEED}" \
        --device "${DEVICE:-auto}" \
        --amp
    done
  done
  echo "[p83-moe-from-p60] rebuild reports $(date -Is)"
  "${PYTHON}" scripts/build_p81_transformer_moe_comparison_report.py || true
  "${PYTHON}" scripts/build_p82_gate_condition_audit_report.py || true
  "${PYTHON}" scripts/build_p84_industry_moe_report.py || true
  "${PYTHON}" scripts/build_p84_main_selling_point_decision.py || true
  echo "[p83-moe-from-p60] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p83-moe-from-p60] pid=${PID}"
