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
INDUSTRY_LABELS="${INDUSTRY_LABELS:-configs/p84_condition_labels.csv}"
SCALES="${SCALES:-1000 3000}"
SEEDS="${SEEDS:-7 42 2026}"
BASELINES="${BASELINES:-p83 p84 p60}"
EPOCHS="${EPOCHS:-3}"
DEVICE="${DEVICE:-auto}"
LOG="results/logs/p86_same_scale_baseline_backfill.log"
PID_FILE="results/logs/p86_same_scale_baseline_backfill.pid"

mkdir -p results/logs results/metrics results/models

if [[ ! -x "${PYTHON}" ]]; then
  uv venv "${VENV_DIR}"
fi
"${PYTHON}" -c "import pandas, numpy, torch" >/dev/null 2>&1 || \
  uv pip install --python "${PYTHON}" pandas numpy torch

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p86-baseline-backfill] already running pid=${PID}"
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

common_args() {
  local features="$1"
  local prefix="$2"
  local seed="$3"
  local model_family="$4"
  local model_name="$5"
  local init_checkpoint="$6"
  shift 6
  "${PYTHON}" scripts/train_p51_financial_patch_transformer.py \
    --features "${features}" \
    --horizons 5 20 30 \
    --model-family "${model_family}" \
    --model-name "${model_name}" \
    --output-prefix "${prefix}" \
    --init-checkpoint "${init_checkpoint}" \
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
    --patience "${PATIENCE:-1}" \
    --seed "${seed}" \
    --device "${DEVICE}" \
    --amp \
    "$@"
}

echo "[p86-baseline-backfill] log=${LOG} baselines=${BASELINES} scales=${SCALES} seeds=${SEEDS}"
(
  export PYTHONUNBUFFERED=1
  echo "[p86-baseline-backfill] started $(date -Is)"
  for SCALE in ${SCALES}; do
    FEATURES="${FEATURE_DIR}/p51_all_a_${SCALE}_features_h5_h20_h30.csv"
    if [[ ! -f "${FEATURES}" ]]; then
      echo "[p86-baseline-backfill] missing features=${FEATURES}, skipped scale=${SCALE}"
      continue
    fi
    for CURRENT_SEED in ${SEEDS}; do
      INIT_CHECKPOINT="$(find_p60_checkpoint "${CURRENT_SEED}" || true)"
      if [[ -z "${INIT_CHECKPOINT}" ]]; then
        echo "[p86-baseline-backfill] missing P60 checkpoint for seed=${CURRENT_SEED}, skipped"
        continue
      fi
      for BASELINE in ${BASELINES}; do
        case "${BASELINE}" in
          p83)
            PREFIX="p83_patchtst_moe_from_p60_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_e${MOE_EXPERTS:-6}_seed${CURRENT_SEED}"
            if [[ -f "results/metrics/${PREFIX}_rankic_summary.csv" && -f "results/models/${PREFIX}.pt" && "${FORCE:-0}" != "1" ]]; then
              echo "[p86-baseline-backfill] skip p83 completed prefix=${PREFIX}"
              continue
            fi
            echo "[p86-baseline-backfill] train p83 scale=${SCALE} seed=${CURRENT_SEED} $(date -Is)"
            common_args "${FEATURES}" "${PREFIX}" "${CURRENT_SEED}" "patchtst_moe" "p83_patchtst_moe_from_p60_all_a_${SCALE}" "${INIT_CHECKPOINT}" \
              --moe-experts "${MOE_EXPERTS:-6}" \
              --moe-gate-temperature "${P83_MOE_GATE_TEMPERATURE:-1.0}" \
              --moe-balance-weight "${MOE_BALANCE_WEIGHT:-0.02}"
            ;;
          p84)
            CONDITIONS="${P84_CONDITION_COLUMNS:-industry_l1 industry_l2 board_group volatility_regime liquidity_regime}"
            CONDITIONS_TAG="$(echo "${CONDITIONS}" | tr ' ' '-')"
            PREFIX="p84_industry_patchtst_moe_from_p60_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_e${MOE_EXPERTS:-6}_${CONDITIONS_TAG}_seed${CURRENT_SEED}"
            if [[ -f "results/metrics/${PREFIX}_rankic_summary.csv" && -f "results/models/${PREFIX}.pt" && "${FORCE:-0}" != "1" ]]; then
              echo "[p86-baseline-backfill] skip p84 completed prefix=${PREFIX}"
              continue
            fi
            echo "[p86-baseline-backfill] train p84 scale=${SCALE} seed=${CURRENT_SEED} $(date -Is)"
            common_args "${FEATURES}" "${PREFIX}" "${CURRENT_SEED}" "patchtst_moe" "p84_industry_patchtst_moe_from_p60_all_a_${SCALE}" "${INIT_CHECKPOINT}" \
              --industry-labels "${INDUSTRY_LABELS}" \
              --moe-experts "${MOE_EXPERTS:-6}" \
              --moe-gate-temperature "${P84_MOE_GATE_TEMPERATURE:-1.0}" \
              --moe-balance-weight "${MOE_BALANCE_WEIGHT:-0.02}" \
              --moe-condition-columns ${CONDITIONS} \
              --moe-condition-embedding-dim "${MOE_CONDITION_EMBEDDING_DIM:-8}"
            ;;
          p60)
            PREFIX="p86_baseline_p60_patchtst_all_a_${SCALE}_h5_h20_h30_ctx${CONTEXT_LENGTH:-60}_p${PATCH_LENGTH:-15}s${PATCH_STRIDE:-15}_dm${D_MODEL:-16}_l${NUM_LAYERS:-1}_seed${CURRENT_SEED}"
            if [[ -f "results/metrics/${PREFIX}_rankic_summary.csv" && -f "results/models/${PREFIX}.pt" && "${FORCE:-0}" != "1" ]]; then
              echo "[p86-baseline-backfill] skip p60 completed prefix=${PREFIX}"
              continue
            fi
            echo "[p86-baseline-backfill] train p60 scale=${SCALE} seed=${CURRENT_SEED} $(date -Is)"
            common_args "${FEATURES}" "${PREFIX}" "${CURRENT_SEED}" "patchtst" "p86_baseline_p60_patchtst_all_a_${SCALE}" "${INIT_CHECKPOINT}"
            ;;
          *)
            echo "[p86-baseline-backfill] unknown baseline=${BASELINE}, skipped"
            ;;
        esac
      done
    done
  done
  "${PYTHON}" scripts/build_p86_transformer_moe_comparison_report.py || true
  echo "[p86-baseline-backfill] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p86-baseline-backfill] pid=${PID}"
