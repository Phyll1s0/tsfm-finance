#!/usr/bin/env bash
set -euo pipefail

# Local P83/P84 condition ablation on the personal-watchlist K-line feature
# matrix. This is a smoke/debug run, not an official all-A benchmark.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_CMD=("${PYTHON}")
else
  PYTHON_CMD=(uv run --with pandas --with numpy --with torch python)
fi

FEATURES="${FEATURES:-data/processed/yfinance_finlite_personal_watchlist_features_kline_v2_multi_horizon.csv}"
INDUSTRY_LABELS="${INDUSTRY_LABELS:-configs/p84_condition_labels.csv}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-results/models/p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4_seed7.pt}"
P83_PREFIX="${P83_PREFIX:-p83_patchtst_moe_from_p60_local_realdata_p60init_nocond_smoke}"
P84_PREFIX="${P84_PREFIX:-p84_local_realdata_personal_watchlist_p60init_theme_smoke}"
MOE_CONDITION_COLUMNS_TEXT="${MOE_CONDITION_COLUMNS:-industry_l1 industry_l2 board_group volatility_regime liquidity_regime}"

if [[ ! -f "${FEATURES}" ]]; then
  echo "missing FEATURES=${FEATURES}" >&2
  exit 2
fi
if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "missing INIT_CHECKPOINT=${INIT_CHECKPOINT}" >&2
  exit 2
fi
if [[ ! -f "${INDUSTRY_LABELS}" ]]; then
  "${PYTHON_CMD[@]}" scripts/build_p84_condition_labels.py \
    --base-industry-labels configs/a_share_industry_labels.csv \
    --stock-universes configs/stock_universes.csv \
    --output "${INDUSTRY_LABELS}"
fi

common_args=(
  --features "${FEATURES}"
  --horizons 5 20 30
  --target-transform cross_sectional_zscore
  --context-length "${CONTEXT_LENGTH:-60}"
  --patch-length "${PATCH_LENGTH:-15}"
  --patch-stride "${PATCH_STRIDE:-15}"
  --epochs "${EPOCHS:-1}"
  --batch-size "${BATCH_SIZE:-128}"
  --batch-mode "${BATCH_MODE:-random}"
  --lr "${LR:-2e-4}"
  --weight-decay "${WEIGHT_DECAY:-1e-4}"
  --d-model "${D_MODEL:-16}"
  --num-layers "${NUM_LAYERS:-1}"
  --num-heads "${NUM_HEADS:-4}"
  --dropout "${DROPOUT:-0.1}"
  --head-hidden "${HEAD_HIDDEN:-64}"
  --model-family patchtst_moe
  --moe-experts "${MOE_EXPERTS:-6}"
  --moe-gate-temperature "${MOE_GATE_TEMPERATURE:-1.0}"
  --moe-condition-embedding-dim "${MOE_CONDITION_EMBEDDING_DIM:-8}"
  --moe-balance-weight "${MOE_BALANCE_WEIGHT:-0.02}"
  --direction-weight "${DIRECTION_WEIGHT:-0.03}"
  --volatility-weight "${VOLATILITY_WEIGHT:-0.01}"
  --rank-weight "${RANK_WEIGHT:-0.03}"
  --max-rank-assets-per-group "${MAX_RANK_ASSETS_PER_GROUP:-64}"
  --return-bins 0
  --ce-weight 0
  --patience "${PATIENCE:-1}"
  --clip-features "${CLIP_FEATURES:-8.0}"
  --device "${DEVICE:-cpu}"
  --seed "${SEED:-84}"
  --init-checkpoint "${INIT_CHECKPOINT}"
  --init-non-strict
)

run_p83_nocond() {
  local summary="results/metrics/${P83_PREFIX}_rankic_summary.csv"
  local model="results/models/${P83_PREFIX}.pt"
  if [[ -f "${summary}" && -f "${model}" && "${FORCE:-0}" != "1" ]]; then
    echo "[local-ablation] skip P83 no-condition, existing ${summary}"
    return 0
  fi
  echo "[local-ablation] train P83 no-condition prefix=${P83_PREFIX}"
  "${PYTHON_CMD[@]}" scripts/train_p51_financial_patch_transformer.py \
    "${common_args[@]}" \
    --model-name p83_patchtst_moe_from_p60_local_realdata_nocond_smoke \
    --output-prefix "${P83_PREFIX}"
}

run_p84_conditioned() {
  local summary="results/metrics/${P84_PREFIX}_rankic_summary.csv"
  local model="results/models/${P84_PREFIX}.pt"
  if [[ -f "${summary}" && -f "${model}" && "${FORCE:-0}" != "1" ]]; then
    echo "[local-ablation] skip P84 conditioned, existing ${summary}"
    return 0
  fi
  read -r -a condition_columns <<< "${MOE_CONDITION_COLUMNS_TEXT}"
  echo "[local-ablation] train P84 conditioned prefix=${P84_PREFIX} columns=${MOE_CONDITION_COLUMNS_TEXT}"
  "${PYTHON_CMD[@]}" scripts/train_p51_financial_patch_transformer.py \
    "${common_args[@]}" \
    --industry-labels "${INDUSTRY_LABELS}" \
    --moe-condition-columns "${condition_columns[@]}" \
    --model-name p84_local_realdata_personal_watchlist_p60init_theme_smoke \
    --output-prefix "${P84_PREFIX}"
}

run_p83_nocond
run_p84_conditioned

"${PYTHON_CMD[@]}" scripts/build_p82_gate_condition_audit_report.py
"${PYTHON_CMD[@]}" scripts/build_p84_local_condition_ablation_report.py
"${PYTHON_CMD[@]}" scripts/build_p84_industry_moe_report.py
"${PYTHON_CMD[@]}" scripts/build_p84_goal_completion_audit.py

echo "--- local condition ablation outputs"
ls -lh \
  "results/metrics/${P83_PREFIX}"* \
  "results/metrics/${P84_PREFIX}"* \
  results/metrics/p84_local_condition_ablation_report.md \
  results/metrics/p84_local_condition_ablation.csv
