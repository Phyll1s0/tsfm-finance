#!/usr/bin/env bash
set -euo pipefail

# Personal watchlist sweep with Kronos-lite K-line features.
# This is the neural follow-up to the Ridge ablation:
# h=5/10/30/90 all improved after adding K-line regime features, so we train
# the TSMixer rank model on the same feature set.
#
# Run from the project root on the SSH machine after syncing the repo and data.

FEATURES="data/processed/yfinance_finlite_personal_watchlist_features_kline_v2_multi_horizon.csv"
MODEL_PREFIX="finlite_tsmixer_personal_watchlist_kline_v2_sweep"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("${PYTHON_BIN}")
elif command -v conda >/dev/null 2>&1; then
  PYTHON_CMD=(conda run --no-capture-output -n ml-py312 python)
else
  PYTHON_CMD=(python)
fi

run_one() {
  local horizon="$1"
  local context="$2"
  local seed="$3"
  local epochs="$4"
  local patience="$5"
  local rank_weight="$6"
  local prefix="${MODEL_PREFIX}_h${horizon}_ctx${context}_seed${seed}"

  echo "--- train ${prefix} $(date)"
  "${PYTHON_CMD[@]}" scripts/train_finlite_tsmixer.py \
    --features "${FEATURES}" \
    --horizon "${horizon}" \
    --target-transform cross_sectional_demean \
    --context-length "${context}" \
    --epochs "${epochs}" \
    --batch-size 256 \
    --lr 0.0005 \
    --weight-decay 0.0005 \
    --d-model 64 \
    --num-blocks 3 \
    --dropout 0.2 \
    --direction-weight 0 \
    --volatility-weight 0 \
    --rank-weight "${rank_weight}" \
    --rank-temperature 1.0 \
    --batch-mode date \
    --date-batch-count 8 \
    --selection-metric val_rank_ic \
    --patience "${patience}" \
    --device auto \
    --seed "${seed}" \
    --model-name "${prefix}" \
    --output-prefix "${prefix}"

  "${PYTHON_CMD[@]}" scripts/summarize_rank_ic.py \
    --directions "results/metrics/${prefix}_directions.csv" \
    --group-by origin_date \
    --min-assets 20 \
    --long-short-fraction 0.2 \
    --output "results/metrics/${prefix}_rankic.csv" \
    --summary-output "results/metrics/${prefix}_rankic_summary.csv"
}

SEEDS=(1 7 42)

for seed in "${SEEDS[@]}"; do
  run_one 5 20 "${seed}" 40 8 0.03
  run_one 10 30 "${seed}" 40 8 0.03
  run_one 30 40 "${seed}" 40 8 0.03
  run_one 90 60 "${seed}" 40 8 0.03
done

"${PYTHON_CMD[@]}" scripts/aggregate_rankic_summaries.py \
  --pattern "results/metrics/${MODEL_PREFIX}_h*_ctx*_seed*_rankic_summary.csv" \
  --model-prefix "${MODEL_PREFIX}" \
  --output "results/metrics/${MODEL_PREFIX}_rankic_comparison.csv"

echo "--- personal watchlist K-line v2 sweep finished $(date)"
