#!/usr/bin/env bash
set -euo pipefail

# Stage-2 training plan:
# 1) h=1: learn next-trading-day cross-sectional relative strength.
# 2) h=5: add more seeds around the Stage-1 winning setup to test stability.
#
# Run from the project root, ideally on the SSH machine.

FEATURES="data/processed/yfinance_finlite_china_ai_extended_features.csv"
MODEL_PREFIX="finlite_tsmixer_china_ai_extended_stage2"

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
    --date-batch-count 12 \
    --selection-metric val_rank_ic \
    --patience "${patience}" \
    --device auto \
    --seed "${seed}" \
    --model-name "${prefix}" \
    --output-prefix "${prefix}"

  "${PYTHON_CMD[@]}" scripts/summarize_rank_ic.py \
    --directions "results/metrics/${prefix}_directions.csv" \
    --group-by origin_date \
    --min-assets 8 \
    --long-short-fraction 0.2 \
    --output "results/metrics/${prefix}_rankic.csv" \
    --summary-output "results/metrics/${prefix}_rankic_summary.csv"

  "${PYTHON_CMD[@]}" scripts/summarize_signal_thresholds.py \
    --directions "results/metrics/${prefix}_directions.csv" \
    --thresholds 0 0.001 0.0025 0.005 0.01 0.02 0.04
}

H1_CONTEXTS=(10 20 40)
H1_SEEDS=(1 7 42 2026 3407)
for context in "${H1_CONTEXTS[@]}"; do
  for seed in "${H1_SEEDS[@]}"; do
    run_one 1 "${context}" "${seed}" 45 10 0.02
  done
done

H5_CONTEXTS=(20 40)
H5_EXTRA_SEEDS=(11 13 17 19 23)
for context in "${H5_CONTEXTS[@]}"; do
  for seed in "${H5_EXTRA_SEEDS[@]}"; do
    run_one 5 "${context}" "${seed}" 45 10 0.02
  done
done

"${PYTHON_CMD[@]}" scripts/aggregate_rankic_summaries.py \
  --pattern "results/metrics/${MODEL_PREFIX}_h*_ctx*_seed*_rankic_summary.csv" \
  --model-prefix "${MODEL_PREFIX}" \
  --output "results/metrics/${MODEL_PREFIX}_rankic_comparison.csv"

echo "--- stage2 sweep finished $(date)"
