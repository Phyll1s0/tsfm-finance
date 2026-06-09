#!/usr/bin/env bash
set -euo pipefail

# Focused follow-up after the broad K-line v2 sweep.
# Early results show the strongest lift around h=30, so this sweep spends
# compute on h=30/90 with nearby contexts and rank-loss strengths.

FEATURES="data/processed/yfinance_finlite_personal_watchlist_features_kline_v2_multi_horizon.csv"
MODEL_PREFIX="finlite_tsmixer_personal_watchlist_kline_v2_focus"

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
  local rank_weight="$4"
  local prefix="${MODEL_PREFIX}_h${horizon}_ctx${context}_rw${rank_weight}_seed${seed}"

  echo "--- train ${prefix} $(date)"
  "${PYTHON_CMD[@]}" scripts/train_finlite_tsmixer.py \
    --features "${FEATURES}" \
    --horizon "${horizon}" \
    --target-transform cross_sectional_demean \
    --context-length "${context}" \
    --epochs 50 \
    --batch-size 256 \
    --lr 0.0004 \
    --weight-decay 0.0007 \
    --d-model 96 \
    --num-blocks 4 \
    --dropout 0.25 \
    --direction-weight 0 \
    --volatility-weight 0 \
    --rank-weight "${rank_weight}" \
    --rank-temperature 0.8 \
    --batch-mode date \
    --date-batch-count 6 \
    --selection-metric val_rank_ic \
    --patience 10 \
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

for seed in 7 42 2026; do
  run_one 30 40 "${seed}" 0.03
  run_one 30 60 "${seed}" 0.03
  run_one 30 40 "${seed}" 0.05
  run_one 90 60 "${seed}" 0.03
done

"${PYTHON_CMD[@]}" scripts/aggregate_rankic_summaries.py \
  --pattern "results/metrics/${MODEL_PREFIX}_h*_ctx*_rw*_seed*_rankic_summary.csv" \
  --model-prefix "${MODEL_PREFIX}" \
  --output "results/metrics/${MODEL_PREFIX}_rankic_comparison.csv"

echo "--- personal watchlist K-line v2 focused sweep finished $(date)"
