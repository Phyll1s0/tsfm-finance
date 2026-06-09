#!/usr/bin/env bash
set -euo pipefail

# SSH/GPU or stronger CPU sweep. Run from the project root after syncing the repo.
SEEDS=(1 7 42 2026 3407)
CONTEXTS=(20 40)

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("${PYTHON_BIN}")
elif command -v conda >/dev/null 2>&1; then
  PYTHON_CMD=(conda run --no-capture-output -n ml-py312 python)
else
  PYTHON_CMD=(python)
fi

for context in "${CONTEXTS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    prefix="finlite_tsmixer_china_ai_extended_stage1_ctx${context}_seed${seed}"
    "${PYTHON_CMD[@]}" scripts/train_finlite_tsmixer.py \
      --features data/processed/yfinance_finlite_china_ai_extended_features.csv \
      --horizon 5 \
      --target-transform cross_sectional_demean \
      --context-length "${context}" \
      --epochs 40 \
      --batch-size 256 \
      --lr 0.0005 \
      --weight-decay 0.0005 \
      --d-model 64 \
      --num-blocks 3 \
      --dropout 0.2 \
      --direction-weight 0 \
      --volatility-weight 0 \
      --rank-weight 0.02 \
      --rank-temperature 1.0 \
      --batch-mode date \
      --date-batch-count 12 \
      --selection-metric val_rank_ic \
      --patience 10 \
      --device auto \
      --seed "${seed}" \
      --model-name "${prefix}" \
      --output-prefix "${prefix}_h5"

    "${PYTHON_CMD[@]}" scripts/summarize_rank_ic.py \
      --directions "results/metrics/${prefix}_h5_directions.csv" \
      --group-by origin_date \
      --min-assets 8 \
      --long-short-fraction 0.2 \
      --output "results/metrics/${prefix}_h5_rankic.csv" \
      --summary-output "results/metrics/${prefix}_h5_rankic_summary.csv"

    "${PYTHON_CMD[@]}" scripts/summarize_signal_thresholds.py \
      --directions "results/metrics/${prefix}_h5_directions.csv" \
      --thresholds 0 0.0025 0.005 0.01 0.02 0.04
  done
done
