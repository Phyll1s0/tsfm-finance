#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("${PYTHON_BIN}")
elif command -v conda >/dev/null 2>&1; then
  PYTHON_CMD=(conda run --no-capture-output -n ml-py312 python)
else
  PYTHON_CMD=(python)
fi

"${PYTHON_CMD[@]}" scripts/train_finlite_tsmixer.py \
  --features data/processed/yfinance_finlite_china_ai_extended_features.csv \
  --horizon 5 \
  --target-transform cross_sectional_demean \
  --context-length 20 \
  --epochs 25 \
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
  --patience 8 \
  --device auto \
  --seed 2026 \
  --model-name finlite_tsmixer_china_ai_extended_stage1_medium_seed2026 \
  --output-prefix finlite_tsmixer_china_ai_extended_stage1_medium_h5_seed2026

"${PYTHON_CMD[@]}" scripts/summarize_rank_ic.py \
  --directions results/metrics/finlite_tsmixer_china_ai_extended_stage1_medium_h5_seed2026_directions.csv \
  --group-by origin_date \
  --min-assets 8 \
  --long-short-fraction 0.2 \
  --output results/metrics/finlite_tsmixer_china_ai_extended_stage1_medium_h5_seed2026_rankic.csv \
  --summary-output results/metrics/finlite_tsmixer_china_ai_extended_stage1_medium_h5_seed2026_rankic_summary.csv

"${PYTHON_CMD[@]}" scripts/summarize_signal_thresholds.py \
  --directions results/metrics/finlite_tsmixer_china_ai_extended_stage1_medium_h5_seed2026_directions.csv \
  --thresholds 0 0.0025 0.005 0.01 0.02 0.04
