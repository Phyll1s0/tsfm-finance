#!/usr/bin/env bash
set -euo pipefail

# P15 GPU TSMixer training entrypoint.
# Usage:
#   bash scripts/run_p15_gpu_tsmixer_ssh.sh smoke
#   bash scripts/run_p15_gpu_tsmixer_ssh.sh full

MODE="${1:-smoke}"
if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "MODE must be smoke or full, got: ${MODE}" >&2
  exit 2
fi

DATA="data/processed/yfinance_personal_watchlist_daily_ohlcv_latest.csv"
FEATURES="data/processed/p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv"
FEATURE_SUMMARY="data/processed/p15_finlite_personal_watchlist_etf_features_h5_h20_h30_summary.csv"
MANIFEST="configs/stock_universes.csv"
MODEL_PREFIX="p15_gpu_tsmixer_personal_watchlist_etf"

export PATH="/usr/lib/wsl/lib:${PATH}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-.cache/uv}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
export FORCE="${FORCE:-0}"

mkdir -p results/metrics results/models results/forecasts results/logs results/pids

PYTHON_CMD=(
  uv --no-progress run
  --extra-index-url https://download.pytorch.org/whl/cu126
  --with numpy
  --with pandas
  --with scikit-learn
  --with "torch==2.7.1+cu126"
  python
)

if [[ "${MODE}" == "smoke" ]]; then
  HORIZONS=(5)
  CONTEXTS=(20)
  SEEDS=(7)
  EPOCHS=3
  PATIENCE=3
  D_MODEL=64
  NUM_BLOCKS=3
  BATCH_SIZE=256
  DATE_BATCH_COUNT=8
else
  HORIZONS=(5 20 30)
  CONTEXTS=(20 60)
  SEEDS=(7 42 2026)
  EPOCHS=160
  PATIENCE=20
  D_MODEL=128
  NUM_BLOCKS=4
  BATCH_SIZE=512
  DATE_BATCH_COUNT=16
fi

echo "--- P15 ${MODE}: build features $(date)"
"${PYTHON_CMD[@]}" scripts/build_yfinance_features.py \
  --data "${DATA}" \
  --symbols-file "${MANIFEST}" \
  --universe personal_watchlist_etf \
  --horizons 5 20 30 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --output "${FEATURES}" \
  --summary-output "${FEATURE_SUMMARY}" \
  --drop-na

echo "--- P15 ${MODE}: readiness check $(date)"
"${PYTHON_CMD[@]}" scripts/check_p15_gpu_training_ready.py \
  --raw-data "${DATA}" \
  --features "${FEATURES}" \
  --horizons 5 20 30 \
  --context-lengths 20 60 \
  --d-model "${D_MODEL}" \
  --num-blocks "${NUM_BLOCKS}" \
  --output "results/metrics/p15_gpu_training_readiness_${MODE}.md"

run_one() {
  local horizon="$1"
  local context="$2"
  local seed="$3"
  local prefix="${MODEL_PREFIX}_${MODE}_h${horizon}_ctx${context}_dm${D_MODEL}_b${NUM_BLOCKS}_seed${seed}"
  local summary_path="results/metrics/${prefix}_summary.csv"
  local directions_path="results/metrics/${prefix}_directions.csv"
  local rankic_summary_path="results/metrics/${prefix}_rankic_summary.csv"
  local model_path="results/models/${prefix}.pt"

  if [[ "${SKIP_COMPLETED}" == "1" && "${FORCE}" != "1" && -s "${summary_path}" && -s "${directions_path}" && -s "${rankic_summary_path}" && -s "${model_path}" ]]; then
    echo "--- P15 ${MODE}: skip completed ${prefix} $(date)"
    return
  fi

  echo "--- P15 ${MODE}: train ${prefix} $(date)"
  "${PYTHON_CMD[@]}" scripts/train_finlite_tsmixer.py \
    --features "${FEATURES}" \
    --horizon "${horizon}" \
    --target-transform cross_sectional_demean \
    --context-length "${context}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr 0.0004 \
    --weight-decay 0.001 \
    --d-model "${D_MODEL}" \
    --num-blocks "${NUM_BLOCKS}" \
    --dropout 0.25 \
    --direction-weight 0.02 \
    --volatility-weight 0 \
    --rank-weight 0.02 \
    --rank-temperature 1.0 \
    --batch-mode date \
    --date-batch-count "${DATE_BATCH_COUNT}" \
    --selection-metric val_rank_ic \
    --patience "${PATIENCE}" \
    --device auto \
    --amp \
    --num-workers 2 \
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
}

for horizon in "${HORIZONS[@]}"; do
  for context in "${CONTEXTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run_one "${horizon}" "${context}" "${seed}"
    done
  done
done

"${PYTHON_CMD[@]}" scripts/collect_p15_gpu_tsmixer_results.py \
  --pattern "results/metrics/${MODEL_PREFIX}_${MODE}_h*_ctx*_dm*_b*_seed*_summary.csv" \
  --output "results/metrics/${MODEL_PREFIX}_${MODE}_comparison.csv" \
  --report "results/metrics/${MODEL_PREFIX}_${MODE}_report.md"

echo "--- P15 ${MODE}: finished $(date)"
