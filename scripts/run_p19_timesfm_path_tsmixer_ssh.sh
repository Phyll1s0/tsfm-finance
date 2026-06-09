#!/usr/bin/env bash
set -euo pipefail

# P19 TimesFM-style multi-horizon return-path TSMixer.
# Usage:
#   bash scripts/run_p19_timesfm_path_tsmixer_ssh.sh smoke
#   bash scripts/run_p19_timesfm_path_tsmixer_ssh.sh pilot
#   bash scripts/run_p19_timesfm_path_tsmixer_ssh.sh full

MODE="${1:-smoke}"
if [[ "${MODE}" != "smoke" && "${MODE}" != "pilot" && "${MODE}" != "full" ]]; then
  echo "MODE must be smoke, pilot, or full, got: ${MODE}" >&2
  exit 2
fi

DATA="data/processed/yfinance_personal_watchlist_daily_ohlcv_latest.csv"
FEATURES="data/processed/p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv"
FEATURE_SUMMARY="data/processed/p15_finlite_personal_watchlist_etf_features_h5_h20_h30_summary.csv"
MANIFEST="configs/stock_universes.csv"
MODEL_PREFIX="p19_timesfm_path_tsmixer_personal_watchlist_etf"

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
  SEEDS=(7)
  EPOCHS=3
  PATIENCE=3
  D_MODEL=64
  NUM_BLOCKS=3
  HEAD_HIDDEN=64
  BATCH_SIZE=384
  DATE_BATCH_COUNT=6
  SELECTION_METRICS=(val_macro_rank_ic)
  SMOOTHNESS_WEIGHTS=(0.005)
  MAX_TRAIN_DATE_GROUPS=48
  MAX_VAL_DATE_GROUPS=24
  MAX_TEST_DATE_GROUPS=24
elif [[ "${MODE}" == "pilot" ]]; then
  SEEDS=(7)
  EPOCHS=50
  PATIENCE=12
  D_MODEL=128
  NUM_BLOCKS=4
  HEAD_HIDDEN=96
  BATCH_SIZE=512
  DATE_BATCH_COUNT=12
  SELECTION_METRICS=(val_macro_rank_ic val_h30_rank_ic)
  SMOOTHNESS_WEIGHTS=(0.0 0.005)
  MAX_TRAIN_DATE_GROUPS=0
  MAX_VAL_DATE_GROUPS=0
  MAX_TEST_DATE_GROUPS=0
else
  SEEDS=(7 42 2026)
  EPOCHS=120
  PATIENCE=18
  D_MODEL=128
  NUM_BLOCKS=4
  HEAD_HIDDEN=96
  BATCH_SIZE=512
  DATE_BATCH_COUNT=12
  SELECTION_METRICS=(val_macro_rank_ic val_h30_rank_ic)
  SMOOTHNESS_WEIGHTS=(0.0 0.005)
  MAX_TRAIN_DATE_GROUPS=0
  MAX_VAL_DATE_GROUPS=0
  MAX_TEST_DATE_GROUPS=0
fi

echo "--- P19 ${MODE}: build shared h5/h20/h30 features $(date)"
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

run_one() {
  local seed="$1"
  local selection_metric="$2"
  local smoothness="$3"
  local selection_tag="${selection_metric#val_}"
  local smooth_tag="${smoothness/./p}"
  local prefix="${MODEL_PREFIX}_${MODE}_ctx20_dm${D_MODEL}_b${NUM_BLOCKS}_${selection_tag}_smooth${smooth_tag}_seed${seed}"
  local summary_path="results/metrics/${prefix}_summary.csv"
  local directions_path="results/metrics/${prefix}_directions.csv"
  local rankic_summary_path="results/metrics/${prefix}_rankic_summary.csv"
  local model_path="results/models/${prefix}.pt"

  if [[ "${SKIP_COMPLETED}" == "1" && "${FORCE}" != "1" && -s "${summary_path}" && -s "${directions_path}" && -s "${rankic_summary_path}" && -s "${model_path}" ]]; then
    echo "--- P19 ${MODE}: skip completed ${prefix} $(date)"
    return
  fi

  echo "--- P19 ${MODE}: train ${prefix} $(date)"
  "${PYTHON_CMD[@]}" scripts/train_p19_timesfm_path_tsmixer.py \
    --features "${FEATURES}" \
    --manifest "${MANIFEST}" \
    --path-horizons 1 5 10 20 30 \
    --eval-horizons 5 20 30 \
    --target-transform cross_sectional_demean \
    --context-length 20 \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr 0.0004 \
    --weight-decay 0.001 \
    --d-model "${D_MODEL}" \
    --num-blocks "${NUM_BLOCKS}" \
    --head-hidden "${HEAD_HIDDEN}" \
    --dropout 0.25 \
    --direction-weight 0.01 \
    --rank-weight 0.03 \
    --rank-temperature 1.0 \
    --path-smoothness-weight "${smoothness}" \
    --residual-shrinkage 0.30 \
    --residual-penalty 0.01 \
    --batch-mode date \
    --date-batch-count "${DATE_BATCH_COUNT}" \
    --selection-metric "${selection_metric}" \
    --patience "${PATIENCE}" \
    --device auto \
    --amp \
    --num-workers 2 \
    --seed "${seed}" \
    --model-name "${prefix}" \
    --output-prefix "${prefix}" \
    --max-train-date-groups "${MAX_TRAIN_DATE_GROUPS}" \
    --max-val-date-groups "${MAX_VAL_DATE_GROUPS}" \
    --max-test-date-groups "${MAX_TEST_DATE_GROUPS}"

  "${PYTHON_CMD[@]}" scripts/summarize_rank_ic.py \
    --directions "results/metrics/${prefix}_directions.csv" \
    --group-by origin_date \
    --min-assets 8 \
    --long-short-fraction 0.2 \
    --output "results/metrics/${prefix}_rankic.csv" \
    --summary-output "results/metrics/${prefix}_rankic_summary.csv"
}

for seed in "${SEEDS[@]}"; do
  for selection_metric in "${SELECTION_METRICS[@]}"; do
    for smoothness in "${SMOOTHNESS_WEIGHTS[@]}"; do
      run_one "${seed}" "${selection_metric}" "${smoothness}"
    done
  done
done

echo "--- P19 ${MODE}: finished $(date)"
