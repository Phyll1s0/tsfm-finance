#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export UV_CACHE_DIR="${PROJECT_ROOT}/.cache/uv"

UV_RUN=(uv run)
if [[ "${UV_OFFLINE:-0}" == "1" ]]; then
  UV_RUN+=(--offline)
fi

COMMON_UV=(
  "${UV_RUN[@]}"
  --with numpy
  --with pandas
  --with scikit-learn
)

HORIZON="${HORIZON:-12}"
KRONOS_MODEL_LABEL="${KRONOS_MODEL_LABEL:-mini}"
PREFIX_SUFFIX="${PREFIX_SUFFIX:-paper_daily_h${HORIZON}_ext}"
OUTPUT_SUFFIX="${OUTPUT_SUFFIX:-${PREFIX_SUFFIX}}"
KRONOS_STOCK_PREFIX="${KRONOS_STOCK_PREFIX:-yfinance_personal_stock_kronos_${KRONOS_MODEL_LABEL}_${PREFIX_SUFFIX}}"
KRONOS_ETF_PREFIX="${KRONOS_ETF_PREFIX:-yfinance_personal_etf_kronos_${KRONOS_MODEL_LABEL}_${PREFIX_SUFFIX}}"
FINLITE_STOCK_PREFIX="${FINLITE_STOCK_PREFIX:-yfinance_personal_stock_finlite_${OUTPUT_SUFFIX}}"
FINLITE_ETF_PREFIX="${FINLITE_ETF_PREFIX:-yfinance_personal_etf_finlite_${OUTPUT_SUFFIX}}"

run_finlite_split() {
  local basket="$1"
  local min_assets="$2"
  local kronos_prefix="$3"
  local output_prefix="$4"

  "${COMMON_UV[@]}" python scripts/evaluate_finlite_paper_aligned_h12.py \
    --data data/processed/yfinance_personal_watchlist_daily_ohlcv_latest.csv \
    --symbols-file configs/stock_universes.csv \
    --universe "${basket}" \
    --kronos-directions "results/metrics/${kronos_prefix}_directions.csv" \
    --horizon "${HORIZON}" \
    --train-end 2021-12-31 \
    --val-end 2023-12-31 \
    --min-assets "${min_assets}" \
    --long-short-fraction 0.2 \
    --output-prefix "${output_prefix}"
}

run_finlite_split \
  personal_watchlist_stock \
  8 \
  "${KRONOS_STOCK_PREFIX}" \
  "${FINLITE_STOCK_PREFIX}"

run_finlite_split \
  personal_watchlist_etf \
  12 \
  "${KRONOS_ETF_PREFIX}" \
  "${FINLITE_ETF_PREFIX}"
