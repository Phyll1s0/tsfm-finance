#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export UV_CACHE_DIR="${PROJECT_ROOT}/.cache/uv"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_HUB_CACHE="${PROJECT_ROOT}/.cache/huggingface/transformers"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

COMMON_UV=(
  uv run
  --with numpy
  --with pandas
  --with matplotlib
  --with scikit-learn
  --with torch
  --with transformers
  --with huggingface_hub
  --with einops
  --with tqdm
  --with safetensors
)

run_kronos_split() {
  local basket="$1"
  local min_assets="$2"
  local prefix="$3"

  "${COMMON_UV[@]}" python scripts/run_yfinance_kronos_calendar_eval.py \
    --data data/processed/yfinance_personal_watchlist_daily_ohlcv_latest.csv \
    --symbols-file configs/stock_universes.csv \
    --universe "${basket}" \
    --model NeoQuasar/Kronos-mini \
    --tokenizer NeoQuasar/Kronos-Tokenizer-2k \
    --target log_return \
    --context-length 40 \
    --prediction-length 12 \
    --target-start-min 2024-07-01 \
    --calendar-step 10 \
    --max-dates 24 \
    --min-assets "${min_assets}" \
    --device cpu \
    --sample-count 1 \
    --local-files-only \
    --output-prefix "${prefix}"

  uv run --with numpy --with pandas python scripts/summarize_rank_ic.py \
    --directions "results/metrics/${prefix}_directions.csv" \
    --group-by target_end \
    --min-assets "${min_assets}" \
    --long-short-fraction 0.2 \
    --output "results/metrics/${prefix}_rankic.csv" \
    --summary-output "results/metrics/${prefix}_rankic_summary.csv"
}

run_kronos_split personal_watchlist_stock 8 yfinance_personal_stock_kronos_mini_paper_daily_h12_ext
run_kronos_split personal_watchlist_etf 12 yfinance_personal_etf_kronos_mini_paper_daily_h12_ext
