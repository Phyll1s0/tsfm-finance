#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export UV_CACHE_DIR="${PROJECT_ROOT}/.cache/uv"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_HUB_CACHE="${PROJECT_ROOT}/.cache/huggingface/transformers"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

UV_RUN=(uv run)
if [[ "${UV_OFFLINE:-0}" == "1" ]]; then
  UV_RUN+=(--offline)
fi

KRONOS_MODEL="${KRONOS_MODEL:-NeoQuasar/Kronos-mini}"
KRONOS_MODEL_LABEL="${KRONOS_MODEL_LABEL:-$(basename "${KRONOS_MODEL}" | tr '[:upper:]' '[:lower:]' | tr '-' '_')}"
KRONOS_TOKENIZER="${KRONOS_TOKENIZER:-NeoQuasar/Kronos-Tokenizer-2k}"
HORIZON="${HORIZON:-12}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-40}"
CALENDAR_STEP="${CALENDAR_STEP:-10}"
MAX_DATES="${MAX_DATES:-24}"
TARGET_START_MIN="${TARGET_START_MIN:-2024-07-01}"
PREFIX_SUFFIX="${PREFIX_SUFFIX:-paper_daily_h${HORIZON}_ext_step${CALENDAR_STEP}_n${MAX_DATES}}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
DEVICE="${DEVICE:-cpu}"
SAMPLE_COUNT="${SAMPLE_COUNT:-1}"

COMMON_UV=(
  "${UV_RUN[@]}"
  --with numpy
  --with pandas
  --with matplotlib
  --with scikit-learn
  --with torch
  --with transformers
  --with huggingface_hub
  --with socksio
  --with einops
  --with tqdm
  --with safetensors
)

run_kronos_split() {
  local basket="$1"
  local asset_label="$2"
  local min_assets="$3"
  local prefix="yfinance_personal_${asset_label}_kronos_${KRONOS_MODEL_LABEL}_${PREFIX_SUFFIX}"
  local local_args=()

  if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
    local_args+=(--local-files-only)
  fi

  "${COMMON_UV[@]}" python scripts/run_yfinance_kronos_calendar_eval.py \
    --data data/processed/yfinance_personal_watchlist_daily_ohlcv_latest.csv \
    --symbols-file configs/stock_universes.csv \
    --universe "${basket}" \
    --model "${KRONOS_MODEL}" \
    --tokenizer "${KRONOS_TOKENIZER}" \
    --target log_return \
    --context-length "${CONTEXT_LENGTH}" \
    --prediction-length "${HORIZON}" \
    --target-start-min "${TARGET_START_MIN}" \
    --calendar-step "${CALENDAR_STEP}" \
    --max-dates "${MAX_DATES}" \
    --min-assets "${min_assets}" \
    --device "${DEVICE}" \
    --sample-count "${SAMPLE_COUNT}" \
    "${local_args[@]}" \
    --output-prefix "${prefix}"

  "${UV_RUN[@]}" --with numpy --with pandas python scripts/summarize_rank_ic.py \
    --directions "results/metrics/${prefix}_directions.csv" \
    --group-by target_end \
    --min-assets "${min_assets}" \
    --long-short-fraction 0.2 \
    --output "results/metrics/${prefix}_rankic.csv" \
    --summary-output "results/metrics/${prefix}_rankic_summary.csv"
}

run_kronos_split personal_watchlist_stock stock 8
run_kronos_split personal_watchlist_etf etf 12
