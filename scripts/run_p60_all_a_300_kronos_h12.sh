#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # WSL2 exposes CUDA libraries outside the usual linker path.
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p30/bin/python}"
DATA="${DATA:-data/processed/baostock_all_a_daily_ohlcv.csv}"
FEATURES="${FEATURES:-data/processed/p51_all_a_300_features_h5_h20_h30.csv}"
KRONOS_MODEL="${KRONOS_MODEL:-NeoQuasar/Kronos-small}"
KRONOS_MODEL_LABEL="${KRONOS_MODEL_LABEL:-$(basename "${KRONOS_MODEL}" | tr '[:upper:]' '[:lower:]' | tr '-' '_')}"
KRONOS_MODEL_LABEL="${KRONOS_MODEL_LABEL#kronos_}"
KRONOS_TOKENIZER="${KRONOS_TOKENIZER:-NeoQuasar/Kronos-Tokenizer-2k}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-40}"
HORIZON="${HORIZON:-12}"
TARGET_START_MIN="${TARGET_START_MIN:-2024-07-01}"
TARGET_START_MAX="${TARGET_START_MAX:-}"
CALENDAR_STEP="${CALENDAR_STEP:-20}"
MAX_DATES="${MAX_DATES:-4}"
MIN_ASSETS="${MIN_ASSETS:-250}"
DEVICE="${DEVICE:-cuda}"
SAMPLE_COUNT="${SAMPLE_COUNT:-1}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-p60_all_a_300_kronos_${KRONOS_MODEL_LABEL}_h${HORIZON}_n${MAX_DATES}}"

if [[ ! -x "${PYTHON}" ]]; then
  echo "Python executable not found: ${PYTHON}" >&2
  exit 1
fi

mapfile -t SYMBOLS < <("${PYTHON}" - <<PY
import pandas as pd
features = pd.read_csv("${FEATURES}", usecols=["symbol"])
for symbol in features["symbol"].drop_duplicates().sort_values():
    print(symbol)
PY
)

echo "[p60] symbols=${#SYMBOLS[@]} model=${KRONOS_MODEL} horizon=${HORIZON} max_dates=${MAX_DATES} device=${DEVICE}"

LOCAL_ARGS=()
if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
  LOCAL_ARGS+=(--local-files-only)
fi
MAX_ARGS=()
if [[ -n "${TARGET_START_MAX}" ]]; then
  MAX_ARGS+=(--target-start-max "${TARGET_START_MAX}")
fi

"${PYTHON}" scripts/run_yfinance_kronos_calendar_eval.py \
  --data "${DATA}" \
  --symbols "${SYMBOLS[@]}" \
  --model "${KRONOS_MODEL}" \
  --tokenizer "${KRONOS_TOKENIZER}" \
  --target log_return \
  --context-length "${CONTEXT_LENGTH}" \
  --prediction-length "${HORIZON}" \
  --target-start-min "${TARGET_START_MIN}" \
  "${MAX_ARGS[@]}" \
  --calendar-step "${CALENDAR_STEP}" \
  --max-dates "${MAX_DATES}" \
  --min-assets "${MIN_ASSETS}" \
  --device "${DEVICE}" \
  --sample-count "${SAMPLE_COUNT}" \
  "${LOCAL_ARGS[@]}" \
  --output-prefix "${OUTPUT_PREFIX}"

"${PYTHON}" scripts/summarize_rank_ic.py \
  --directions "results/metrics/${OUTPUT_PREFIX}_directions.csv" \
  --group-by target_end \
  --min-assets "${MIN_ASSETS}" \
  --long-short-fraction 0.2 \
  --output "results/metrics/${OUTPUT_PREFIX}_rankic.csv" \
  --summary-output "results/metrics/${OUTPUT_PREFIX}_rankic_summary.csv"

echo "[p60] wrote results/metrics/${OUTPUT_PREFIX}_rankic_summary.csv"
