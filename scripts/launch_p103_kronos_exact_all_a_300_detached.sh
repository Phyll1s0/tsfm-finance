#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p30/bin/python}"
DATA="${DATA:-data/processed/baostock_all_a_daily_ohlcv.csv}"
REFERENCE_DIRECTIONS="${REFERENCE_DIRECTIONS:-results/metrics/p60_dlinear_all_a_300_h5_h20_h30_ctx60_rankloss_seed7_directions.csv}"
KRONOS_MODEL="${KRONOS_MODEL:-NeoQuasar/Kronos-small}"
KRONOS_MODEL_LABEL="${KRONOS_MODEL_LABEL:-$(basename "${KRONOS_MODEL}")}"
KRONOS_TOKENIZER="${KRONOS_TOKENIZER:-NeoQuasar/Kronos-Tokenizer-2k}"
MODEL_TAG="$(echo "${KRONOS_MODEL_LABEL}" | tr '[:upper:]' '[:lower:]' | tr '/-' '__')"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-p103_${MODEL_TAG}_all_a_300_exact_h5_h20_h30}"
LOG="${LOG:-results/logs/${OUTPUT_PREFIX}.log}"
PID_FILE="${PID_FILE:-results/logs/${OUTPUT_PREFIX}.pid}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-32}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-60}"
MAX_ORIGIN_DATES="${MAX_ORIGIN_DATES:-0}"
MAX_SYMBOLS_PER_DATE="${MAX_SYMBOLS_PER_DATE:-0}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"

mkdir -p results/logs

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p103-launch] already running pid=${PID} output_prefix=${OUTPUT_PREFIX}"
    exit 0
  fi
fi

LOCAL_ARGS=()
if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
  LOCAL_ARGS+=(--local-files-only)
fi

LIMIT_ARGS=()
if [[ "${MAX_ORIGIN_DATES}" != "0" ]]; then
  LIMIT_ARGS+=(--max-origin-dates "${MAX_ORIGIN_DATES}")
fi
if [[ "${MAX_SYMBOLS_PER_DATE}" != "0" ]]; then
  LIMIT_ARGS+=(--max-symbols-per-date "${MAX_SYMBOLS_PER_DATE}")
fi

echo "[p103-launch] log=${LOG} model=${KRONOS_MODEL} output_prefix=${OUTPUT_PREFIX}"
(
  export PYTHONUNBUFFERED=1
  "${PYTHON}" scripts/run_kronos_all_a_300_exact_benchmark.py \
    --data "${DATA}" \
    --reference-directions "${REFERENCE_DIRECTIONS}" \
    --model "${KRONOS_MODEL}" \
    --model-label "${KRONOS_MODEL_LABEL}" \
    --tokenizer "${KRONOS_TOKENIZER}" \
    --split test \
    --horizons 5 20 30 \
    --context-length "${CONTEXT_LENGTH}" \
    --device "${DEVICE}" \
    --batch-size "${BATCH_SIZE}" \
    --sample-count "${SAMPLE_COUNT:-1}" \
    --temperature "${TEMPERATURE:-1.0}" \
    --top-p "${TOP_P:-0.9}" \
    "${LOCAL_ARGS[@]}" \
    "${LIMIT_ARGS[@]}" \
    --output-prefix "${OUTPUT_PREFIX}" \
    --resume
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p103-launch] pid=${PID}"
