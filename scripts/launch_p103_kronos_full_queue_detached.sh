#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

UV="${UV:-uv}"
PYTHON="${PYTHON:-.venv-p84-cu126/bin/python}"
DATA="${DATA:-data/processed/baostock_all_a_daily_ohlcv.csv}"
REFERENCE_DIRECTIONS="${REFERENCE_DIRECTIONS:-results/metrics/p60_dlinear_all_a_300_h5_h20_h30_ctx60_rankloss_seed7_directions.csv}"
KRONOS_TOKENIZER="${KRONOS_TOKENIZER:-NeoQuasar/Kronos-Tokenizer-2k}"
LOG="${LOG:-results/logs/p103_kronos_exact_all_a_300_queue.log}"
PID_FILE="${PID_FILE:-results/logs/p103_kronos_exact_all_a_300_queue.pid}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-32}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-60}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
WAIT_FOR_H12="${WAIT_FOR_H12:-1}"
H12_PID_FILE="${H12_PID_FILE:-results/logs/p103_ic_moe_patchtst_h12.pid}"

mkdir -p results/logs results/metrics

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p103-kronos-queue] already running pid=${PID}"
    exit 0
  fi
fi

run_one() {
  local model="$1"
  local label="$2"
  local tag
  tag="$(echo "${label}" | tr '[:upper:]' '[:lower:]' | tr '/-' '__')"
  local prefix="p103_${tag}_all_a_300_exact_h5_h20_h30"
  local summary="results/metrics/${prefix}_rankic_summary.csv"
  local local_args=()
  if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
    local_args+=(--local-files-only)
  fi
  if [[ -f "${summary}" && "${FORCE:-0}" != "1" ]]; then
    echo "[p103-kronos-queue] skip completed ${label}: ${summary}"
    cat "${summary}"
    return 0
  fi
  echo "[p103-kronos-queue] run ${label} prefix=${prefix} $(date -Is)"
  "${UV}" run --python "${PYTHON}" python scripts/run_kronos_all_a_300_exact_benchmark.py \
    --data "${DATA}" \
    --reference-directions "${REFERENCE_DIRECTIONS}" \
    --model "${model}" \
    --model-label "${label}" \
    --tokenizer "${KRONOS_TOKENIZER}" \
    --split test \
    --horizons 5 20 30 \
    --context-length "${CONTEXT_LENGTH}" \
    --device "${DEVICE}" \
    --batch-size "${BATCH_SIZE}" \
    --sample-count "${SAMPLE_COUNT:-1}" \
    --temperature "${TEMPERATURE:-1.0}" \
    --top-p "${TOP_P:-0.9}" \
    "${local_args[@]}" \
    --output-prefix "${prefix}" \
    --resume
  if [[ -f "${summary}" ]]; then
    echo "[p103-kronos-queue] summary for ${label}"
    cat "${summary}"
  fi
}

echo "[p103-kronos-queue] log=${LOG}"
(
  export PYTHONUNBUFFERED=1
  echo "[p103-kronos-queue] started $(date -Is)"
  echo "[p103-kronos-queue] python=${PYTHON} local_files_only=${LOCAL_FILES_ONLY} wait_for_h12=${WAIT_FOR_H12}"
  if [[ "${WAIT_FOR_H12}" == "1" && -f "${H12_PID_FILE}" ]]; then
    H12_PID="$(cat "${H12_PID_FILE}" 2>/dev/null || true)"
    while [[ -n "${H12_PID}" ]] && ps -p "${H12_PID}" >/dev/null 2>&1; do
      echo "[p103-kronos-queue] waiting for h12 pid=${H12_PID} $(date -Is)"
      sleep 60
    done
  fi
  run_one "NeoQuasar/Kronos-small" "Kronos-small"
  run_one "NeoQuasar/Kronos-base" "Kronos-base"
  echo "[p103-kronos-queue] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p103-kronos-queue] pid=${PID}"
