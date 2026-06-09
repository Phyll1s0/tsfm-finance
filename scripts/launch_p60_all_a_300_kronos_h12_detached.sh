#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MAX_DATES="${MAX_DATES:-8}"
HORIZON="${HORIZON:-12}"
KRONOS_MODEL="${KRONOS_MODEL:-NeoQuasar/Kronos-small}"
KRONOS_MODEL_LABEL="${KRONOS_MODEL_LABEL:-$(basename "${KRONOS_MODEL}" | tr '[:upper:]' '[:lower:]' | tr '-' '_')}"
KRONOS_MODEL_LABEL="${KRONOS_MODEL_LABEL#kronos_}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-p60_all_a_300_kronos_${KRONOS_MODEL_LABEL}_h${HORIZON}_n${MAX_DATES}}"
LOG="results/logs/${OUTPUT_PREFIX}.log"
PID_FILE="results/logs/${OUTPUT_PREFIX}.pid"

mkdir -p results/logs

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p60-launch] already running pid=${PID} prefix=${OUTPUT_PREFIX}"
    exit 0
  fi
fi

echo "[p60-launch] prefix=${OUTPUT_PREFIX} max_dates=${MAX_DATES} log=${LOG}"
(
  export MAX_DATES
  export HORIZON
  export KRONOS_MODEL
  export KRONOS_MODEL_LABEL
  export OUTPUT_PREFIX
  export LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
  export DEVICE="${DEVICE:-cuda}"
  bash scripts/run_p60_all_a_300_kronos_h12.sh
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p60-launch] pid=${PID}"
