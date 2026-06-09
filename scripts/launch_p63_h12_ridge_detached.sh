#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-.venv-p30/bin/python}"
DATA="${DATA:-data/processed/baostock_all_a_daily_ohlcv.csv}"
SOURCE_FEATURES="${SOURCE_FEATURES:-data/processed/p51_all_a_300_features_h5_h20_h30.csv}"
FEATURES="${FEATURES:-data/processed/p63_all_a_300_features_h12.csv}"
PREFIX="${PREFIX:-p63_all_a_300_h12_kline_ridge}"
LOG="results/logs/${PREFIX}.log"
PID_FILE="results/logs/${PREFIX}.pid"

mkdir -p results/logs

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p63-ridge-launch] already running pid=${PID} prefix=${PREFIX}"
    exit 0
  fi
fi

echo "[p63-ridge-launch] prefix=${PREFIX} log=${LOG}"
(
  export PYTHONUNBUFFERED=1
  if [[ "${REBUILD_FEATURES:-0}" == "1" || ! -s "${FEATURES}" ]]; then
    "${PYTHON}" scripts/build_p63_h12_features.py \
      --ohlcv-data "${DATA}" \
      --source-features "${SOURCE_FEATURES}" \
      --output "${FEATURES}" \
      --summary-output "data/processed/p63_all_a_300_features_h12_summary.csv" \
      --horizon 12
  else
    echo "[p63-ridge] reuse existing features=${FEATURES}"
  fi

  "${PYTHON}" scripts/evaluate_p63_h12_ridge_from_features.py \
    --features "${FEATURES}" \
    --horizon 12 \
    --model-name p63_kline_ridge_h12 \
    --output-prefix "${PREFIX}"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p63-ridge-launch] pid=${PID}"
