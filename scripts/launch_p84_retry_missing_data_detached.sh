#!/usr/bin/env bash
set -euo pipefail

# Retry missing baostock raw files without forcing existing files, then rebuild
# the P51 all-A feature files and P84 preflight. This is intended for session
# drops near the end of the all-A download.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

LOG="results/logs/p84_retry_missing_data.log"
PID_FILE="results/logs/p84_retry_missing_data.pid"
PYTHON="${PYTHON:-.venv-p84/bin/python}"
VENV_DIR="$(dirname "$(dirname "${PYTHON}")")"

mkdir -p results/logs results/metrics data/raw/baostock data/processed

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p84-retry-missing] already running pid=${PID}"
    exit 0
  fi
fi

(
  set -euo pipefail
  export PYTHONUNBUFFERED=1
  export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.org/simple}"
  export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
  echo "[p84-retry-missing] started $(date -Is)"
  if [[ ! -x "${PYTHON}" ]]; then
    uv venv "${VENV_DIR}"
  fi
  "${PYTHON}" -c "import baostock, pandas, numpy" >/dev/null 2>&1 || \
    uv pip install --python "${PYTHON}" baostock pandas numpy

  echo "[p84-retry-missing] retry missing raw files $(date -Is)"
  "${PYTHON}" -u scripts/download_baostock_all_a_daily.py \
    --start-date "${START_DATE:-2016-01-01}" \
    --end-date "${END_DATE:-2026-06-05}" \
    --adjust "${ADJUST:-qfq}" \
    --sleep-seconds "${SLEEP_SECONDS:-0.05}" \
    --retries "${RETRIES:-6}" \
    --progress-every "${PROGRESS_EVERY:-200}" \
    --relogin-every "${RELOGIN_EVERY:-50}" \
    --workers "${WORKERS:-1}"

  echo "[p84-retry-missing] rebuild p51 all-A features $(date -Is)"
  "${PYTHON}" -u scripts/build_p51_all_a_features.py \
    --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
    --sample-sizes ${SAMPLE_SIZES:-300 1000} \
    --horizons 5 20 30 \
    --min-history-days "${MIN_HISTORY_DAYS:-720}" \
    --start-date "${START_DATE:-2016-01-01}" \
    --train-end "${TRAIN_END:-2021-12-31}" \
    --val-end "${VAL_END:-2023-12-31}" \
    --seed "${SEED:-7}"

  echo "[p84-retry-missing] run P84 preflight $(date -Is)"
  "${PYTHON}" -u scripts/preflight_p84_industry_transformer_moe.py \
    --scales ${PREFLIGHT_SCALES:-300 1000} \
    --seeds "${SEED:-7}"
  echo "[p84-retry-missing] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" > "${PID_FILE}"
echo "[p84-retry-missing] pid=${PID} log=${LOG}"
