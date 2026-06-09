#!/usr/bin/env bash
set -euo pipefail

# Recover the all-A OHLCV and P51 feature files needed by P84 smoke.
# This is deliberately narrower than the old P30 full benchmark launcher:
# it rebuilds data/processed/baostock_all_a_daily_ohlcv.csv and
# data/processed/p51_all_a_{300,1000}_features_h5_h20_h30.csv, then runs P84
# preflight. It does not launch P84 training by itself.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

LOG="results/logs/p84_all_a_data_recovery.log"
PID_FILE="results/logs/p84_all_a_data_recovery.pid"
PYTHON="${PYTHON:-.venv-p84/bin/python}"
VENV_DIR="$(dirname "$(dirname "${PYTHON}")")"

mkdir -p results/logs results/metrics data/raw/baostock data/processed

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p84-data-recovery] already running pid=${PID}"
    exit 0
  fi
fi

(
  set -euo pipefail
  export PYTHONUNBUFFERED=1
  export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.org/simple}"
  export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
  echo "[p84-data-recovery] started $(date -Is)"
  if [[ ! -x "${PYTHON}" ]]; then
    uv venv "${VENV_DIR}"
  fi
  "${PYTHON}" -c "import baostock, pandas, numpy" >/dev/null 2>&1 || \
    uv pip install --python "${PYTHON}" baostock pandas numpy

  if [[ "${FORCE_DOWNLOAD:-0}" == "1" || ! -f data/processed/baostock_all_a_daily_ohlcv.csv ]]; then
    echo "[p84-data-recovery] download baostock all-A OHLCV $(date -Is)"
    "${PYTHON}" -u scripts/download_baostock_all_a_daily.py \
      --start-date "${START_DATE:-2016-01-01}" \
      --end-date "${END_DATE:-2026-06-05}" \
      --adjust "${ADJUST:-qfq}" \
      --sleep-seconds "${SLEEP_SECONDS:-0.03}" \
      --retries "${RETRIES:-3}" \
      --progress-every "${PROGRESS_EVERY:-100}" \
      --relogin-every "${RELOGIN_EVERY:-300}" \
      --workers "${WORKERS:-2}"
  else
    echo "[p84-data-recovery] existing OHLCV found; skip download"
  fi

  echo "[p84-data-recovery] build p51 all-A features $(date -Is)"
  "${PYTHON}" -u scripts/build_p51_all_a_features.py \
    --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
    --sample-sizes ${SAMPLE_SIZES:-300 1000} \
    --horizons 5 20 30 \
    --min-history-days "${MIN_HISTORY_DAYS:-720}" \
    --start-date "${START_DATE:-2016-01-01}" \
    --train-end "${TRAIN_END:-2021-12-31}" \
    --val-end "${VAL_END:-2023-12-31}" \
    --seed "${SEED:-7}"

  echo "[p84-data-recovery] run P84 preflight $(date -Is)"
  "${PYTHON}" -u scripts/preflight_p84_industry_transformer_moe.py \
    --scales ${PREFLIGHT_SCALES:-300 1000} \
    --seeds "${SEED:-7}"
  echo "[p84-data-recovery] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" > "${PID_FILE}"
echo "[p84-data-recovery] pid=${PID} log=${LOG}"
