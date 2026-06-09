#!/usr/bin/env bash
set -euo pipefail

# Wait for P84 all-A data recovery, then launch the official P84 smoke if
# preflight passes. This is useful when the baostock recovery takes a long time.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

LOG="results/logs/p84_smoke_after_recovery.log"
PID_FILE="results/logs/p84_smoke_after_recovery.pid"
RECOVERY_PID_FILE="results/logs/p84_all_a_data_recovery.pid"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-21600}"
POLL_SECONDS="${POLL_SECONDS:-120}"

mkdir -p results/logs

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p84-smoke-after-recovery] already running pid=${PID}"
    exit 0
  fi
fi

(
  set -euo pipefail
  export PYTHONUNBUFFERED=1
  echo "[p84-smoke-after-recovery] started $(date -Is)"
  start_epoch="$(date +%s)"
  while true; do
    recovery_running=0
    if [[ -f "${RECOVERY_PID_FILE}" ]]; then
      recovery_pid="$(cat "${RECOVERY_PID_FILE}")"
      if ps -p "${recovery_pid}" >/dev/null 2>&1; then
        recovery_running=1
      fi
    fi
    if [[ "${recovery_running}" == "0" ]]; then
      echo "[p84-smoke-after-recovery] data recovery is not running $(date -Is)"
      break
    fi
    now_epoch="$(date +%s)"
    elapsed=$((now_epoch - start_epoch))
    if (( elapsed > MAX_WAIT_SECONDS )); then
      echo "[p84-smoke-after-recovery] timeout waiting for data recovery elapsed=${elapsed}s"
      exit 3
    fi
    echo "[p84-smoke-after-recovery] waiting elapsed=${elapsed}s $(date -Is)"
    sleep "${POLL_SECONDS}"
  done

  echo "[p84-smoke-after-recovery] status after recovery"
  bash scripts/status_p84_all_a_data_recovery.sh || true

  if [[ ! -f results/metrics/p84_preflight_report.md ]]; then
    echo "[p84-smoke-after-recovery] missing preflight report; running preflight"
    .venv-p84/bin/python -u scripts/preflight_p84_industry_transformer_moe.py --scales 300 1000 --seeds 7
  fi
  if ! grep -q "Overall: PASS" results/metrics/p84_preflight_report.md; then
    echo "[p84-smoke-after-recovery] preflight did not PASS; not launching smoke"
    sed -n '1,120p' results/metrics/p84_preflight_report.md || true
    exit 4
  fi

  echo "[p84-smoke-after-recovery] launching P84 official smoke $(date -Is)"
  SCALES="${SCALES:-300 1000}" \
  SEEDS="${SEEDS:-7}" \
  EPOCHS="${EPOCHS:-2}" \
  DEVICE="${DEVICE:-auto}" \
  bash scripts/launch_p84_industry_transformer_moe_detached.sh
  echo "[p84-smoke-after-recovery] launched smoke $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" > "${PID_FILE}"
echo "[p84-smoke-after-recovery] pid=${PID} log=${LOG}"
