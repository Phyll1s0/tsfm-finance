#!/usr/bin/env bash
set -euo pipefail

# Wait for P84 all-A data recovery, then launch the official P84/P83 MoE
# benchmark suite. This complements the older single-P84 smoke watcher.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-.venv-p84/bin/python}"
LOG="results/logs/p84_official_suite_after_recovery.log"
PID_FILE="results/logs/p84_official_suite_after_recovery.pid"
RECOVERY_PID_FILE="results/logs/p84_all_a_data_recovery.pid"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-21600}"
POLL_SECONDS="${POLL_SECONDS:-120}"

mkdir -p results/logs

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p84-suite-after-recovery] already running pid=${PID}"
    exit 0
  fi
fi

(
  set -euo pipefail
  export PYTHONUNBUFFERED=1
  echo "[p84-suite-after-recovery] started $(date -Is)"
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
      echo "[p84-suite-after-recovery] data recovery is not running $(date -Is)"
      break
    fi
    now_epoch="$(date +%s)"
    elapsed=$((now_epoch - start_epoch))
    if (( elapsed > MAX_WAIT_SECONDS )); then
      echo "[p84-suite-after-recovery] timeout waiting for data recovery elapsed=${elapsed}s"
      exit 3
    fi
    echo "[p84-suite-after-recovery] waiting elapsed=${elapsed}s $(date -Is)"
    sleep "${POLL_SECONDS}"
  done

  echo "[p84-suite-after-recovery] status after recovery"
  bash scripts/status_p84_all_a_data_recovery.sh || true

  echo "[p84-suite-after-recovery] preflight"
  "${PYTHON}" scripts/preflight_p84_industry_transformer_moe.py --scales ${SCALES:-300 1000} --seeds ${SEEDS:-7}
  if ! grep -q "Overall: PASS" results/metrics/p84_preflight_report.md; then
    echo "[p84-suite-after-recovery] preflight did not PASS; not launching suite"
    sed -n '1,160p' results/metrics/p84_preflight_report.md || true
    exit 4
  fi

  echo "[p84-suite-after-recovery] launching official suite $(date -Is)"
  MODE="${MODE:-smoke}" \
  RUN_P84="${RUN_P84:-1}" \
  RUN_P83="${RUN_P83:-1}" \
  RUN_P81="${RUN_P81:-0}" \
  RUN_P82="${RUN_P82:-0}" \
  SCALES="${SCALES:-300 1000}" \
  SEEDS="${SEEDS:-7}" \
  EPOCHS="${EPOCHS:-2}" \
  DEVICE="${DEVICE:-auto}" \
  bash scripts/launch_p84_official_moe_benchmark_suite_detached.sh
  echo "[p84-suite-after-recovery] launched suite $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" > "${PID_FILE}"
echo "[p84-suite-after-recovery] pid=${PID} log=${LOG}"
