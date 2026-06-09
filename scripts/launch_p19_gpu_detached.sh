#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-pilot}"
if [[ "${MODE}" != "smoke" && "${MODE}" != "pilot" && "${MODE}" != "full" ]]; then
  echo "MODE must be smoke, pilot, or full, got: ${MODE}" >&2
  exit 2
fi

mkdir -p results/logs results/pids

LOG_PATH="results/logs/p19_gpu_${MODE}_$(date +%Y%m%d_%H%M%S).log"
PID_PATH="results/pids/p19_gpu_${MODE}.pid"

echo "--- launching P19 ${MODE} GPU sweep"
echo "--- log: ${LOG_PATH}"

nohup bash scripts/run_p19_timesfm_path_tsmixer_ssh.sh "${MODE}" >"${LOG_PATH}" 2>&1 &
PID="$!"
echo "${PID}" >"${PID_PATH}"

echo "--- pid: ${PID}"
echo "--- pid file: ${PID_PATH}"
