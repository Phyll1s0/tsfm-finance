#!/usr/bin/env bash
set -euo pipefail

# Start P16 full GPU sweep in the background on the SSH machine.
# Run from project root:
#   bash scripts/launch_p16_gpu_full_detached.sh

mkdir -p results/logs results/pids

PID_FILE="results/pids/p16_gpu_full.pid"
LOG_POINTER="results/pids/p16_gpu_full.log"

if [[ -s "${PID_FILE}" ]]; then
  existing_pid="$(cat "${PID_FILE}")"
  if [[ -n "${existing_pid}" ]] && kill -0 "${existing_pid}" 2>/dev/null; then
    echo "P16 full already appears to be running: pid=${existing_pid}"
    if [[ -s "${LOG_POINTER}" ]]; then
      echo "log=$(cat "${LOG_POINTER}")"
    fi
    exit 0
  fi
fi

stamp="$(date +%Y%m%d_%H%M%S)"
log_path="results/logs/p16_gpu_full_${stamp}.log"

echo "Starting P16 full GPU sweep..."
echo "log=${log_path}"
nohup bash scripts/run_p16_theme_conditioned_tsmixer_ssh.sh full > "${log_path}" 2>&1 &
pid="$!"
echo "${pid}" > "${PID_FILE}"
echo "${log_path}" > "${LOG_POINTER}"
echo "pid=${pid}"
echo "Use: bash scripts/status_p16_gpu_full.sh"
