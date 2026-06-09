#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p82_multiscale_conditioned_moe.pid"
LOG="results/logs/p82_multiscale_conditioned_moe.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P82 running: yes pid=${PID}"
  else
    echo "P82 running: no stale_pid=${PID}"
  fi
else
  echo "P82 running: no pid_file"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
else
  echo "nvidia-smi: unavailable"
fi

echo
echo "Latest summaries:"
find results/metrics -maxdepth 1 -type f -name 'p82_multiscale_conditioned_moe_*_rankic_summary.csv' -print | sort | tail -n 20 || true

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 100 "${LOG}"
else
  echo "missing log=${LOG}"
fi
