#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p83_patchtst_moe_from_p60.pid"
LOG="results/logs/p83_patchtst_moe_from_p60.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P83 running: yes pid=${PID}"
  else
    echo "P83 running: no stale_pid=${PID}"
  fi
else
  echo "P83 running: no pid_file"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
else
  echo "nvidia-smi: unavailable"
fi

echo
echo "Latest summaries:"
find results/metrics -maxdepth 1 -type f -name 'p83_patchtst_moe_from_p60_*_rankic_summary.csv' -print | sort | tail -n 20 || true

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 80 "${LOG}"
else
  echo "missing log=${LOG}"
fi
