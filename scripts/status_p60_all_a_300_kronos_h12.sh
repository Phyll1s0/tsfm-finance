#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PREFIX="${1:-p60_all_a_300_kronos_small_h12_n4}"
LOG="results/logs/${PREFIX}.log"
PID_FILE="results/logs/${PREFIX}.pid"

echo "== P60 Kronos h12 status =="
echo "prefix=${PREFIX}"
if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "pid=${PID} running=yes"
  else
    echo "pid=${PID} running=no"
  fi
else
  echo "pid_file=missing"
fi

NVIDIA_SMI=""
if command -v nvidia-smi >/dev/null 2>&1; then
  NVIDIA_SMI="$(command -v nvidia-smi)"
elif [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  NVIDIA_SMI="/usr/lib/wsl/lib/nvidia-smi"
fi

if [[ -n "${NVIDIA_SMI}" ]]; then
  echo
  echo "== GPU =="
  "${NVIDIA_SMI}" --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits || true
fi

echo
echo "== Outputs =="
ls -lh \
  "results/metrics/${PREFIX}_summary.csv" \
  "results/metrics/${PREFIX}_directions.csv" \
  "results/metrics/${PREFIX}_rankic.csv" \
  "results/metrics/${PREFIX}_rankic_summary.csv" 2>/dev/null || true

if [[ -f "${LOG}" ]]; then
  echo
  echo "== Log tail =="
  tail -n 40 "${LOG}"
else
  echo
  echo "log=missing"
fi
