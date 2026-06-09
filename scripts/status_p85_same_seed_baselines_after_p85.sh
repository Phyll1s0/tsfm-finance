#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p85_same_seed_baselines_after_p85.pid"
LOG="results/logs/p85_same_seed_baselines_after_p85.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P85 same-seed baseline watcher running: yes pid=${PID}"
  else
    echo "P85 same-seed baseline watcher running: no stale_pid=${PID}"
  fi
else
  echo "P85 same-seed baseline watcher running: no pid_file"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
else
  echo "nvidia-smi: unavailable"
fi

echo
echo "P85/P83/P84 summary files for scale=300 seeds 42/2026:"
find results/metrics -maxdepth 1 -type f \( \
  -name 'p85_patchtst_moe_gate_tune_all_a_300_*_seed42_rankic_summary.csv' -o \
  -name 'p85_patchtst_moe_gate_tune_all_a_300_*_seed2026_rankic_summary.csv' -o \
  -name 'p83_patchtst_moe_from_p60_all_a_300_*_seed42_rankic_summary.csv' -o \
  -name 'p83_patchtst_moe_from_p60_all_a_300_*_seed2026_rankic_summary.csv' -o \
  -name 'p84_industry_patchtst_moe_from_p60_all_a_300_*_seed42_rankic_summary.csv' -o \
  -name 'p84_industry_patchtst_moe_from_p60_all_a_300_*_seed2026_rankic_summary.csv' \
\) -print | sort || true

echo
echo "Watcher log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 120 "${LOG}"
else
  echo "missing log=${LOG}"
fi
