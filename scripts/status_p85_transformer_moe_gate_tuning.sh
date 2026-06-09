#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p85_transformer_moe_gate_tuning.pid"
LOG="results/logs/p85_transformer_moe_gate_tuning.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P85 Transformer-MoE tuning running: yes pid=${PID}"
  else
    echo "P85 Transformer-MoE tuning running: no stale_pid=${PID}"
  fi
else
  echo "P85 Transformer-MoE tuning running: no pid file"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
fi

echo
echo "Latest P85 summaries:"
find results/metrics -maxdepth 1 -type f -name 'p85_patchtst_moe_gate_tune_*_rankic_summary.csv' -print | sort | tail -n 20 || true

echo
echo "P85 report:"
if [[ -f results/metrics/p85_transformer_moe_tuning_report.md ]]; then
  sed -n '1,180p' results/metrics/p85_transformer_moe_tuning_report.md
else
  echo "missing results/metrics/p85_transformer_moe_tuning_report.md"
fi

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 80 "${LOG}"
else
  echo "missing ${LOG}"
fi
