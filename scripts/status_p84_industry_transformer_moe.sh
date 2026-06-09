#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p84_industry_transformer_moe.pid"
LOG="results/logs/p84_industry_transformer_moe.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P84 running: yes pid=${PID}"
  else
    echo "P84 running: no stale_pid=${PID}"
  fi
else
  echo "P84 running: no pid_file"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
else
  echo "nvidia-smi: unavailable"
fi

echo
echo "Industry labels:"
if [[ -f configs/a_share_industry_labels.csv ]]; then
  wc -l configs/a_share_industry_labels.csv
  head -n 5 configs/a_share_industry_labels.csv
else
  echo "missing configs/a_share_industry_labels.csv"
fi

echo
echo "Condition labels:"
if [[ -f configs/p84_condition_labels.csv ]]; then
  wc -l configs/p84_condition_labels.csv
  head -n 5 configs/p84_condition_labels.csv
else
  echo "missing configs/p84_condition_labels.csv"
fi

echo
echo "Latest summaries:"
find results/metrics -maxdepth 1 -type f -name 'p84_industry_patchtst_moe_from_p60_*_rankic_summary.csv' -print | sort | tail -n 20 || true

echo
echo "Latest reports:"
find results/metrics -maxdepth 1 -type f \( -name 'p84_industry_transformer_moe_report.md' -o -name 'p82_gate_condition_audit_report.md' \) -print | sort || true

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 100 "${LOG}"
else
  echo "missing log=${LOG}"
fi
