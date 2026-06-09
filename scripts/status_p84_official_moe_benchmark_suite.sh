#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p84_official_moe_benchmark_suite.pid"
LOG="results/logs/p84_official_moe_benchmark_suite.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P84 official suite running: yes pid=${PID}"
  else
    echo "P84 official suite running: no stale_pid=${PID}"
  fi
else
  echo "P84 official suite running: no pid_file"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
else
  echo "nvidia-smi: unavailable"
fi

echo
echo "Latest MoE summaries:"
find results/metrics -maxdepth 1 -type f \( \
  -name 'p84_industry_patchtst_moe_from_p60_all_a_*_rankic_summary.csv' -o \
  -name 'p83_patchtst_moe_from_p60_all_a_*_rankic_summary.csv' -o \
  -name 'p81_patchtst_moe_all_a_*_rankic_summary.csv' -o \
  -name 'p82_multiscale_conditioned_moe_all_a_*_rankic_summary.csv' \
  \) -print | sort | tail -n 40 || true

echo
echo "Decision:"
if [[ -f results/metrics/p84_main_selling_point_decision_report.md ]]; then
  sed -n '1,80p' results/metrics/p84_main_selling_point_decision_report.md
else
  echo "missing results/metrics/p84_main_selling_point_decision_report.md"
fi

echo
echo "Goal audit:"
if [[ -f results/metrics/p84_goal_completion_audit_report.md ]]; then
  sed -n '1,80p' results/metrics/p84_goal_completion_audit_report.md
else
  echo "missing results/metrics/p84_goal_completion_audit_report.md"
fi

echo
echo "Suite log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 140 "${LOG}"
else
  echo "missing log=${LOG}"
fi
