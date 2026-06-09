#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p86_same_scale_baseline_backfill.pid"
LOG="results/logs/p86_same_scale_baseline_backfill.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P86 same-scale baseline backfill running: yes pid=${PID}"
  else
    echo "P86 same-scale baseline backfill running: no stale_pid=${PID}"
  fi
else
  echo "P86 same-scale baseline backfill running: no pid file"
fi

echo
echo "Latest baseline summaries:"
find results/metrics -maxdepth 1 -type f \
  \( -name 'p86_baseline_p60_patchtst_all_a_*_rankic_summary.csv' \
     -o -name 'p83_patchtst_moe_from_p60_all_a_1000_*_rankic_summary.csv' \
     -o -name 'p83_patchtst_moe_from_p60_all_a_3000_*_rankic_summary.csv' \
     -o -name 'p84_industry_patchtst_moe_from_p60_all_a_1000_*_rankic_summary.csv' \
     -o -name 'p84_industry_patchtst_moe_from_p60_all_a_3000_*_rankic_summary.csv' \) \
  -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -n 40 || true

echo
echo "P86 comparison report:"
if [[ -f results/metrics/p86_transformer_moe_full_comparison_report.md ]]; then
  sed -n '1,140p' results/metrics/p86_transformer_moe_full_comparison_report.md
else
  echo "missing results/metrics/p86_transformer_moe_full_comparison_report.md"
fi

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 80 "${LOG}"
else
  echo "missing ${LOG}"
fi
