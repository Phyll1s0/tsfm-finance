#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p84_retry_missing_data.pid"
LOG="results/logs/p84_retry_missing_data.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P84 retry missing data running: yes pid=${PID}"
  else
    echo "P84 retry missing data running: no stale_pid=${PID}"
  fi
else
  echo "P84 retry missing data running: no pid_file"
fi

echo
echo "Raw baostock files:"
raw_count="$(find data/raw/baostock/all_a_daily -type f -name '*.csv' 2>/dev/null | wc -l | tr -d ' ')"
echo "${raw_count}/5207"

echo
echo "Download failures:"
if [[ -f results/logs/baostock_all_a_download_failures.csv ]]; then
  wc -l results/logs/baostock_all_a_download_failures.csv
  sed -n '1,20p' results/logs/baostock_all_a_download_failures.csv
else
  echo "missing results/logs/baostock_all_a_download_failures.csv"
fi

echo
echo "Feature recovery summary:"
if [[ -f results/metrics/p51_all_a_feature_recovery_summary.csv ]]; then
  sed -n '1,20p' results/metrics/p51_all_a_feature_recovery_summary.csv
else
  echo "missing results/metrics/p51_all_a_feature_recovery_summary.csv"
fi

echo
echo "P84 preflight:"
if [[ -f results/metrics/p84_preflight_report.md ]]; then
  sed -n '1,80p' results/metrics/p84_preflight_report.md
else
  echo "missing results/metrics/p84_preflight_report.md"
fi

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 120 "${LOG}"
else
  echo "missing log=${LOG}"
fi
