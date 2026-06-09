#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p84_official_suite_after_recovery.pid"
LOG="results/logs/p84_official_suite_after_recovery.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P84 official suite-after-recovery running: yes pid=${PID}"
  else
    echo "P84 official suite-after-recovery running: no stale_pid=${PID}"
  fi
else
  echo "P84 official suite-after-recovery running: no pid_file"
fi

echo
echo "Data recovery:"
bash scripts/status_p84_all_a_data_recovery.sh | sed -n '1,100p' || true

echo
echo "Official suite:"
bash scripts/status_p84_official_moe_benchmark_suite.sh | sed -n '1,120p' || true

echo
echo "Suite-after-recovery log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 120 "${LOG}"
else
  echo "missing log=${LOG}"
fi
