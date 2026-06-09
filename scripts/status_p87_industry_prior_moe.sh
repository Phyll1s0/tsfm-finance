#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p87_industry_prior_moe.pid"
LOG="results/logs/p87_industry_prior_moe.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P87 industry-prior MoE running: yes pid=${PID}"
    ps -o pid,ppid,etime,%cpu,%mem,rss,stat,cmd -p "${PID}" || true
  else
    echo "P87 industry-prior MoE running: no stale_pid=${PID}"
  fi
else
  echo "P87 industry-prior MoE running: no pid file"
fi

echo
echo "P87 train/wait processes:"
pgrep -af "p87_industry_prior_moe|launch_p87_industry_prior_moe|train_p51_financial_patch_transformer.py.*p87" || true

echo
echo "Latest P87 summaries:"
find results/metrics -maxdepth 1 \( -name 'p87_industry_prior_moe*_rankic_summary.csv' -o -name 'p87_smoke_prior_debug_rankic_summary.csv' \) -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -10 | cut -d' ' -f2- || true

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 80 "${LOG}"
else
  echo "missing log=${LOG}"
fi
