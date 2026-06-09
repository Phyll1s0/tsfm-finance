#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p89_weak_balanced_industry_prior_moe.pid"
LOG="results/logs/p89_weak_balanced_industry_prior_moe.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "P89 weak balanced industry-prior MoE running: yes pid=${PID}"
    ps -o pid,ppid,etime,%cpu,%mem,rss,stat,cmd -p "${PID}" || true
  else
    echo "P89 weak balanced industry-prior MoE running: no stale_pid=${PID}"
  fi
else
  echo "P89 weak balanced industry-prior MoE running: no pid file"
fi

echo
echo "P89 train/wait processes:"
pgrep -af "p89_weak_balanced_industry_prior_moe|supergroup_prior_weak_inverse_sqrt|train_p51_financial_patch_transformer.py.*p87_industry_prior_moe.*weak_inverse_sqrt" || true

echo
echo "Latest P89 summaries:"
find results/metrics -maxdepth 1 -name 'p87_industry_prior_moe*supergroup_prior_weak_inverse_sqrt*_rankic_summary.csv' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -10 | cut -d' ' -f2- || true

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 80 "${LOG}"
else
  echo "missing ${LOG}"
fi
