#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${PID_FILE:-results/logs/p90_entropy_guarded_weak_prior_moe.pid}"
LOG="${LOG:-results/logs/p90_entropy_guarded_weak_prior_moe.log}"
PREFIX_GLOB="${PREFIX_GLOB:-p87_industry_prior_moe_all_a_*_supergroup_prior_weak_inverse_sqrt_entropy_floor0p35_*}"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P90 entropy-guarded weak-prior MoE running: yes pid=${PID}"
    ps -o pid,ppid,etime,pcpu,pmem,rss,stat,cmd -p "${PID}" || true
  else
    echo "P90 entropy-guarded weak-prior MoE running: no stale_pid=${PID}"
  fi
else
  echo "P90 entropy-guarded weak-prior MoE running: no pid file"
fi

echo
echo "P90 train/wait processes:"
pgrep -af "p87_industry_prior_moe_all_a_.*entropy_floor0p35|p90_entropy_guarded_weak_prior_moe|launch_p90_entropy_guarded" || true

echo
echo "Latest P90 summaries:"
find results/metrics -maxdepth 1 -type f -name "${PREFIX_GLOB}_rankic_summary.csv" -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -n 10 || true

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n "${TAIL_LINES:-40}" "${LOG}"
else
  echo "no log yet: ${LOG}"
fi
