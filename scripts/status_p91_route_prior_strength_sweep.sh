#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="${PID_FILE:-results/logs/p91_route_prior_strength_sweep.pid}"
LOG="${LOG:-results/logs/p91_route_prior_strength_sweep.log}"

print_gpu_status() {
  local nvsmi
  nvsmi="$(command -v nvidia-smi || true)"
  if [[ -z "${nvsmi}" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
    nvsmi="/usr/lib/wsl/lib/nvidia-smi"
  fi
  if [[ -z "${nvsmi}" ]]; then
    echo "GPU status: nvidia-smi not found"
    return 0
  fi
  echo "GPU status:"
  "${nvsmi}" --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits || true
}

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "P91 route-prior strength sweep running: yes pid=${PID}"
    ps -o pid,ppid,etime,%cpu,%mem,rss,stat,cmd -p "${PID}" || true
  else
    echo "P91 route-prior strength sweep running: no stale_pid=${PID}"
  fi
else
  echo "P91 route-prior strength sweep running: no pid_file"
fi

echo
echo "P91 train/wait processes:"
pgrep -af "p91_|route_prior_strength_sweep|p87_industry_prior_moe.*p91" || true

echo
print_gpu_status

echo
echo "Latest P91 summaries:"
find results/metrics -maxdepth 1 -type f -name '*p91_*_rankic_summary.csv' -print 2>/dev/null | sort | tail -20 || true

echo
echo "Log tail:"
tail -80 "${LOG}" 2>/dev/null || true

for variant_log in results/logs/p91_p91_*.log; do
  [[ -f "${variant_log}" ]] || continue
  echo
  echo "Variant log tail: ${variant_log}"
  tail -30 "${variant_log}" || true
done
