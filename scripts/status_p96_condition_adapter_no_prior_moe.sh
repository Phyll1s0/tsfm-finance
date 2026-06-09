#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${PID_FILE:-results/logs/p96_condition_adapter_no_prior_moe.pid}"
LOG="${LOG:-results/logs/p96_condition_adapter_no_prior_moe.log}"
TAIL_LINES="${TAIL_LINES:-50}"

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

echo "P96 condition-adapter no-prior MoE"
if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "launcher running: yes pid=${PID}"
    ps -o pid,ppid,etime,pcpu,pmem,rss,stat,cmd -p "${PID}" || true
  else
    echo "launcher running: no stale_pid=${PID}"
  fi
else
  echo "launcher running: no pid file"
fi

echo
echo "Matched train/wait processes:"
pgrep -af "p96_condition_adapter|p96_condition_adapter_h32_s0p10_no_prior|train_p51_financial_patch_transformer.py.*p96_condition_adapter" || true

echo
print_gpu_status

echo
echo "Completed P96 summaries:"
find results/metrics -maxdepth 1 -type f -name '*p96_condition_adapter_h32_s0p10_no_prior*_rankic_summary.csv' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -n 12 || true

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n "${TAIL_LINES}" "${LOG}"
else
  echo "no log yet: ${LOG}"
fi
