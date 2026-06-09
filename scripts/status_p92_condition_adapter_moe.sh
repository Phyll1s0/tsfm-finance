#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${PID_FILE:-results/logs/p92_condition_adapter_moe.pid}"
LOG="${LOG:-results/logs/p92_condition_adapter_moe.log}"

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
    echo "P92 condition-adapter MoE running: yes pid=${PID}"
    ps -o pid,ppid,etime,pcpu,pmem,rss,stat,cmd -p "${PID}" || true
  else
    echo "P92 condition-adapter MoE running: no stale_pid=${PID}"
  fi
else
  echo "P92 condition-adapter MoE running: no pid file"
fi

echo
echo "P92 train/wait processes:"
pgrep -af "p92_condition_adapter|p92_supergroup_condition_adapter|train_p51_financial_patch_transformer.py.*p92_supergroup_condition_adapter" || true

echo
print_gpu_status

echo
echo "Latest P92 summaries:"
find results/metrics -maxdepth 1 -type f -name '*p92_supergroup_condition_adapter*_rankic_summary.csv' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -n 10 || true

echo
echo "Main log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n "${TAIL_LINES:-40}" "${LOG}"
else
  echo "no log yet: ${LOG}"
fi

RUN_LOG="${LOG%.log}_run.log"
echo
echo "Run log tail:"
if [[ -f "${RUN_LOG}" ]]; then
  tail -n "${TAIL_LINES:-40}" "${RUN_LOG}"
else
  echo "no run log yet: ${RUN_LOG}"
fi
