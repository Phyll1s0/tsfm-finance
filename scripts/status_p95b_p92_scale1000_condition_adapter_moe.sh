#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${PID_FILE:-results/logs/p95b_p92_scale1000_condition_adapter_moe.pid}"
LOG="${LOG:-results/logs/p95b_p92_scale1000_condition_adapter_moe.log}"
RUN_LOG="${RUN_LOG:-results/logs/p95b_p92_scale1000_condition_adapter_moe_run.log}"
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

echo "P95b P92 scale=1000 condition-adapter MoE"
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
pgrep -af "p95b_scale1000|p95b_p92_scale1000|train_p51_financial_patch_transformer.py.*p92_supergroup_condition_adapter.*1000" || true

echo
print_gpu_status

echo
echo "Completed P95b summaries:"
find results/metrics -maxdepth 1 -type f -name '*p92_supergroup_condition_adapter*h5_h20_h30*scale1000*_rankic_summary.csv' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -n 12 || true
find results/metrics -maxdepth 1 -type f -name '*p92_supergroup_condition_adapter*p95b_scale1000*_rankic_summary.csv' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -n 12 || true

echo
echo "Outer log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n "${TAIL_LINES}" "${LOG}"
else
  echo "no log yet: ${LOG}"
fi

echo
echo "Run log tail:"
if [[ -f "${RUN_LOG}" ]]; then
  tail -n "${TAIL_LINES}" "${RUN_LOG}"
else
  echo "no run log yet: ${RUN_LOG}"
fi
