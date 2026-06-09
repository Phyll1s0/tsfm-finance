#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${PID_FILE:-results/logs/p93_prior0p002_seed2026_confirm.pid}"
LOG="${LOG:-results/logs/p93_prior0p002_seed2026_confirm.log}"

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
    echo "P93 prior=0.002 seed2026 confirm running: yes pid=${PID}"
    ps -o pid,ppid,etime,pcpu,pmem,rss,stat,cmd -p "${PID}" || true
  else
    echo "P93 prior=0.002 seed2026 confirm running: no stale_pid=${PID}"
  fi
else
  echo "P93 prior=0.002 seed2026 confirm running: no pid file"
fi

echo
echo "P93 train/wait processes:"
pgrep -af "p93_prior0p002|prior0p002_seed2026_confirm|train_p51_financial_patch_transformer.py.*p93_prior0p002" || true

echo
print_gpu_status

echo
echo "Latest P93 summaries:"
find results/metrics -maxdepth 1 -type f -name '*p93_prior0p002*_rankic_summary.csv' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -n 10 || true

echo
echo "Main log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n "${TAIL_LINES:-40}" "${LOG}"
else
  echo "no log yet: ${LOG}"
fi

RUN_LOG="results/logs/p93_prior0p002_seed2026_confirm_run.log"
echo
echo "Run log tail:"
if [[ -f "${RUN_LOG}" ]]; then
  tail -n "${TAIL_LINES:-40}" "${RUN_LOG}"
else
  echo "no run log yet: ${RUN_LOG}"
fi
