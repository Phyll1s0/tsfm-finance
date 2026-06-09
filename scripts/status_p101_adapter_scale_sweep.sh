#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${PID_FILE:-results/logs/p101_adapter_scale_sweep.pid}"
LOG="${LOG:-results/logs/p101_adapter_scale_sweep.log}"
TAIL_LINES="${TAIL_LINES:-80}"

echo "P101 no-prior adapter-scale sweep"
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
echo "Matched processes:"
pgrep -af "p101_condition_adapter_scale|p101_adapter_scale_sweep|train_p51_financial_patch_transformer.py.*p101_condition_adapter_scale" || true

echo
echo "GPU status:"
NVS="$(command -v nvidia-smi || true)"
if [[ -z "${NVS}" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  NVS="/usr/lib/wsl/lib/nvidia-smi"
fi
if [[ -n "${NVS}" ]]; then
  "${NVS}" --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits || true
else
  echo "nvidia-smi not found"
fi

echo
echo "Completed P101 summaries:"
find results/metrics -maxdepth 1 -type f -name '*p101_condition_adapter_scale*_rankic_summary.csv' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -n 20 || true

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n "${TAIL_LINES}" "${LOG}"
else
  echo "no log yet: ${LOG}"
fi
