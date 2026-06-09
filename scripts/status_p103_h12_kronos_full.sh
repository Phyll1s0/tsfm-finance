#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

echo "== P103 h12 + Kronos full benchmark status =="
date -Is

echo
echo "== P103 IC-MoE h12 process =="
H12_PID_FILE="${H12_PID_FILE:-results/logs/p103_ic_moe_patchtst_h12.pid}"
H12_LOG="${H12_LOG:-results/logs/p103_ic_moe_patchtst_h12.log}"
if [[ -f "${H12_PID_FILE}" ]]; then
  H12_PID="$(cat "${H12_PID_FILE}")"
  if [[ -n "${H12_PID}" ]] && ps -p "${H12_PID}" >/dev/null 2>&1; then
    echo "RUNNING ${H12_PID_FILE} pid=${H12_PID}"
    ps -o pid,ppid,etime,pcpu,pmem,rss,stat,cmd -p "${H12_PID}" || true
  else
    echo "STOPPED ${H12_PID_FILE} pid=${H12_PID}"
  fi
else
  echo "no h12 pid file"
fi

echo
echo "== P103 IC-MoE h12 summaries =="
find results/metrics -maxdepth 1 -name 'p103_ic_moe_patchtst_all_a_300_h12*_rankic_summary.csv' -printf '%T@ %p\n' 2>/dev/null \
  | sort -nr | head -10 | cut -d' ' -f2- | while read -r summary; do
    echo "-- ${summary}"
    cat "${summary}"
  done

echo
echo "== P103 IC-MoE h12 log tail =="
if [[ -f "${H12_LOG}" ]]; then
  tail -80 "${H12_LOG}" || true
else
  echo "no log yet: ${H12_LOG}"
fi

echo
echo "== P103 Kronos queue process =="
QUEUE_PID_FILE="${QUEUE_PID_FILE:-results/logs/p103_kronos_exact_all_a_300_queue.pid}"
QUEUE_LOG="${QUEUE_LOG:-results/logs/p103_kronos_exact_all_a_300_queue.log}"
if [[ -f "${QUEUE_PID_FILE}" ]]; then
  QUEUE_PID="$(cat "${QUEUE_PID_FILE}")"
  if [[ -n "${QUEUE_PID}" ]] && ps -p "${QUEUE_PID}" >/dev/null 2>&1; then
    echo "RUNNING ${QUEUE_PID_FILE} pid=${QUEUE_PID}"
    ps -o pid,ppid,etime,pcpu,pmem,rss,stat,cmd -p "${QUEUE_PID}" || true
  else
    echo "STOPPED ${QUEUE_PID_FILE} pid=${QUEUE_PID}"
  fi
else
  echo "no Kronos queue pid file"
fi

echo
echo "== P103 Kronos exact status =="
if [[ -f scripts/status_p103_kronos_exact_all_a_300.sh ]]; then
  bash scripts/status_p103_kronos_exact_all_a_300.sh
else
  echo "missing scripts/status_p103_kronos_exact_all_a_300.sh"
fi

echo
echo "== P103 Kronos queue log tail =="
if [[ -f "${QUEUE_LOG}" ]]; then
  tail -80 "${QUEUE_LOG}" || true
else
  echo "no queue log yet: ${QUEUE_LOG}"
fi

NVS="$(command -v nvidia-smi || true)"
if [[ -z "${NVS}" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  NVS="/usr/lib/wsl/lib/nvidia-smi"
fi
if [[ -n "${NVS}" ]]; then
  echo
  echo "== nvidia-smi =="
  "${NVS}" --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits || true
fi
