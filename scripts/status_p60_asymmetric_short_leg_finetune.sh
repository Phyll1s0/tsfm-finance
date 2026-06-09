#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

SEED="${SEED:-7}"
PREFIX="${1:-p60_patchtst_asym_short_finetune_from_daterank_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_tail2_q20_lr1e4_seed${SEED}}"
LOG="results/logs/${PREFIX}.log"
PID_FILE="results/logs/${PREFIX}.pid"

echo "== P60.7 asymmetric short-leg fine-tune status =="
echo "prefix=${PREFIX}"
if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "pid=${PID} running=yes"
    ps -p "${PID}" -o pid,etime,pcpu,pmem,rss,args || true
  else
    echo "pid=${PID} running=no"
  fi
else
  echo "pid_file=missing"
fi

NVIDIA_SMI=""
if command -v nvidia-smi >/dev/null 2>&1; then
  NVIDIA_SMI="$(command -v nvidia-smi)"
elif [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  NVIDIA_SMI="/usr/lib/wsl/lib/nvidia-smi"
fi

if [[ -n "${NVIDIA_SMI}" ]]; then
  echo
  echo "== GPU =="
  "${NVIDIA_SMI}" --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits || true
fi

echo
echo "== Outputs =="
ls -lh \
  "results/metrics/${PREFIX}_summary.csv" \
  "results/metrics/${PREFIX}_rankic_by_date.csv" \
  "results/metrics/${PREFIX}_rankic_summary.csv" \
  "results/metrics/${PREFIX}_directions.csv" \
  "results/metrics/${PREFIX}_report.md" \
  "results/models/${PREFIX}.pt" 2>/dev/null || true

if [[ -f "${LOG}" ]]; then
  echo
  echo "== Log tail =="
  tail -n 80 "${LOG}"
else
  echo
  echo "log=missing"
fi
