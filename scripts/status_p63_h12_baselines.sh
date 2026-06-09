#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

RIDGE_PREFIX="${RIDGE_PREFIX:-p63_all_a_300_h12_kline_ridge}"
TSFM_PREFIX="${TSFM_PREFIX:-p63_all_a_300_h12_tsfm_baselines}"

echo "== P63 h12 baseline status =="

for PREFIX in "${RIDGE_PREFIX}" "${TSFM_PREFIX}"; do
  LOG="results/logs/${PREFIX}.log"
  PID_FILE="results/logs/${PREFIX}.pid"
  echo
  echo "-- ${PREFIX} --"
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
  if [[ -f "${LOG}" ]]; then
    echo "log=${LOG}"
    tail -n 40 "${LOG}"
  else
    echo "log=missing"
  fi
done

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
  data/processed/p63_all_a_300_features_h12.csv \
  data/processed/p63_all_a_300_features_h12_summary.csv \
  results/metrics/p63_all_a_300_h12_kline_ridge_summary.csv \
  results/metrics/p63_all_a_300_h12_kline_ridge_rankic_by_date.csv \
  results/metrics/p63_all_a_300_h12_kline_ridge_directions.csv \
  results/metrics/p63_dlinear_all_a_300_h12_ctx40_seed7_summary.csv \
  results/metrics/p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1_seed7_summary.csv \
  results/metrics/p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1_seed42_summary.csv \
  results/metrics/p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1_seed2026_summary.csv 2>/dev/null || true
