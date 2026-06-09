#!/usr/bin/env bash
set -euo pipefail

# Show P16 full GPU sweep status on the SSH machine.
# Run from project root:
#   bash scripts/status_p16_gpu_full.sh

export PATH="/usr/lib/wsl/lib:${PATH}"

PID_FILE="results/pids/p16_gpu_full.pid"
LOG_POINTER="results/pids/p16_gpu_full.log"
TAIL_LINES="${TAIL_LINES:-80}"

echo "--- P16 full status $(date)"
if [[ -s "${PID_FILE}" ]]; then
  pid="$(cat "${PID_FILE}")"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    echo "process: running pid=${pid}"
  else
    echo "process: not running (stale pid=${pid})"
  fi
else
  echo "process: no pid file"
fi

echo
echo "--- NVIDIA SMI"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "nvidia-smi not found"
fi

echo
echo "--- completed summaries"
find results/metrics -maxdepth 1 -type f -name 'p16_theme_conditioned_tsmixer_personal_watchlist_etf_full_*_summary.csv' ! -name '*_rankic_summary.csv' | wc -l | awk '{print "summary_count=" $1}'
find results/metrics -maxdepth 1 -type f -name 'p16_theme_conditioned_tsmixer_personal_watchlist_etf_full_*_rankic_summary.csv' | wc -l | awk '{print "rankic_summary_count=" $1}'

echo
echo "--- latest train logs"
find results/metrics -maxdepth 1 -type f -name 'p16_theme_conditioned_tsmixer_personal_watchlist_etf_full_*_train_log.csv' -print | sort | tail -n 8

echo
echo "--- sweep log tail"
if [[ -s "${LOG_POINTER}" ]]; then
  log_path="$(cat "${LOG_POINTER}")"
  echo "log=${log_path}"
  if [[ -f "${log_path}" ]]; then
    tail -n "${TAIL_LINES}" "${log_path}"
  else
    echo "log file not found"
  fi
else
  echo "no log pointer"
fi
