#!/usr/bin/env bash
set -euo pipefail

PID_PATH="results/pids/p18_gpu_full.pid"
export PATH="/usr/lib/wsl/lib:${PATH}"

echo "--- P18 full status $(date)"
if [[ -f "${PID_PATH}" ]]; then
  PID="$(cat "${PID_PATH}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "process: running pid=${PID}"
  else
    echo "process: not running last_pid=${PID}"
  fi
else
  echo "process: no pid file"
fi

echo
echo "--- GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.total --format=csv,noheader || true
else
  echo "nvidia-smi not found"
fi

echo
echo "--- result counts"
find results/metrics -maxdepth 1 -type f -name 'p18_probabilistic_theme_tsmixer_personal_watchlist_etf_full_*_summary.csv' | wc -l | awk '{print "summary_count=" $1}'
find results/metrics -maxdepth 1 -type f -name 'p18_probabilistic_theme_tsmixer_personal_watchlist_etf_full_*_rankic_summary.csv' | wc -l | awk '{print "rankic_summary_count=" $1}'
find results/models -maxdepth 1 -type f -name 'p18_probabilistic_theme_tsmixer_personal_watchlist_etf_full_*.pt' | wc -l | awk '{print "model_count=" $1}'

echo
echo "--- latest log"
LATEST_LOG="$(ls -t results/logs/p18_gpu_full_*.log 2>/dev/null | head -1 || true)"
if [[ -n "${LATEST_LOG}" ]]; then
  echo "log=${LATEST_LOG}"
  tail -60 "${LATEST_LOG}"
else
  echo "no P18 full log found"
fi
