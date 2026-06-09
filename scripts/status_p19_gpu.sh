#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-pilot}"
if [[ "${MODE}" != "smoke" && "${MODE}" != "pilot" && "${MODE}" != "full" ]]; then
  echo "MODE must be smoke, pilot, or full, got: ${MODE}" >&2
  exit 2
fi

PID_PATH="results/pids/p19_gpu_${MODE}.pid"
export PATH="/usr/lib/wsl/lib:${PATH}"

echo "--- P19 ${MODE} status $(date)"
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
find results/metrics -maxdepth 1 -type f -name "p19_timesfm_path_tsmixer_personal_watchlist_etf_${MODE}_*_summary.csv" | wc -l | awk '{print "summary_count=" $1}'
find results/metrics -maxdepth 1 -type f -name "p19_timesfm_path_tsmixer_personal_watchlist_etf_${MODE}_*_rankic_summary.csv" | wc -l | awk '{print "rankic_summary_count=" $1}'
find results/models -maxdepth 1 -type f -name "p19_timesfm_path_tsmixer_personal_watchlist_etf_${MODE}_*.pt" | wc -l | awk '{print "model_count=" $1}'

echo
echo "--- latest log"
LATEST_LOG="$(ls -t results/logs/p19_gpu_${MODE}_*.log 2>/dev/null | head -1 || true)"
if [[ -n "${LATEST_LOG}" ]]; then
  echo "log=${LATEST_LOG}"
  tail -80 "${LATEST_LOG}"
else
  echo "no P19 ${MODE} log found"
fi
