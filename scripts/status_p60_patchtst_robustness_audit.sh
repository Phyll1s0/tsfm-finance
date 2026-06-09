#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

AUDIT_PREFIX="${1:-p60_patchtst_tiny_robustness_audit}"
PREFIX_STEM="${PREFIX_STEM:-p60_patchtst_tiny_robust_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1}"
SEEDS="${SEEDS:-7 42 2026}"
LOG="results/logs/${AUDIT_PREFIX}.log"
PID_FILE="results/logs/${AUDIT_PREFIX}.pid"

echo "== P60.2c PatchTST robustness audit status =="
echo "audit_prefix=${AUDIT_PREFIX}"
echo "prefix_stem=${PREFIX_STEM}"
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
echo "== Seed outputs =="
for CURRENT_SEED in ${SEEDS}; do
  PREFIX="${PREFIX_STEM}_seed${CURRENT_SEED}"
  echo "-- seed=${CURRENT_SEED} prefix=${PREFIX}"
  ls -lh \
    "results/metrics/${PREFIX}_summary.csv" \
    "results/metrics/${PREFIX}_rankic_by_date.csv" \
    "results/metrics/${PREFIX}_rankic_summary.csv" \
    "results/metrics/${PREFIX}_train_log.csv" \
    "results/metrics/${PREFIX}_report.md" \
    "results/models/${PREFIX}.pt" 2>/dev/null || true
done

echo
echo "== Audit outputs =="
ls -lh \
  "results/metrics/${AUDIT_PREFIX}_by_seed.csv" \
  "results/metrics/${AUDIT_PREFIX}_aggregate.csv" \
  "results/metrics/${AUDIT_PREFIX}_rank_mean_ensemble_rankic_by_date.csv" \
  "results/metrics/${AUDIT_PREFIX}_rank_mean_ensemble_summary.csv" \
  "results/metrics/${AUDIT_PREFIX}_report.md" 2>/dev/null || true

if [[ -f "${LOG}" ]]; then
  echo
  echo "== Log tail =="
  tail -n 80 "${LOG}"
else
  echo
  echo "log=missing"
fi
