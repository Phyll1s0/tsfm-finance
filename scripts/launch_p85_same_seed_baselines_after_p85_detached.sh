#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p84/bin/python}"
SCALES="${SCALES:-300}"
SEEDS="${SEEDS:-42 2026}"
LOG="results/logs/p85_same_seed_baselines_after_p85.log"
PID_FILE="results/logs/p85_same_seed_baselines_after_p85.pid"

mkdir -p results/logs results/metrics results/models

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p85-baselines] already running pid=${PID}"
    exit 0
  fi
fi

wait_for_pid_file_to_stop() {
  local pid_file="$1"
  local label="$2"
  while [[ -f "${pid_file}" ]]; do
    local pid
    pid="$(cat "${pid_file}" 2>/dev/null || true)"
    if [[ -z "${pid}" ]] || ! ps -p "${pid}" >/dev/null 2>&1; then
      return 0
    fi
    echo "[p85-baselines] waiting for ${label} pid=${pid} $(date -Is)"
    sleep "${POLL_SECONDS:-60}"
  done
}

(
  export PYTHONUNBUFFERED=1
  export PYTHON="${PYTHON}"
  echo "[p85-baselines] started $(date -Is) scales=${SCALES} seeds=${SEEDS}"

  wait_for_pid_file_to_stop results/logs/p85_transformer_moe_gate_tuning.pid P85

  echo "[p85-baselines] launch P83 same-seed baseline $(date -Is)"
  SCALES="${SCALES}" SEEDS="${SEEDS}" EPOCHS="${EPOCHS:-2}" DEVICE="${DEVICE:-auto}" \
    bash scripts/launch_p83_patchtst_moe_from_p60_detached.sh
  wait_for_pid_file_to_stop results/logs/p83_patchtst_moe_from_p60.pid P83

  echo "[p85-baselines] launch P84 same-seed baseline $(date -Is)"
  SCALES="${SCALES}" SEEDS="${SEEDS}" EPOCHS="${EPOCHS:-2}" DEVICE="${DEVICE:-auto}" \
    bash scripts/launch_p84_industry_transformer_moe_detached.sh
  wait_for_pid_file_to_stop results/logs/p84_industry_transformer_moe.pid P84

  echo "[p85-baselines] rebuild reports $(date -Is)"
  "${PYTHON}" scripts/build_p85_transformer_moe_tuning_report.py || true
  "${PYTHON}" scripts/build_p82_gate_condition_audit_report.py || true
  "${PYTHON}" scripts/build_p84_industry_moe_report.py || true
  "${PYTHON}" scripts/build_p84_main_selling_point_decision.py || true
  echo "[p85-baselines] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p85-baselines] pid=${PID} log=${LOG}"
