#!/usr/bin/env bash
set -euo pipefail

# P94 confirms the P92 condition-to-hidden adapter branch with seed2026.
# It waits for P92 and P93 so the laptop GPU is not shared across runs.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

LOG="${LOG:-results/logs/p94_condition_adapter_seed2026_confirm.log}"
PID_FILE="${PID_FILE:-results/logs/p94_condition_adapter_seed2026_confirm.pid}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"

mkdir -p results/logs results/metrics results/models

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p94-condition-adapter-confirm] already running pid=${PID}"
    exit 0
  fi
fi

wait_pid_file() {
  local pid_file="$1"
  if [[ ! -f "${pid_file}" ]]; then
    return 0
  fi
  local wait_pid
  wait_pid="$(cat "${pid_file}" || true)"
  while [[ -n "${wait_pid}" ]] && ps -p "${wait_pid}" >/dev/null 2>&1; do
    echo "[p94-condition-adapter-confirm] waiting for ${pid_file} pid=${wait_pid} $(date -Is)"
    sleep "${WAIT_SECONDS}"
    wait_pid="$(cat "${pid_file}" || true)"
  done
}

(
  export PYTHONUNBUFFERED=1
  echo "[p94-condition-adapter-confirm] started $(date -Is)"
  wait_pid_file results/logs/p92_condition_adapter_moe.pid
  wait_pid_file results/logs/p93_prior0p002_seed2026_confirm.pid

  LOG="results/logs/p94_condition_adapter_seed2026_confirm_run.log" \
    PID_FILE="results/logs/p94_condition_adapter_seed2026_confirm_run.pid" \
    WAIT_FOR_P86=0 \
    WAIT_FOR_EXTRA_PID_FILES="" \
    SCALES="${SCALES:-300}" \
    SEEDS="${SEEDS:-2026}" \
    EPOCHS="${EPOCHS:-3}" \
    ROUTE_PRIOR_WEIGHT="${ROUTE_PRIOR_WEIGHT:-0.002}" \
    ROUTE_PRIOR_BALANCE="${ROUTE_PRIOR_BALANCE:-inverse_sqrt}" \
    GATE_ENTROPY_FLOOR="${GATE_ENTROPY_FLOOR:-0}" \
    GATE_ENTROPY_FLOOR_WEIGHT="${GATE_ENTROPY_FLOOR_WEIGHT:-0}" \
    CONDITION_COLUMNS="${CONDITION_COLUMNS:-industry_supergroup}" \
    CONDITION_ADAPTER_HIDDEN="${CONDITION_ADAPTER_HIDDEN:-32}" \
    CONDITION_ADAPTER_SCALE="${CONDITION_ADAPTER_SCALE:-0.10}" \
    VARIANT_TAG="${VARIANT_TAG:-p92_supergroup_condition_adapter_h32_s0p10_prior0p002_inverse_sqrt_p94_seed2026_confirm}" \
    bash scripts/launch_p87_industry_prior_moe_detached.sh

  wait_pid_file results/logs/p94_condition_adapter_seed2026_confirm_run.pid

  echo "[p94-condition-adapter-confirm] rebuild report $(date -Is)"
  "${PYTHON:-.venv-p84-cu126/bin/python}" scripts/build_p87_industry_prior_moe_report.py || true
  echo "[p94-condition-adapter-confirm] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p94-condition-adapter-confirm] pid=${PID}"
