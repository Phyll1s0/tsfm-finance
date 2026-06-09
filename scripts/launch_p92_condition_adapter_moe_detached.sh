#!/usr/bin/env bash
set -euo pipefail

# P92 upgrades the industry-aware Transformer-MoE from "industry only affects
# the gate" to "industry also provides a small residual adapter on the hidden
# representation". It queues after P91 so all P87-P92 runs stay comparable.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

LOG="${LOG:-results/logs/p92_condition_adapter_moe.log}"
PID_FILE="${PID_FILE:-results/logs/p92_condition_adapter_moe.pid}"
SEEDS="${SEEDS:-7 42}"
SCALES="${SCALES:-300}"
EPOCHS="${EPOCHS:-3}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"

mkdir -p results/logs results/metrics results/models

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p92-condition-adapter-moe] already running pid=${PID}"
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
    echo "[p92-condition-adapter-moe] waiting for ${pid_file} pid=${wait_pid} $(date -Is)"
    sleep "${WAIT_SECONDS}"
    wait_pid="$(cat "${pid_file}" || true)"
  done
}

(
  export PYTHONUNBUFFERED=1
  echo "[p92-condition-adapter-moe] started $(date -Is)"
  wait_pid_file results/logs/p90_entropy_guarded_weak_prior_moe.pid
  wait_pid_file results/logs/p91_route_prior_strength_sweep.pid

  LOG="${LOG%.log}_run.log" \
    PID_FILE="results/logs/p92_condition_adapter_moe_run.pid" \
    WAIT_FOR_P86=0 \
    WAIT_FOR_EXTRA_PID_FILES="" \
    SCALES="${SCALES}" \
    SEEDS="${SEEDS}" \
    EPOCHS="${EPOCHS}" \
    ROUTE_PRIOR_WEIGHT="${ROUTE_PRIOR_WEIGHT:-0.002}" \
    ROUTE_PRIOR_BALANCE="${ROUTE_PRIOR_BALANCE:-inverse_sqrt}" \
    GATE_ENTROPY_FLOOR="${GATE_ENTROPY_FLOOR:-0}" \
    GATE_ENTROPY_FLOOR_WEIGHT="${GATE_ENTROPY_FLOOR_WEIGHT:-0}" \
    CONDITION_COLUMNS="${CONDITION_COLUMNS:-industry_supergroup}" \
    CONDITION_ADAPTER_HIDDEN="${CONDITION_ADAPTER_HIDDEN:-32}" \
    CONDITION_ADAPTER_SCALE="${CONDITION_ADAPTER_SCALE:-0.10}" \
    VARIANT_TAG="${VARIANT_TAG:-p92_supergroup_condition_adapter_h32_s0p10_prior0p002_inverse_sqrt}" \
    bash scripts/launch_p87_industry_prior_moe_detached.sh

  wait_pid_file results/logs/p92_condition_adapter_moe_run.pid

  echo "[p92-condition-adapter-moe] rebuild report $(date -Is)"
  "${PYTHON:-.venv-p84-cu126/bin/python}" scripts/build_p87_industry_prior_moe_report.py || true
  echo "[p92-condition-adapter-moe] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p92-condition-adapter-moe] pid=${PID}"
