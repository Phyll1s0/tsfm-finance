#!/usr/bin/env bash
set -euo pipefail

# P91 queues after P89/P90 and audits why P89 is seed-unstable:
#   1) route-prior weight may still be too high;
#   2) inverse_sqrt class weights may perturb weaker seeds.
# It reuses the P87/P89 Transformer-MoE training entry, so the architecture and
# benchmark stay identical while only the route-prior regularization changes.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

LOG="${LOG:-results/logs/p91_route_prior_strength_sweep.log}"
PID_FILE="${PID_FILE:-results/logs/p91_route_prior_strength_sweep.pid}"
SEEDS="${SEEDS:-7 42}"
SCALES="${SCALES:-300}"
EPOCHS="${EPOCHS:-3}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"

mkdir -p results/logs results/metrics results/models

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if [[ -n "${PID}" ]] && ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p91-route-prior-sweep] already running pid=${PID}"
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
    echo "[p91-route-prior-sweep] waiting for ${pid_file} pid=${wait_pid} $(date -Is)"
    sleep "${WAIT_SECONDS}"
    wait_pid="$(cat "${pid_file}" || true)"
  done
}

run_variant() {
  local tag="$1"
  local prior_weight="$2"
  local prior_balance="$3"
  local entropy_floor="$4"
  local entropy_weight="$5"
  local variant_log="results/logs/p91_${tag}.log"
  local variant_pid="results/logs/p91_${tag}.pid"

  echo "[p91-route-prior-sweep] launch tag=${tag} prior=${prior_weight} balance=${prior_balance} entropy_floor=${entropy_floor} entropy_weight=${entropy_weight} seeds=${SEEDS} $(date -Is)"
  LOG="${variant_log}" \
    PID_FILE="${variant_pid}" \
    WAIT_FOR_P86=0 \
    WAIT_FOR_EXTRA_PID_FILES="" \
    SCALES="${SCALES}" \
    SEEDS="${SEEDS}" \
    EPOCHS="${EPOCHS}" \
    ROUTE_PRIOR_WEIGHT="${prior_weight}" \
    ROUTE_PRIOR_BALANCE="${prior_balance}" \
    GATE_ENTROPY_FLOOR="${entropy_floor}" \
    GATE_ENTROPY_FLOOR_WEIGHT="${entropy_weight}" \
    VARIANT_TAG="${tag}" \
    bash scripts/launch_p87_industry_prior_moe_detached.sh

  wait_pid_file "${variant_pid}"
}

(
  export PYTHONUNBUFFERED=1
  echo "[p91-route-prior-sweep] started $(date -Is)"
  wait_pid_file results/logs/p89_weak_balanced_industry_prior_moe.pid
  wait_pid_file results/logs/p90_entropy_guarded_weak_prior_moe.pid

  run_variant "p91_prior0p002_inverse_sqrt" "0.002" "inverse_sqrt" "0" "0"
  run_variant "p91_prior0p001_inverse_sqrt" "0.001" "inverse_sqrt" "0" "0"
  run_variant "p91_prior0p005_no_balance" "0.005" "none" "0" "0"

  echo "[p91-route-prior-sweep] rebuild report $(date -Is)"
  "${PYTHON:-.venv-p84-cu126/bin/python}" scripts/build_p87_industry_prior_moe_report.py || true
  echo "[p91-route-prior-sweep] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" >"${PID_FILE}"
echo "[p91-route-prior-sweep] pid=${PID}"
