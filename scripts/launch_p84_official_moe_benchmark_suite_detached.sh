#!/usr/bin/env bash
set -euo pipefail

# Official P84 Transformer-MoE benchmark suite.
# It runs the strict preflight, launches P84 industry-aware MoE and P83
# no-condition MoE on the same all-A feature scales/seeds, then rebuilds the
# comparison, gate audit and main-selling-point decision reports.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_wsl_cuda.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_wsl_cuda.sh
fi

PYTHON="${PYTHON:-.venv-p84/bin/python}"
VENV_DIR="$(dirname "$(dirname "${PYTHON}")")"
MODE="${MODE:-smoke}"
if [[ "${MODE}" == "full" ]]; then
  SCALES="${SCALES:-300 1000 3000}"
  SEEDS="${SEEDS:-7 42 2026}"
  EPOCHS="${EPOCHS:-4}"
else
  SCALES="${SCALES:-300 1000}"
  SEEDS="${SEEDS:-7}"
  EPOCHS="${EPOCHS:-2}"
fi
DEVICE="${DEVICE:-auto}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
RUN_P84="${RUN_P84:-1}"
RUN_P83="${RUN_P83:-1}"
RUN_P81="${RUN_P81:-0}"
RUN_P82="${RUN_P82:-0}"
LOG="results/logs/p84_official_moe_benchmark_suite.log"
PID_FILE="results/logs/p84_official_moe_benchmark_suite.pid"

mkdir -p results/logs results/metrics results/models

if [[ ! -x "${PYTHON}" ]]; then
  uv venv "${VENV_DIR}"
fi
"${PYTHON}" -c "import pandas, numpy, torch" >/dev/null 2>&1 || \
  uv pip install --python "${PYTHON}" pandas numpy torch

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[p84-suite] already running pid=${PID}"
    exit 0
  fi
fi

wait_for_pid_file() {
  local label="$1"
  local pid_file="$2"
  local status_cmd="$3"
  local start_epoch now_epoch elapsed pid

  if [[ ! -f "${pid_file}" ]]; then
    echo "[p84-suite] ${label}: missing pid file ${pid_file}"
    return 1
  fi
  pid="$(cat "${pid_file}")"
  start_epoch="$(date +%s)"
  while ps -p "${pid}" >/dev/null 2>&1; do
    now_epoch="$(date +%s)"
    elapsed=$((now_epoch - start_epoch))
    if (( elapsed > MAX_WAIT_SECONDS )); then
      echo "[p84-suite] ${label}: timeout elapsed=${elapsed}s pid=${pid}"
      return 3
    fi
    echo "[p84-suite] ${label}: running pid=${pid} elapsed=${elapsed}s $(date -Is)"
    bash -lc "${status_cmd}" | sed -n '1,80p' || true
    sleep "${POLL_SECONDS}"
  done
  echo "[p84-suite] ${label}: finished/stopped pid=${pid} $(date -Is)"
  bash -lc "${status_cmd}" | sed -n '1,120p' || true
}

rebuild_reports() {
  echo "[p84-suite] rebuild reports $(date -Is)"
  "${PYTHON}" scripts/build_p81_transformer_moe_comparison_report.py || true
  "${PYTHON}" scripts/build_p82_gate_condition_audit_report.py || true
  "${PYTHON}" scripts/build_p84_main_selling_point_decision.py || true
  "${PYTHON}" scripts/build_p84_industry_moe_report.py || true
  "${PYTHON}" scripts/build_p84_goal_completion_audit.py || true
  "${PYTHON}" scripts/build_p84_teacher_demo.py || true
}

echo "[p84-suite] log=${LOG} mode=${MODE} scales=${SCALES} seeds=${SEEDS} epochs=${EPOCHS}"
(
  set -euo pipefail
  export PYTHONUNBUFFERED=1
  export SCALES SEEDS EPOCHS DEVICE
  echo "[p84-suite] started $(date -Is)"
  echo "[p84-suite] mode=${MODE} scales=${SCALES} seeds=${SEEDS} epochs=${EPOCHS} device=${DEVICE}"

  echo "[p84-suite] preflight $(date -Is)"
  "${PYTHON}" scripts/preflight_p84_industry_transformer_moe.py --scales ${SCALES} --seeds ${SEEDS}
  if ! grep -q "Overall: PASS" results/metrics/p84_preflight_report.md; then
    echo "[p84-suite] preflight did not PASS; aborting"
    sed -n '1,160p' results/metrics/p84_preflight_report.md || true
    exit 4
  fi

  if [[ "${RUN_P84}" == "1" ]]; then
    echo "[p84-suite] launch P84 industry-aware MoE $(date -Is)"
    RUN_INIT_AUDIT="${RUN_INIT_AUDIT:-1}" DEVICE="${DEVICE}" bash scripts/launch_p84_industry_transformer_moe_detached.sh
    wait_for_pid_file "P84 industry-aware MoE" "results/logs/p84_industry_transformer_moe.pid" "bash scripts/status_p84_industry_transformer_moe.sh"
  fi

  if [[ "${RUN_P83}" == "1" ]]; then
    echo "[p84-suite] launch P83 no-condition P60-init MoE $(date -Is)"
    DEVICE="${DEVICE}" bash scripts/launch_p83_patchtst_moe_from_p60_detached.sh
    wait_for_pid_file "P83 no-condition MoE" "results/logs/p83_patchtst_moe_from_p60.pid" "bash scripts/status_p83_patchtst_moe_from_p60.sh"
  fi

  if [[ "${RUN_P81}" == "1" ]]; then
    echo "[p84-suite] launch P81 plain Transformer-MoE $(date -Is)"
    DEVICE="${DEVICE}" bash scripts/launch_p81_patchtst_moe_scale_detached.sh
    wait_for_pid_file "P81 plain MoE" "results/logs/p81_patchtst_moe_scale.pid" "bash scripts/status_p81_patchtst_moe_scale.sh"
  fi

  if [[ "${RUN_P82}" == "1" ]]; then
    echo "[p84-suite] launch P82 multi-scale conditioned MoE $(date -Is)"
    DEVICE="${DEVICE}" bash scripts/launch_p82_multiscale_conditioned_moe_detached.sh
    wait_for_pid_file "P82 multi-scale conditioned MoE" "results/logs/p82_multiscale_conditioned_moe.pid" "bash scripts/status_p82_multiscale_conditioned_moe.sh"
  fi

  rebuild_reports
  echo "[p84-suite] final decision"
  sed -n '1,120p' results/metrics/p84_main_selling_point_decision_report.md || true
  echo "[p84-suite] finished $(date -Is)"
) >"${LOG}" 2>&1 &

PID="$!"
echo "${PID}" > "${PID_FILE}"
echo "[p84-suite] pid=${PID} log=${LOG}"
