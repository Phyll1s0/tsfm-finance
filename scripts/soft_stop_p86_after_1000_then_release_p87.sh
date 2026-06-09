#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

LOG="${LOG:-results/logs/p86_soft_stop_after_1000.log}"
PID_FILE="${PID_FILE:-results/logs/p86_transformer_moe_full.pid}"
POLL_SECONDS="${POLL_SECONDS:-60}"
EXPECTED_SEEDS="${EXPECTED_SEEDS:-7 42 2026}"

mkdir -p results/logs

count_ready_seeds() {
  local ready=0
  local seed summary model
  for seed in ${EXPECTED_SEEDS}; do
    summary="$(find results/metrics -maxdepth 1 -name "p86_transformer_moe_full_all_a_1000_*_seed${seed}_rankic_summary.csv" -print -quit 2>/dev/null || true)"
    model="$(find results/models -maxdepth 1 -name "p86_transformer_moe_full_all_a_1000_*_seed${seed}.pt" -print -quit 2>/dev/null || true)"
    if [[ -n "${summary}" && -n "${model}" ]]; then
      ready=$((ready + 1))
    fi
  done
  echo "${ready}"
}

log_line() {
  echo "[p86-soft-stop] $* $(date -Is)" | tee -a "${LOG}"
}

log_line "started expected_seeds=${EXPECTED_SEEDS} poll_seconds=${POLL_SECONDS}"

while true; do
  ready="$(count_ready_seeds)"
  total="$(wc -w <<<"${EXPECTED_SEEDS}" | tr -d ' ')"
  log_line "ready_1000_seeds=${ready}/${total}"
  if [[ "${ready}" -ge "${total}" ]]; then
    log_line "all scale=1000 seeds ready; stopping P86 launcher before scale=3000 consumes GPU"
    if [[ -f "${PID_FILE}" ]]; then
      launcher_pid="$(cat "${PID_FILE}" || true)"
      if [[ -n "${launcher_pid}" ]] && ps -p "${launcher_pid}" >/dev/null 2>&1; then
        kill -TERM "${launcher_pid}" || true
        log_line "sent TERM to launcher pid=${launcher_pid}"
      fi
    fi
    pgrep -f "train_p51_financial_patch_transformer.py .*p86_transformer_moe_full_all_a_3000" | while read -r train_pid; do
      if [[ -n "${train_pid}" ]]; then
        kill -TERM "${train_pid}" || true
        log_line "sent TERM to accidental scale=3000 train pid=${train_pid}"
      fi
    done
    log_line "finished"
    exit 0
  fi
  if [[ -f "${PID_FILE}" ]]; then
    launcher_pid="$(cat "${PID_FILE}" || true)"
    if [[ -n "${launcher_pid}" ]] && ! ps -p "${launcher_pid}" >/dev/null 2>&1; then
      log_line "P86 launcher already stopped before all expected 1000 seeds were ready"
      exit 0
    fi
  fi
  sleep "${POLL_SECONDS}"
done
