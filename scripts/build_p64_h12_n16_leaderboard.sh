#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-.venv-p30/bin/python}"
MAX_DATES="${MAX_DATES:-16}"
REFERENCE_PREFIX="${REFERENCE_PREFIX:-p60_all_a_300_kronos_base_h12_n${MAX_DATES}}"
BASELINE_PREFIX="${BASELINE_PREFIX:-p64_all_a_300_kronos_base_h12_n${MAX_DATES}_same_window_baselines}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-p64_all_a_300_h12_n${MAX_DATES}_same_window_leaderboard}"
REFERENCE_DIRECTIONS="results/metrics/${REFERENCE_PREFIX}_directions.csv"

if [[ ! -x "${PYTHON}" ]]; then
  echo "Python executable not found: ${PYTHON}" >&2
  exit 1
fi
if [[ ! -f "${REFERENCE_DIRECTIONS}" ]]; then
  echo "Reference directions not found: ${REFERENCE_DIRECTIONS}" >&2
  exit 1
fi

"${PYTHON}" scripts/build_p60_h12_same_window_baselines.py \
  --directions "${REFERENCE_DIRECTIONS}" \
  --output-prefix "${BASELINE_PREFIX}"

KRONOS_DIRECTIONS=()
for prefix in \
  "p60_all_a_300_kronos_small_h12_n${MAX_DATES}" \
  "p60_all_a_300_kronos_base_h12_n${MAX_DATES}"
do
  path="results/metrics/${prefix}_directions.csv"
  if [[ -f "${path}" ]]; then
    KRONOS_DIRECTIONS+=("${path}")
  fi
done

"${PYTHON}" scripts/build_p63_h12_same_window_leaderboard.py \
  --reference-directions "${REFERENCE_DIRECTIONS}" \
  --baseline-directions "results/metrics/${BASELINE_PREFIX}_directions.csv" \
  --kronos-directions "${KRONOS_DIRECTIONS[@]}" \
  --extra-directions \
    p63_kline_ridge_h12=results/metrics/p63_all_a_300_h12_kline_ridge_directions.csv \
    p63_dlinear_h12=results/metrics/p63_dlinear_all_a_300_h12_ctx40_seed7_directions.csv \
    p63_patchtst_tiny_seed7=results/metrics/p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1_seed7_directions.csv \
    p63_patchtst_tiny_seed42=results/metrics/p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1_seed42_directions.csv \
    p63_patchtst_tiny_seed2026=results/metrics/p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1_seed2026_directions.csv \
  --output-prefix "${OUTPUT_PREFIX}"

echo "[p64] wrote results/metrics/${OUTPUT_PREFIX}_summary.csv"
