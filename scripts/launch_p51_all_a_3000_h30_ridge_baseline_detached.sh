#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PREFIX="${PREFIX:-p51_compare_ridge_all_a_3000_h30_seed7}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics

if pgrep -af "evaluate_p30_all_a_scale_effect.py.*${PREFIX}" >/dev/null; then
  echo "P51 all-A 3000 h30 Ridge baseline already running:"
  pgrep -af "evaluate_p30_all_a_scale_effect.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup .venv-p30/bin/python scripts/evaluate_p30_all_a_scale_effect.py \
  --sample-sizes 3000 \
  --seed 7 \
  --horizons 30 \
  --start-date 2016-01-01 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --summary-output "results/metrics/${PREFIX}_summary.csv" \
  --rankic-output "results/metrics/${PREFIX}_rankic_by_date.csv" \
  --portfolio-output "results/metrics/${PREFIX}_portfolio_by_date.csv" \
  --report-output "results/metrics/${PREFIX}_report.md" \
  >"${LOG_PATH}" 2>&1 &

echo "started P51 all-A 3000 h30 Ridge baseline"
echo "pid=$!"
echo "log=${LOG_PATH}"
