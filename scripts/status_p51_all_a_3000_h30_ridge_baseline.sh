#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PREFIX="${PREFIX:-p51_compare_ridge_all_a_3000_h30_seed7}"
echo "--- P51 all-A 3000 h30 Ridge baseline status $(date)"
echo "--- memory"
free -h || true

echo "--- PID"
pgrep -af "evaluate_p30_all_a_scale_effect.py.*${PREFIX}" || echo "not running"

echo "--- latest log"
LATEST_LOG="$(ls -t results/logs/${PREFIX}_*.log 2>/dev/null | head -1 || true)"
if [[ -n "${LATEST_LOG}" ]]; then
  echo "${LATEST_LOG}"
  tail -n 50 "${LATEST_LOG}"
else
  echo "no log found"
fi

echo "--- metrics"
ls -lh "results/metrics/${PREFIX}_summary.csv" \
  "results/metrics/${PREFIX}_rankic_by_date.csv" \
  "results/metrics/${PREFIX}_portfolio_by_date.csv" \
  "results/metrics/${PREFIX}_report.md" 2>/dev/null || true

if [[ -f "results/metrics/${PREFIX}_summary.csv" ]]; then
  .venv-p30/bin/python - <<PY
import pandas as pd
summary = pd.read_csv("results/metrics/${PREFIX}_summary.csv")
print(summary[summary["score"].eq("kline_ridge")].to_string(index=False))
PY
fi
