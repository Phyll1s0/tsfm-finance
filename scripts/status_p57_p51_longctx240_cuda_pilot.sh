#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p57_p51_all_a_300_longctx240_patch5_no_ce_cuda_pilot}"
echo "--- P57 P51 long-context CUDA pilot status $(date)"

echo "--- memory"
free -h || true

echo "--- GPU"
nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader || true

echo "--- PID"
pgrep -af "train_p51_financial_patch_transformer.py.*${PREFIX}" || echo "not running"

echo "--- latest log"
LATEST_LOG="$(ls -t results/logs/${PREFIX}_*.log 2>/dev/null | head -1 || true)"
if [[ -n "${LATEST_LOG}" ]]; then
  echo "${LATEST_LOG}"
  tail -n 60 "${LATEST_LOG}"
else
  echo "no log found"
fi

echo "--- metrics"
ls -lh results/metrics/${PREFIX}_summary.csv \
  results/metrics/${PREFIX}_rankic_by_date.csv \
  results/metrics/${PREFIX}_rankic_summary.csv \
  results/metrics/${PREFIX}_train_log.csv \
  results/metrics/${PREFIX}_report.md \
  results/models/${PREFIX}.pt 2>/dev/null || true

if [[ -f "results/metrics/${PREFIX}_summary.csv" ]]; then
  .venv-p30/bin/python - <<PY
import pandas as pd
summary = pd.read_csv("results/metrics/${PREFIX}_summary.csv")
print(summary.to_string(index=False))
rankic_path = "results/metrics/${PREFIX}_rankic_summary.csv"
rankic = pd.read_csv(rankic_path)
print(rankic.to_string(index=False))
PY
fi

