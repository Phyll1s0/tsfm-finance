#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p53_all_a_300_horizon_aware_return_tokenizer_smoke_cuda}"
echo "--- P53.9 horizon-aware return tokenizer all-A 300 smoke status $(date)"
echo "--- memory"
free -h || true

echo "--- GPU"
nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader || true

echo "--- PID"
pgrep -af "train_p53_return_aware_tokenizer.py.*${PREFIX}" || echo "not running"

echo "--- latest log"
LATEST_LOG="$(ls -t results/logs/${PREFIX}_*.log 2>/dev/null | head -1 || true)"
if [[ -n "${LATEST_LOG}" ]]; then
  echo "${LATEST_LOG}"
  tail -n 80 "${LATEST_LOG}"
else
  echo "no log found"
fi

echo "--- metrics"
ls -lh results/metrics/${PREFIX}_summary.csv \
  results/metrics/${PREFIX}_rankic_by_date.csv \
  results/metrics/${PREFIX}_token_usage.csv \
  results/metrics/${PREFIX}_train_log.csv \
  results/metrics/${PREFIX}_report.md \
  results/models/${PREFIX}.pt 2>/dev/null || true

if [[ -f "results/metrics/${PREFIX}_summary.csv" ]]; then
  .venv-p30/bin/python - <<PY
import pandas as pd
summary = pd.read_csv("results/metrics/${PREFIX}_summary.csv")
print(summary.to_string(index=False))
PY
fi
