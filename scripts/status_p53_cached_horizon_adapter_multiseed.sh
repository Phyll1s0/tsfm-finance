#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX_STEM="${PREFIX_STEM:-p53_all_a_300_cached_horizon_adapter_cuda_multiseed}"
echo "--- P53.12 cached horizon adapter multiseed status $(date)"
echo "--- memory"
free -h || true

echo "--- GPU"
nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader || true

echo "--- PID"
pgrep -af "run_p53_cached_horizon_adapter_multiseed.sh|train_p53_cached_horizon_adapter.py.*${PREFIX_STEM}" || echo "not running"

echo "--- latest log"
LATEST_LOG="$(ls -t results/logs/${PREFIX_STEM}_*.log 2>/dev/null | head -1 || true)"
if [[ -n "${LATEST_LOG}" ]]; then
  echo "${LATEST_LOG}"
  tail -n 100 "${LATEST_LOG}"
else
  echo "no log found"
fi

echo "--- completed seed summaries"
ls -lh results/metrics/${PREFIX_STEM}_seed*_summary.csv 2>/dev/null || true

echo "--- aggregate"
ls -lh results/metrics/${PREFIX_STEM}_combined_summary.csv \
  results/metrics/${PREFIX_STEM}_aggregate_summary.csv \
  results/metrics/${PREFIX_STEM}_report.md 2>/dev/null || true

if [[ -f "results/metrics/${PREFIX_STEM}_aggregate_summary.csv" ]]; then
  .venv-p30/bin/python - <<PY
import pandas as pd
path = "results/metrics/${PREFIX_STEM}_aggregate_summary.csv"
print(pd.read_csv(path).to_string(index=False))
PY
fi
