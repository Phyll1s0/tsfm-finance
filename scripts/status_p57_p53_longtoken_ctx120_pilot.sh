#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

CACHE_PREFIX="${CACHE_PREFIX:-p57_p53_all_a_300_longtoken_ctx120_token_cache_pilot}"
ADAPTER_PREFIX="${ADAPTER_PREFIX:-p57_p53_all_a_300_longtoken_ctx120_cached_adapter_pilot}"

echo "--- P57.5 P53 long-token context120 pilot status $(date)"

echo "--- memory"
free -h || true

echo "--- GPU"
nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader || true

echo "--- PID"
pgrep -af "p57_p53_longtoken_ctx120.*${ADAPTER_PREFIX}" || true
pgrep -af "build_p53_learned_token_cache.py.*${CACHE_PREFIX}" || true
pgrep -af "train_p53_cached_horizon_adapter.py.*${ADAPTER_PREFIX}" || true
if ! pgrep -af "p57_p53_longtoken_ctx120.*${ADAPTER_PREFIX}|build_p53_learned_token_cache.py.*${CACHE_PREFIX}|train_p53_cached_horizon_adapter.py.*${ADAPTER_PREFIX}" >/dev/null; then
  echo "not running"
fi

echo "--- latest log"
LATEST_LOG="$(ls -t results/logs/${ADAPTER_PREFIX}_*.log 2>/dev/null | head -1 || true)"
if [[ -n "${LATEST_LOG}" ]]; then
  echo "${LATEST_LOG}"
  tail -n 100 "${LATEST_LOG}"
else
  echo "no log found"
fi

echo "--- cache files"
ls -lh data/processed/p53_token_cache/${CACHE_PREFIX}_*.npz \
  data/processed/p53_token_cache/${CACHE_PREFIX}_meta.json 2>/dev/null || true

echo "--- cache metrics"
ls -lh results/metrics/${CACHE_PREFIX}_summary.csv \
  results/metrics/${CACHE_PREFIX}_report.md 2>/dev/null || true
if [[ -f "results/metrics/${CACHE_PREFIX}_summary.csv" ]]; then
  .venv-p30/bin/python - <<PY
import pandas as pd
summary = pd.read_csv("results/metrics/${CACHE_PREFIX}_summary.csv")
print(summary.to_string(index=False))
PY
fi

echo "--- adapter metrics"
ls -lh results/metrics/${ADAPTER_PREFIX}_summary.csv \
  results/metrics/${ADAPTER_PREFIX}_rankic_by_date.csv \
  results/metrics/${ADAPTER_PREFIX}_train_log.csv \
  results/metrics/${ADAPTER_PREFIX}_report.md \
  results/models/${ADAPTER_PREFIX}.pt 2>/dev/null || true

if [[ -f "results/metrics/${ADAPTER_PREFIX}_summary.csv" ]]; then
  .venv-p30/bin/python - <<PY
import pandas as pd
summary = pd.read_csv("results/metrics/${ADAPTER_PREFIX}_summary.csv")
print(summary.to_string(index=False))
PY
fi
