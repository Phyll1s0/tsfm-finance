#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

CACHE_PREFIX="${CACHE_PREFIX:-p53_all_a_300_official_kronos_token_cache}"
ADAPTER_PREFIX="${ADAPTER_PREFIX:-p53_all_a_300_official_kronos_cached_horizon_adapter_cuda}"

echo "--- P53.5 official Kronos tokenizer adaptation status $(date)"
echo "--- GPU"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader || true
echo "--- running processes"
pgrep -af "build_p53_official_kronos_token_cache.py.*${CACHE_PREFIX}" || echo "cache not running"
pgrep -af "train_p53_cached_horizon_adapter.py.*${ADAPTER_PREFIX}" || echo "adapter not running"
echo "--- cache metrics"
ls -lh "results/metrics/${CACHE_PREFIX}"* 2>/dev/null || true
if [[ -f "results/metrics/${CACHE_PREFIX}_summary.csv" ]]; then
  cat "results/metrics/${CACHE_PREFIX}_summary.csv"
fi
echo "--- adapter metrics"
ls -lh "results/metrics/${ADAPTER_PREFIX}"* 2>/dev/null || true
if [[ -f "results/metrics/${ADAPTER_PREFIX}_summary.csv" ]]; then
  cat "results/metrics/${ADAPTER_PREFIX}_summary.csv"
fi
echo "--- latest logs"
find results/logs -maxdepth 1 -type f \( -name "${CACHE_PREFIX}_*.log" -o -name "${ADAPTER_PREFIX}_*.log" \) -print0 2>/dev/null \
  | xargs -0 ls -t 2>/dev/null \
  | head -3 \
  | while read -r log; do
  echo "### ${log}"
  tail -n 20 "${log}"
done
