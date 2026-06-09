#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX_STEM="${PREFIX_STEM:-p53_all_a_300_cached_horizon_adapter_cuda_multiseed}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models

if pgrep -af "run_p53_cached_horizon_adapter_multiseed.sh|train_p53_cached_horizon_adapter.py.*${PREFIX_STEM}" >/dev/null; then
  echo "P53.12 cached horizon adapter multiseed already running:"
  pgrep -af "run_p53_cached_horizon_adapter_multiseed.sh|train_p53_cached_horizon_adapter.py.*${PREFIX_STEM}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX_STEM}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 PREFIX_STEM="${PREFIX_STEM}" bash scripts/run_p53_cached_horizon_adapter_multiseed.sh \
  >"${LOG_PATH}" 2>&1 &

echo "started P53.12 cached horizon adapter multiseed"
echo "pid=$!"
echo "log=${LOG_PATH}"
