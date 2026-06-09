#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p53_all_a_300_official_kronos_token_cache}"
TOKENIZER="${TOKENIZER:-NeoQuasar/Kronos-Tokenizer-2k}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics data/processed/p53_token_cache .cache/huggingface/transformers

if pgrep -af "build_p53_official_kronos_token_cache.py.*${PREFIX}" >/dev/null; then
  echo "P53.5 official Kronos token cache already running:"
  pgrep -af "build_p53_official_kronos_token_cache.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 \
  HF_HOME="${ROOT}/.cache/huggingface" \
  HF_HUB_CACHE="${ROOT}/.cache/huggingface/transformers" \
  MPLCONFIGDIR="${ROOT}/.cache/matplotlib" \
  .venv-p30/bin/python scripts/build_p53_official_kronos_token_cache.py \
  --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
  --kronos-repo external/Kronos \
  --tokenizer "${TOKENIZER}" \
  --local-files-only \
  --sample-size 300 \
  --min-history-days 720 \
  --start-date 2016-01-01 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --context-length 60 \
  --prediction-length 30 \
  --horizons 1 5 20 30 \
  --max-train-samples 120000 \
  --max-val-samples 30000 \
  --max-test-samples 30000 \
  --batch-size 512 \
  --output-prefix "${PREFIX}" \
  --device cuda \
  >"${LOG_PATH}" 2>&1 &

echo "started P53.5 official Kronos token cache"
echo "pid=$!"
echo "log=${LOG_PATH}"
