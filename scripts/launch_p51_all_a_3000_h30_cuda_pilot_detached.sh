#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p51_all_a_3000_h30_patch_transformer_cuda_pilot}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models data/processed

if pgrep -af "train_p51_financial_patch_transformer.py.*${PREFIX}" >/dev/null; then
  echo "P51 all-A 3000 h30 CUDA pilot already running:"
  pgrep -af "train_p51_financial_patch_transformer.py.*${PREFIX}"
  exit 0
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/train_p51_financial_patch_transformer.py \
  --features "" \
  --ohlcv-data data/processed/baostock_all_a_daily_ohlcv.csv \
  --feature-output data/processed/p51_all_a_3000_features_h30.csv \
  --sample-size 3000 \
  --min-history-days 720 \
  --start-date 2016-01-01 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --horizons 30 \
  --context-length 60 \
  --patch-length 5 \
  --patch-stride 5 \
  --epochs 8 \
  --batch-size 512 \
  --batch-mode date \
  --date-batch-count 1 \
  --d-model 64 \
  --num-layers 2 \
  --num-heads 4 \
  --head-hidden 64 \
  --return-bins 16 \
  --rank-weight 0.03 \
  --ce-weight 0.02 \
  --direction-weight 0.03 \
  --volatility-weight 0.01 \
  --patience 4 \
  --output-prefix "${PREFIX}" \
  --device cuda \
  --amp \
  >"${LOG_PATH}" 2>&1 &

echo "started P51 all-A 3000 h30 CUDA pilot"
echo "pid=$!"
echo "log=${LOG_PATH}"
