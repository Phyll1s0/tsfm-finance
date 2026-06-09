#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
source scripts/env_wsl_cuda.sh

PREFIX="${PREFIX:-p57_p51_all_a_300_longctx240_patch5_no_ce_cuda_pilot}"
LOG_DIR="results/logs"
mkdir -p "${LOG_DIR}" results/metrics results/models

if pgrep -af "train_p51_financial_patch_transformer.py.*${PREFIX}" >/dev/null; then
  echo "P57 P51 long-context pilot already running:"
  pgrep -af "train_p51_financial_patch_transformer.py.*${PREFIX}"
  exit 0
fi

FEATURES="data/processed/p51_all_a_300_features_h5_h20_h30.csv"
if [[ ! -f "${FEATURES}" ]]; then
  echo "missing features: ${FEATURES}" >&2
  echo "Run or sync P51 all-A 300 feature build first." >&2
  exit 1
fi

LOG_PATH="${LOG_DIR}/${PREFIX}_$(date +%Y%m%d_%H%M%S).log"
nohup env PYTHONUNBUFFERED=1 .venv-p30/bin/python scripts/train_p51_financial_patch_transformer.py \
  --features "${FEATURES}" \
  --horizons 5 20 30 \
  --context-length 240 \
  --patch-length 5 \
  --patch-stride 5 \
  --epochs 6 \
  --batch-size 384 \
  --batch-mode date \
  --date-batch-count 1 \
  --d-model 128 \
  --num-layers 4 \
  --num-heads 4 \
  --head-hidden 128 \
  --return-bins 16 \
  --rank-weight 0.03 \
  --ce-weight 0.0 \
  --direction-weight 0.03 \
  --volatility-weight 0.01 \
  --patience 3 \
  --output-prefix "${PREFIX}" \
  --device cuda \
  --amp \
  >"${LOG_PATH}" 2>&1 &

echo "started P57 P51 long-context CUDA pilot"
echo "pid=$!"
echo "prefix=${PREFIX}"
echo "log=${LOG_PATH}"

