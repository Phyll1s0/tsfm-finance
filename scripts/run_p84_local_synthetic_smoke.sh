#!/usr/bin/env bash
set -euo pipefail

# Local CPU smoke test for the P84 industry-aware Transformer-MoE path.
# This is not a research metric. It only verifies that the full trainer can
# consume industry labels, run PatchTST-MoE forward/backward, emit gate weights,
# and feed the gate-audit/report scripts.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_CMD=("${PYTHON}")
else
  PYTHON_CMD=(uv run --with pandas --with numpy --with torch python)
fi
OHLCV="${OHLCV:-data/processed/p84_synthetic_ohlcv.csv}"
FEATURES="${FEATURES:-data/processed/p84_synthetic_features_h5_h20_h30.csv}"
PREFIX="${PREFIX:-p84_local_synthetic_patchtst_moe_smoke}"
INIT_ARGS=()
if [[ -n "${INIT_CHECKPOINT:-}" ]]; then
  INIT_ARGS=(--init-checkpoint "${INIT_CHECKPOINT}" --init-non-strict)
fi

"${PYTHON_CMD[@]}" scripts/build_p84_synthetic_ohlcv.py \
  --industry-labels configs/a_share_industry_labels.csv \
  --output "${OHLCV}" \
  --business-days "${BUSINESS_DAYS:-780}" \
  --industries "${INDUSTRIES:-6}" \
  --symbols-per-industry "${SYMBOLS_PER_INDUSTRY:-4}" \
  --seed "${SYNTHETIC_SEED:-84}"

FEATURE_ARGS=(--features "${FEATURES}")
if [[ ! -f "${FEATURES}" || "${REBUILD_FEATURES:-0}" == "1" ]]; then
  FEATURE_ARGS=(--features "" --ohlcv-data "${OHLCV}" --feature-output "${FEATURES}")
fi

"${PYTHON_CMD[@]}" scripts/train_p51_financial_patch_transformer.py \
  "${FEATURE_ARGS[@]}" \
  --industry-labels configs/a_share_industry_labels.csv \
  --sample-size all \
  --min-history-days 200 \
  --start-date 2020-01-01 \
  --train-end 2020-12-31 \
  --val-end 2021-12-31 \
  --horizons 5 20 30 \
  --target-transform cross_sectional_zscore \
  --context-length "${CONTEXT_LENGTH:-20}" \
  --patch-length "${PATCH_LENGTH:-5}" \
  --patch-stride "${PATCH_STRIDE:-5}" \
  --epochs "${EPOCHS:-1}" \
  --batch-size "${BATCH_SIZE:-128}" \
  --batch-mode random \
  --lr "${LR:-5e-4}" \
  --weight-decay 1e-4 \
  --d-model "${D_MODEL:-8}" \
  --num-layers "${NUM_LAYERS:-1}" \
  --num-heads "${NUM_HEADS:-2}" \
  --dropout 0.05 \
  --head-hidden "${HEAD_HIDDEN:-16}" \
  --model-family patchtst_moe \
  --moe-experts "${MOE_EXPERTS:-4}" \
  --moe-gate-temperature 1.0 \
  --moe-condition-columns industry_l1 board_group volatility_regime liquidity_regime \
  --moe-condition-embedding-dim "${MOE_CONDITION_EMBEDDING_DIM:-4}" \
  --moe-balance-weight 0.01 \
  --direction-weight 0.01 \
  --volatility-weight 0.0 \
  --rank-weight 0.01 \
  --max-rank-assets-per-group 64 \
  --return-bins "${RETURN_BINS:-0}" \
  --ce-weight 0.0 \
  --patience 1 \
  --clip-features 8.0 \
  --device cpu \
  --seed 84 \
  --model-name p84_local_synthetic_patchtst_moe_smoke \
  --output-prefix "${PREFIX}" \
  "${INIT_ARGS[@]}"

"${PYTHON_CMD[@]}" scripts/build_p82_gate_condition_audit_report.py
"${PYTHON_CMD[@]}" scripts/build_p84_industry_moe_report.py

echo "--- P84 synthetic smoke outputs"
ls -lh "results/metrics/${PREFIX}"* "results/models/${PREFIX}.pt"
