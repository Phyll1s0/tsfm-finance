#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export UV_CACHE_DIR="${PROJECT_ROOT}/.cache/uv"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_HUB_CACHE="${PROJECT_ROOT}/.cache/huggingface/transformers"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p logs

UV_BASE=(uv run --with numpy --with pandas --with matplotlib --with scikit-learn)

uv run \
  --with numpy \
  --with pandas \
  --with matplotlib \
  --with torch \
  --with transformers \
  --with accelerate \
  --with chronos-forecasting \
  python scripts/run_monash_bitcoin_chronos_eval.py \
    --data data/processed/monash/bitcoin_without_missing_long.csv \
    --model amazon/chronos-t5-small \
    --context-length 512 \
    --prediction-length 30 \
    --step 365 \
    --max-windows 4 \
    --window-mode tail \
    --num-samples 100 \
    --device cpu \
    --output-prefix monash_bitcoin_chronos_small_h30_tail4

uv run \
  --with timesfm \
  --with torch \
  --with numpy \
  --with pandas \
  --with matplotlib \
  --with scikit-learn \
  python scripts/run_monash_bitcoin_timesfm_eval.py \
    --data data/processed/monash/bitcoin_without_missing_long.csv \
    --model google/timesfm-1.0-200m-pytorch \
    --context-length 512 \
    --prediction-length 30 \
    --step 365 \
    --max-windows 4 \
    --window-mode tail \
    --backend cpu \
    --output-prefix monash_bitcoin_timesfm_1p0_200m_h30_tail4

"${UV_BASE[@]}" python scripts/compare_monash_bitcoin_tsfm_results.py \
  --benchmark-name monash_bitcoin_all18_h30_tail4 \
  --reference-model amazon/chronos-t5-small \
  --run ChronosSmall=results/metrics/monash_bitcoin_chronos_small_h30_tail4_summary.csv \
  --run TimesFM1p0=results/metrics/monash_bitcoin_timesfm_1p0_200m_h30_tail4_summary.csv \
  --run FinLiteAdaptive=results/metrics/monash_bitcoin_finlite_adaptive_h30_tail2_summary.csv \
  --output-prefix results/metrics/monash_bitcoin_all18_h30_tail4_tsfm_comparison

