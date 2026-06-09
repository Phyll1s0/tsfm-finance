#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export UV_CACHE_DIR="${PROJECT_ROOT}/.cache/uv"

UV_BASE=(uv run --with numpy --with pandas --with matplotlib --with scikit-learn)

"${UV_BASE[@]}" python scripts/run_monash_bitcoin_finlite_eval.py \
  --data data/processed/monash/bitcoin_without_missing_long.csv \
  --series-ids price \
  --context-length 512 \
  --prediction-length 30 \
  --step 365 \
  --max-windows 4 \
  --window-mode tail \
  --output-prefix monash_bitcoin_price_finlite_adaptive_h30_tail4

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
    --series-ids price \
    --model amazon/chronos-t5-tiny \
    --context-length 512 \
    --prediction-length 30 \
    --step 365 \
    --max-windows 4 \
    --window-mode tail \
    --num-samples 20 \
    --device cpu \
    --local-files-only \
    --output-prefix monash_bitcoin_price_chronos_tiny_h30_tail4

"${UV_BASE[@]}" python scripts/compare_monash_bitcoin_tsfm_results.py \
  --benchmark-name monash_bitcoin_price_h30_tail4 \
  --reference-model amazon/chronos-t5-tiny \
  --run FinLiteAdaptive=results/metrics/monash_bitcoin_price_finlite_adaptive_h30_tail4_summary.csv \
  --run ChronosTiny=results/metrics/monash_bitcoin_price_chronos_tiny_h30_tail4_summary.csv \
  --output-prefix results/metrics/monash_bitcoin_price_h30_tail4_tsfm_comparison
