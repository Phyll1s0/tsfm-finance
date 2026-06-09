#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export UV_CACHE_DIR="${PROJECT_ROOT}/.cache/uv"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_HUB_CACHE="${PROJECT_ROOT}/.cache/huggingface/transformers"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

uv run \
  --with numpy \
  --with pandas \
  --with matplotlib \
  --with scikit-learn \
  --with torch \
  --with transformers \
  --with huggingface_hub \
  --with einops \
  --with tqdm \
  --with safetensors \
  python scripts/run_yfinance_kronos_calendar_eval.py \
    --data data/processed/yfinance_china_ai_extended_daily_ohlcv.csv \
    --symbols-file configs/stock_universes.csv \
    --universe china_ai_tech_core china_ai_tech_extended \
    --model NeoQuasar/Kronos-mini \
    --tokenizer NeoQuasar/Kronos-Tokenizer-2k \
    --target log_return \
    --context-length 40 \
    --prediction-length 12 \
    --target-start-min 2024-07-01 \
    --calendar-step 20 \
    --max-dates 8 \
    --min-assets 8 \
    --device cpu \
    --sample-count 1 \
    --local-files-only \
    --output-prefix yfinance_china_ai_kronos_mini_paper_daily_h12

uv run \
  --with numpy \
  --with pandas \
  python scripts/summarize_rank_ic.py \
    --directions results/metrics/yfinance_china_ai_kronos_mini_paper_daily_h12_directions.csv \
    --group-by target_end \
    --min-assets 8 \
    --long-short-fraction 0.2 \
    --output results/metrics/yfinance_china_ai_kronos_mini_paper_daily_h12_rankic.csv \
    --summary-output results/metrics/yfinance_china_ai_kronos_mini_paper_daily_h12_rankic_summary.csv
