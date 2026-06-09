#!/usr/bin/env bash
set -euo pipefail

# Stronger h1 next-return branch.
# This is a point-forecast branch: target_return_1 = log(close[t+1] / close[t]).
# It is intentionally separate from the cross-sectional RankIC/reranking branch.

DATA="data/processed/yfinance_personal_watchlist_daily_ohlcv_latest.csv"
FEATURES="data/processed/yfinance_finlite_personal_watchlist_features_kline_v2_h1_latest.csv"
FEATURE_SUMMARY="data/processed/yfinance_finlite_personal_watchlist_features_kline_v2_h1_latest_summary.csv"
MODEL_PREFIX="finlite_tsmixer_personal_watchlist_next_return_h1"

export PATH="/usr/lib/wsl/lib:${PATH}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-.cache/uv}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("${PYTHON_BIN}")
elif command -v uv >/dev/null 2>&1; then
  PYTHON_CMD=(
    uv --no-progress run
    --extra-index-url https://download.pytorch.org/whl/cu126
    --with numpy
    --with pandas
    --with scikit-learn
    --with "torch==2.7.1+cu126"
    python
  )
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_CMD=(python3)
else
  PYTHON_CMD=(python)
fi

echo "--- build latest h1 K-line v2 features $(date)"
"${PYTHON_CMD[@]}" scripts/build_yfinance_features.py \
  --data "${DATA}" \
  --universe personal_watchlist \
  --horizons 1 \
  --train-end 2021-12-31 \
  --val-end 2023-12-31 \
  --output "${FEATURES}" \
  --summary-output "${FEATURE_SUMMARY}" \
  --drop-na

run_one() {
  local context="$1"
  local seed="$2"
  local direction_weight="$3"
  local dropout="$4"
  local d_model="$5"
  local blocks="$6"
  local prefix="${MODEL_PREFIX}_ctx${context}_dw${direction_weight}_dm${d_model}_b${blocks}_seed${seed}"

  echo "--- train ${prefix} $(date)"
  "${PYTHON_CMD[@]}" scripts/train_finlite_tsmixer.py \
    --features "${FEATURES}" \
    --horizon 1 \
    --target-transform raw \
    --context-length "${context}" \
    --epochs 60 \
    --batch-size 512 \
    --lr 0.0004 \
    --weight-decay 0.001 \
    --d-model "${d_model}" \
    --num-blocks "${blocks}" \
    --dropout "${dropout}" \
    --direction-weight "${direction_weight}" \
    --volatility-weight 0 \
    --rank-weight 0 \
    --selection-metric val_mae \
    --patience 10 \
    --device auto \
    --seed "${seed}" \
    --model-name "${prefix}" \
    --output-prefix "${prefix}"
}

for seed in 7 42 2026; do
  run_one 10 "${seed}" 0.02 0.20 96 4
  run_one 20 "${seed}" 0.02 0.25 96 4
  run_one 40 "${seed}" 0.02 0.30 96 4
done

python3 - <<'PY'
from __future__ import annotations

import csv
from pathlib import Path

metrics = Path("results/metrics")
rows = []
for path in sorted(metrics.glob("finlite_tsmixer_personal_watchlist_next_return_h1_ctx*_dw*_dm*_b*_seed*_summary.csv")):
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("model") in {"zero_return", "train_val_mean_return"}:
                continue
            row["summary_file"] = str(path)
            rows.append(row)

rows.sort(key=lambda item: float(item.get("mae", "inf")))
out = metrics / "finlite_tsmixer_personal_watchlist_next_return_h1_sweep_comparison.csv"
columns = [
    "model",
    "mae",
    "rmse",
    "directional_accuracy",
    "sample_count",
    "avg_true_return",
    "avg_pred_return",
    "best_epoch",
    "best_val_mae",
    "best_val_rank_ic",
    "context_length",
    "target_transform",
    "summary_file",
]
with out.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved comparison: {out}")
for row in rows[:12]:
    print(
        f"{row['model']} mae={float(row['mae']):.6f} "
        f"dir={float(row['directional_accuracy']):.4f} "
        f"val_mae={float(row['best_val_mae']):.6f}"
    )
PY

echo "--- h1 next-return TSMixer sweep finished $(date)"
