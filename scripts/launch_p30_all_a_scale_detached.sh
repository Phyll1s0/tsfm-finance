#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p results/logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="results/logs/p30_all_a_scale_${STAMP}.log"

echo "Launching P30 all-A download + scale benchmark"
echo "Log: $LOG"

nohup bash -lc '
set -euo pipefail
cd '"$(printf '%q' "$ROOT")"'
export PYTHONUNBUFFERED=1
export UV_INDEX_URL=https://pypi.org/simple
export PIP_INDEX_URL=https://pypi.org/simple
if [[ ! -x .venv-p30/bin/python ]]; then
  uv venv .venv-p30
fi
.venv-p30/bin/python -c "import baostock, pandas, numpy, sklearn, tabulate" >/dev/null 2>&1 || \
  uv pip install --offline --python .venv-p30/bin/python baostock pandas numpy scikit-learn tabulate || \
  uv pip install --python .venv-p30/bin/python baostock pandas numpy scikit-learn tabulate
PY=.venv-p30/bin/python
"$PY" -u scripts/download_baostock_all_a_daily.py \
  --start-date 2016-01-01 \
  --adjust qfq \
  --sleep-seconds 0.05 \
  --retries 3 \
  --progress-every 100 \
  --relogin-every 300 \
  --workers 2
"$PY" -u scripts/evaluate_p30_all_a_scale_effect.py \
  --horizons 5 20 30 \
  --sample-sizes 50 100 300 1000 3000 \
  --target-transform cross_sectional_zscore \
  --min-history-days 720 \
  --top-k 20 \
  --cost-bps 10 \
  --max-train-rows 1500000 \
  --max-val-rows 800000
' > "$LOG" 2>&1 &

echo $! > results/logs/p30_all_a_scale.pid
echo "PID: $(cat results/logs/p30_all_a_scale.pid)"
