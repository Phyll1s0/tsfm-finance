#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PID_FILE="results/logs/p46_rolling_validation.pid"
if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if ps -p "$PID" >/dev/null 2>&1; then
    echo "P46 rolling validation process running: $PID"
  else
    echo "P46 rolling validation process not running: $PID"
  fi
else
  echo "No P46 rolling validation PID file found."
fi

echo
echo "P46 outputs:"
ls -lh results/metrics/p46_* 2>/dev/null || true

echo
echo "P46 summary:"
if [[ -f results/metrics/p46_rolling_summary.csv ]]; then
  python3 - <<'PY'
import pandas as pd
df = pd.read_csv("results/metrics/p46_rolling_summary.csv")
cols = [
    "horizon",
    "model",
    "windows",
    "raw_rankic_mean",
    "board_neutral_rankic_mean",
    "mean_net_long_only_return",
    "mean_turnover",
    "max_drawdown",
    "top_mean_risk_score",
]
print(df[cols].sort_values(["horizon", "model"]).to_string(index=False))
PY
else
  echo "no full summary yet"
fi

echo
echo "P46 by-window completed:"
if [[ -f results/metrics/p46_rolling_by_window.csv ]]; then
  python3 - <<'PY'
import pandas as pd
df = pd.read_csv("results/metrics/p46_rolling_by_window.csv")
print(df[["window_id", "horizon", "model"]].drop_duplicates().sort_values(["window_id", "horizon", "model"]).to_string(index=False))
PY
else
  echo "no by-window rows yet"
fi

echo
echo "Latest P46 log tail:"
LATEST_LOG="$(ls -t results/logs/p46_rolling_validation_*.log 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST_LOG" ]]; then
  echo "$LATEST_LOG"
  tail -120 "$LATEST_LOG"
else
  echo "no log yet"
fi
