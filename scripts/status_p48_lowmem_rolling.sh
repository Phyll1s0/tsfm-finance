#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for NAME in smoke full; do
  PID_FILE="results/logs/p48_lowmem_rolling_${NAME}.pid"
  if [[ -f "$PID_FILE" ]]; then
    PID="$(cat "$PID_FILE")"
    if ps -p "$PID" >/dev/null 2>&1; then
      echo "P48 ${NAME} process running: $PID"
    else
      echo "P48 ${NAME} process not running: $PID"
    fi
  else
    echo "No P48 ${NAME} PID file found."
  fi
done

echo
echo "P48 outputs:"
ls -lh results/metrics/p48_lowmem_* 2>/dev/null || true

echo
echo "P48 smoke summary:"
if [[ -f results/metrics/p48_lowmem_rolling_smoke_summary.csv ]]; then
  python3 - <<'PY'
import pandas as pd
df = pd.read_csv("results/metrics/p48_lowmem_rolling_smoke_summary.csv")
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
  echo "no smoke summary yet"
fi

echo
echo "P48 full summary:"
if [[ -f results/metrics/p48_lowmem_rolling_summary.csv ]]; then
  python3 - <<'PY'
import pandas as pd
df = pd.read_csv("results/metrics/p48_lowmem_rolling_summary.csv")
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
echo "Latest P48 log tail:"
LATEST_LOG="$(ls -t results/logs/p48_lowmem_rolling_*.log 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST_LOG" ]]; then
  echo "$LATEST_LOG"
  tail -120 "$LATEST_LOG"
else
  echo "no log yet"
fi
