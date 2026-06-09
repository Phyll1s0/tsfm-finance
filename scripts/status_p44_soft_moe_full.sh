#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PID_FILE="results/logs/p44_soft_moe_full.pid"
if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if ps -p "$PID" >/dev/null 2>&1; then
    echo "P44 full process running: $PID"
  else
    echo "P44 full process not running: $PID"
  fi
else
  echo "No P44 full PID file found."
fi

echo
echo "P44 outputs:"
ls -lh results/metrics/p44_soft_moe_* 2>/dev/null || true

echo
echo "P44 summary:"
if [[ -f results/metrics/p44_soft_moe_summary.csv ]]; then
  python3 - <<'PY'
import pandas as pd
df = pd.read_csv("results/metrics/p44_soft_moe_summary.csv")
cols = [
    "horizon",
    "model",
    "raw_rankic_mean",
    "board_neutral_rankic_mean",
    "mean_net_long_only_return",
    "mean_turnover",
]
print(df[cols].sort_values(["horizon", "model"]).to_string(index=False))
PY
else
  echo "no full summary yet"
fi

echo
echo "Latest P44 log tail:"
LATEST_LOG="$(ls -t results/logs/p44_soft_moe_full_*.log 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST_LOG" ]]; then
  echo "$LATEST_LOG"
  tail -120 "$LATEST_LOG"
else
  echo "no log yet"
fi
