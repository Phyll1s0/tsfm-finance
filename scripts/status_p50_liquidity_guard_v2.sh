#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for NAME in smoke full; do
  PID_FILE="results/logs/p50_liquidity_guard_v2_${NAME}.pid"
  if [[ -f "$PID_FILE" ]]; then
    PID="$(cat "$PID_FILE")"
    if ps -p "$PID" >/dev/null 2>&1; then
      echo "P50 ${NAME} process running: $PID"
    else
      echo "P50 ${NAME} process not running: $PID"
    fi
  else
    echo "No P50 ${NAME} PID file found."
  fi
done

echo
echo "P50 outputs:"
ls -lh results/metrics/p50_liquidity_guard_v2* 2>/dev/null || true

show_summary() {
  local label="$1"
  local path="$2"
  echo
  echo "P50 ${label} summary:"
  if [[ -f "$path" ]]; then
    python3 - "$path" <<'PY'
import sys
import pandas as pd
path = sys.argv[1]
df = pd.read_csv(path)
cols = [
    "horizon",
    "model",
    "windows",
    "board_neutral_rankic_mean",
    "mean_net_long_only_return",
    "mean_turnover",
    "top_mean_risk_score",
    "top_low_liquidity_rate",
    "top_low_price_rate",
    "top_st_like_rate",
]
print(df[cols].sort_values(["horizon", "model"]).to_string(index=False))
PY
  else
    echo "no ${label} summary yet"
  fi
}

show_summary "smoke" "results/metrics/p50_liquidity_guard_v2_smoke_summary.csv"
show_summary "full" "results/metrics/p50_liquidity_guard_v2_summary.csv"

echo
echo "Latest P50 log tail:"
LATEST_LOG="$(ls -t results/logs/p50_liquidity_guard_v2_*.log 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST_LOG" ]]; then
  echo "$LATEST_LOG"
  tail -120 "$LATEST_LOG"
else
  echo "no log yet"
fi
