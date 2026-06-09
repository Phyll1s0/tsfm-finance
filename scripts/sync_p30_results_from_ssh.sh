#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <ssh-host> <remote-project-root>" >&2
  exit 2
fi

HOST="$1"
REMOTE_ROOT="$2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data/processed configs results/metrics results/logs results/paper_trading data/raw/baostock

rsync -avz --ignore-missing-args \
  "$HOST:$REMOTE_ROOT/configs/baostock_all_a_universe.csv" \
  "$ROOT/configs/"

rsync -avz --ignore-missing-args \
  "$HOST:$REMOTE_ROOT/data/processed/baostock_all_a_daily_ohlcv.csv" \
  "$ROOT/data/processed/"

rsync -avz --ignore-missing-args \
  "$HOST:$REMOTE_ROOT/results/metrics/p30_all_a_scale_effect_"* \
  "$ROOT/results/metrics/"

rsync -avz --ignore-missing-args \
  "$HOST:$REMOTE_ROOT/results/logs/p30_all_a_scale"* \
  "$ROOT/results/logs/"
